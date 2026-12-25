"""Single-step, bounded BF16 checkpoint storage for the high resolution experiment."""
from contextlib import contextmanager
from dataclasses import dataclass
import os
import torch
from torch.utils._python_dispatch import _disable_current_modes
from .packets import Chunk, account, codec_name, encoder, raw
from .staging import available
from .qkv import QKV, LocalPacket

from .budget import (MiB, PAGE, BLOCKS, FFN_ROW_BYTES, spare_ffn, allowance, activate_codec, need_packet_codec,
                     spare_input, projection_fits, can_split, split_flash_reserve)

@dataclass
class Ticket:
    shape: tuple
    stride: tuple
    seq: int
    raw_bytes: int
    kind: str
    chunks: tuple=()
    ready: object=None
    result: object=None
    projection: str=None
    direct: bool=False

class Pages:
    def __init__(self,device,hits,mode):
        self.device,self.hits=device,hits
        self.out=torch.cuda.Stream(device=device)
        self.back=torch.cuda.Stream(device=device)
        self.pages=[]
        self.groups={}
        self.workspace=int(os.getenv("MOSS_WORKSPACE","22"))
        self.format=codec_name()
        self.enc=None
        self.backbuf=None
        self.next=0
        self.residency=None
        self.pending=None
        self.held=None
        self.limit=int(os.getenv('MOSS_LIMIT','13600'))*MiB
        self.cap=int(os.getenv('MOSS_RAM','10240'))*MiB
        self.resident=int(os.getenv('MOSS_KEEP','4096'))*MiB
        self.fixed=int(os.getenv('MOSS_FLASH','42'))
        self.proj=os.getenv("MOSS_PROJ","off")
        self.qkv_mode=os.getenv("MOSS_QKV","off")
        self.split_replay = os.getenv("MOSS_SPLIT_REPLAY", "0") == "1"
        if self.split_replay and (self.qkv_mode != 'off' or self.proj != 'off'):
            raise ValueError('split replay is incompatible with projection retention')
        self.divide = False
        self.flash_first = False
        self.mid_ptr = None
        self.qkv=None
        self.fuse_qk=os.getenv("MOSS_FUSE_QK","0")=="1"
        self.prioritize_qk=os.getenv("MOSS_QK_PRIORITY","0")=="1"
        self.all_qkv=os.getenv("MOSS_ALL_QKV","0")=="1"
        self.ffn_packets=os.getenv("MOSS_FFN_PACKETS","0")=="1"
        if self.ffn_packets and not self.all_qkv:
            raise ValueError("FFN packets need all-QKV scheduling")
        if self.all_qkv:
            if self.prioritize_qk or self.qkv_mode not in ('ram','mixed'):
                raise ValueError("all QKV requires ram/mixed and QK priority disabled")
            # Two more packets in each of the current and prefetched blocks.
            self.workspace += 4
        if self.prioritize_qk:
            if self.qkv_mode not in ('ram','mixed'):
                raise ValueError("QK priority needs ram or mixed QKV placement")
            # The current and next block may each have a second host packet.
            self.workspace += 2
        self.inline_qkv = self.format == "tile128" and self.fuse_qk and os.getenv("MOSS_INLINE", "1") == "1"
        self.pipeline = os.getenv("MOSS_PIPELINE", "0") == "1"
        if self.pipeline and not self.inline_qkv:
            raise ValueError("MOSS_PIPELINE requires tile128 with inline QKV")
        self.rotary_pack = os.getenv("MOSS_PACK_ROTARY", "0") == "1"
        if self.rotary_pack and not self.inline_qkv:
            raise ValueError("MOSS_PACK_ROTARY requires tile128 with inline QKV")
        self.projection_rows = int(os.getenv('MOSS_PROJECTION_ROWS', '0'))
        if self.projection_rows and (not self.rotary_pack or self.projection_rows < 128
                                     or self.projection_rows % 128):
            raise ValueError("row pipeline needs inline rotary and a positive multiple of 128")
        self.encode_stream = torch.cuda.Stream(device=device) if self.projection_rows else None
        self.row_tests = {}
        self.direct={}
        if self.fuse_qk and self.qkv_mode not in ('vram','ram','mixed'):
            raise ValueError('MOSS_FUSE_QK requires compressed QKV')
        if self.qkv_mode not in {'off','vram','ram','mixed','probe'}:
            raise ValueError('unknown MOSS_QKV policy')
        if self.qkv_mode != 'off' and self.proj != 'off':
            raise ValueError('use one projection policy at a time')
        self.reuse=True
        if self.proj not in {"off", "ffn", "qkv", "group", "both"}:
            raise ValueError("Expected off, qkv, group, ffn or both for MOSS_PROJ")
        self.guard=int(os.getenv('MOSS_GUARD','8192'))*MiB
        if not 0<=self.fixed<=42 or self.guard<6*1024*MiB:
            raise ValueError("Invalid memory policy")

    def begin(self,x):
        assert self.next==0 and not self.groups and not self.pending
        self.hits["checkpoint_pass"]+=1
        self.main=torch.cuda.current_stream(self.device)
        if self.pipeline:
            # Last step used backbuf for restore. Both buffers are forward
            # scratch again only once its last back-stream consumer is done.
            self.main.wait_stream(self.back)
        self.out.wait_stream(self.back)
        self.out.wait_stream(self.main)
        self.size=x.nbytes
        self.cursor=0
        free,_=torch.cuda.mem_get_info(self.device)
        current=torch.cuda.memory_allocated(self.device)
        effective=min(self.limit-current,free+torch.cuda.memory_reserved(self.device)-current)
        if self.residency is not None:
            capacity = effective + current
            effective += self.residency.take_back()
        pool=len(self.pages)*PAGE
        self.gpu,self.budget=allowance(x.shape[1],effective,pool+available()-self.guard,
            0 if self.split_replay else self.resident,self.cap, workspace=self.workspace)
        self.host_blocks=42-self.gpu
        if self.residency is not None:
            self.residency.begin(self, capacity, effective)
        self.enabled=activate_codec(self.row["route"],self.gpu,self.budget,self.size,
                                    self.fixed + BLOCKS * self.split_replay)
        if self.split_replay:
            self.row.update(midpoints=0, deferred=0)
        self.credit=0
        if self.proj!="off" and self.row["route"]=="auto" and self.fixed==BLOCKS:
            self.enabled=self.enabled or 2*BLOCKS*self.size>self.budget
        if self.qkv_mode in ('vram','ram','mixed'):
            if self.row['route'] not in ('auto','a','b') or self.fixed != BLOCKS:
                raise ValueError('MOSS_QKV requires activation compression and all attention layers')
            self.qkv=QKV(self.qkv_mode,self.row,prioritize_qk=self.prioritize_qk, all_qkv=self.all_qkv)
            self.enabled=True
        else:
            self.qkv=None
        self.saved_proj={}
        self.ffn_intent=None
        if self.ffn_packets:
            self.row.update(ffn_host_bytes=0,ffn_layers=[])
        self.row.update(packet_format=self.format, packed_add=0, v_replay=0,
                        pipeline=self.pipeline, swaps=0, rotary_pack=self.rotary_pack, rotary_calls=0)
        if self.projection_rows:
            self.row.update(projection_rows=self.projection_rows, row_calls=0, row_rejected=0)
        if self.fuse_qk:
            self.row.update(direct_gpu=0, direct_host=0, direct_bytes=0, direct_fallback=0)
        self.row.update(proj=self.proj,reuse=self.reuse,extra=0,proj_bytes=0,proj_hits=0,
                        q=0,k=0,v=0,ffn_up_gate=0)
        self.row.update(codec=self.enabled,workspace=self.workspace,limit=self.limit,free=effective,rows=x.shape[1],gpu=self.gpu,flash=0,host_budget=self.budget,
                        used=0,allocated=pool,reloads=0,packed=0,skipped=0,
                        chunks=0,compressed_chunks=0)
        scratch = min(self.size, (32 if self.split_replay else 256)*MiB)
        if self.enabled and (not self.enc or self.enc.data.numel()<scratch):
            self.out.synchronize()
            self.back.synchronize()
            self.enc=encoder(scratch,self.device,self.format)
            # In split replay finish(41) joins the last outgoing DMA to main.
            # fetch() waits for main, and begin() orders out after back again.
            self.backbuf=self.enc.data if self.split_replay else torch.empty_like(self.enc.data)
            self.out.wait_stream(self.main)
        if self.split_replay:
            self.row["scratch_bytes"] = self.enc.data.numel() if self.enc else 0
        print('PLAN',self.row['rows'],self.gpu,self.budget//MiB,'codec', self.enabled,flush=True)

    @contextmanager
    def hooks(self,i,x):
        if (x.ndim!=3 or x.shape[0]!=1 or x.shape[-1]!=3072 or x.dtype!=torch.bfloat16
            or not x.is_contiguous() or self.next!=i or not x.is_cuda):
            raise ValueError(('checkpoint input',x.shape,x.dtype,self.next))
        if i==0:
            self.begin(x)
        if x.nbytes!=self.size:
            raise ValueError('shape changed inside stack')
        self.groups[i]=[]
        self.group_started=False
        self.saved_x=False
        self.flash_ptr=None
        if self.split_replay:
            self.flush()
            cap = min(self.budget, len(self.pages)*PAGE + max(0, available()-self.guard)//PAGE*PAGE)
            room = cap - self.cursor
            if self.flash_first:
                # Reserve one attention slot per remaining block before
                # spending any optional bytes on split FFN checkpoints.
                room -= max(0, min(BLOCKS-i, self.fixed-self.row["flash"])) * self.size
            self.divide = can_split(i, self.size, room)
        # Never close over x: autograd keeps this hook alive up to backward.
        ptr=x.data_ptr()
        with torch.autograd.graph.saved_tensors_hooks(lambda t:self.pack(i,ptr,t),self.unpack):
            yield
        if not self.saved_x or self.flash_ptr is not None or self.mid_ptr is not None:
            raise RuntimeError('missing checkpoint input or attention output')

    def keep_flash(self,i,outputs):
        self.flush()
        left=max(0,self.host_blocks-i-1)*self.size
        if self.split_replay:
            if self.flash_first:
                left += int(self.divide) * self.size
            else:
                left=split_flash_reserve(i,self.size)
        if (self.row['flash']>=self.fixed or self.cursor+left+self.size>self.budget
                or self.cursor+left+self.size>len(self.pages)*PAGE+available()-self.guard):
            return False
        out=outputs[0]
        if not (out.dtype==torch.bfloat16 and out.nbytes==self.size
                and (out.is_contiguous() or out.transpose(1,2).is_contiguous())):
            return False
        self.flash_ptr=out.data_ptr()
        self.row['flash']+=1
        return True

    def slices(self,length):
        while length:
            idx,pos=divmod(self.cursor,PAGE)
            if idx==len(self.pages):
                if (idx+1)*PAGE>self.budget or available()<self.guard+PAGE:
                    raise MemoryError("Pinned page reserve exhausted")
                self.pages.append(torch.empty(PAGE,dtype=torch.uint8,pin_memory=True))
            n=min(length,PAGE-pos)
            yield self.pages[idx][pos:pos+n]
            self.cursor+=n
            length-=n

    def flush(self):
        if self.pending is None:
            return
        ticket,source,ready=self.pending
        self.pending=None
        with _disable_current_modes(),torch.no_grad(),torch.cuda.stream(self.out):
            # One tensor can exceed the scratch buffer. Reuse it in stream
            # order, including mixed raw/compressed pieces and page crossings.
            limit = self.enc.data.numel() if ready is not None else source.nbytes
            data = raw(source)
            chunks = []
            compressed = 0
            for offset in range(0, data.numel(), limit):
                block = data[offset:offset+limit]
                if ready is None:
                    packet,layout = block,None
                else:
                    event = self.enc.start(block) if offset else ready
                    packet,layout = self.enc.finish(block,event)
                chunk = Chunk.capture(offset, block.numel(), packet, layout, allocate=self.slices)
                chunks.append(chunk)
                self.row['a_sent'] += chunk.stored
                compressed += int(layout is not None)
            account(self.row, ticket.kind, ticket.raw_bytes, sum(c.stored for c in chunks),
                    compressed == len(chunks))
            if ticket.kind == 'ffn_up_gate':
                self.row['ffn_host_bytes'] += sum(c.stored for c in chunks)
            elif ticket.projection:
                self.qkv.record(ticket.seq, ticket.projection, sum(
                    p.numel() for c in chunks for p in c.segments), compressed<len(chunks), 'host')
            ticket.chunks=tuple(chunks)
            ticket.ready=self.out.record_event()
            self.row['chunks']+=len(chunks)
            self.row['compressed_chunks']+=compressed
            self.row['a_fallback']+=int(not compressed and ready is not None)
            self.row['packed']+=int(compressed>0)
            self.row['skipped']+=int(ready is None)
            if self.held:
                self.main.wait_event(self.held[0])
            if ticket.kind == 'ffn_up_gate':
                # Do not keep a second full-width FFN alive into the next block.
                self.main.wait_event(ticket.ready)
                self.held=None
            else:
                self.held=(ticket.ready,source)
                if self.pipeline and ready is not None:
                    # DMA reads the old scratch until ticket.ready. The previous
                    # held event above protects its alternate on main. The out
                    # stream is ordered by construction. At finish(41) the
                    # remaining event is joined before either buffer is decoded.
                    self.enc.data, self.backbuf = self.backbuf, self.enc.data
                    self.row['swaps'] += 1

    def keep_projection(self,i,key,t):
        if self.ffn_packets and key=='ffn_up_gate':
            rows=self.row['rows']
            if not (self.reuse and self.row['flash']==i+1 and t.dtype==torch.bfloat16
                    and t.is_contiguous() and t.device==self.main.device
                    and tuple(t.shape)==(rows,FFN_ROW_BYTES//2)):
                return False
            self.flush()
            cap=min(self.budget,len(self.pages)*PAGE+max(0,available()-self.guard)//PAGE*PAGE)
            if not spare_ffn(rows,i,self.host_blocks,cap-self.cursor):
                return False
            if self.ffn_intent is not None or i in self.row['ffn_layers']:
                raise RuntimeError("duplicate FFN reservation")
            self.ffn_intent=(i,t.data_ptr())
            return True
        if self.qkv:
            return self.qkv.plan(self,i,key,t)
        if (not self.reuse or not t.is_contiguous() or t.dtype!=torch.bfloat16 or not t.is_cuda
                or not projection_fits(self.proj,key,self.credit,t.nbytes,
                                       self.row['rows'],i==BLOCKS-1,self.row['v']>0,
                                       self.group_started)):
            return False
        if key=='q':
            self.group_started=True
        self.credit-=t.nbytes
        self.row['proj_bytes']+=t.nbytes
        self.row[key]+=1
        self.saved_proj[t.data_ptr()]=(i,key)
        return True

    def pack(self,i,ptr,t,add=None):
        if add is not None and not (self.inline_qkv and self.qkv.intent
                                    and self.size <= self.enc.data.numel()):
            raise ValueError("inline pack needs one tile128 projection")
        projection=None
        midpoint = False
        if self.ffn_intent is not None:
            if self.ffn_intent != (i,t.data_ptr()):
                raise RuntimeError("unexpected FFN pack order")
            self.ffn_intent=None
            projection='ffn_up_gate'
            self.row[projection]+=1
            self.row['proj_bytes']+=t.nbytes
            self.row['ffn_layers'].append(i)
            flat=t.detach()
        elif self.qkv and self.qkv.intent is not None:
            projection,dest=self.qkv.take(i,t)
            if dest=='vram':
                return self.qkv.local(self,i,projection,t.detach(),add)
            flat=t.detach()
        elif t.data_ptr()==ptr and not self.saved_x:
            self.saved_x=True
            if i>=self.host_blocks:
                if self.qkv and self.qkv.gpu:
                    return self.qkv.local(self,i,'x',t.detach())
                if self.proj=='off':
                    return t.detach()
                self.flush()
                headroom=min(self.budget,len(self.pages)*PAGE+available()-self.guard)
                if not spare_input(self.proj,self.host_blocks,self.row['flash'],i,
                                   self.size,self.cursor,headroom,self.fixed):
                    return t.detach()
                self.row['extra']+=1
                self.credit+=self.size
            flat=t.detach()
        elif self.mid_ptr is not None and t.data_ptr()==self.mid_ptr:
            self.mid_ptr = None
            midpoint = True
            self.row['midpoints'] += 1
            flat = t.detach()
        elif self.flash_ptr is not None and t.data_ptr()==self.flash_ptr:
            self.flash_ptr=None
            flat=t.detach() if t.is_contiguous() else t.detach().transpose(1,2)
        else:
            return t.detach()
        self.flush()
        expected = self.row['rows']*FFN_ROW_BYTES if projection=='ffn_up_gate' else self.size
        if flat.nbytes!=expected or not flat.is_contiguous():
            raise ValueError("Unexpected payload")
        kind = projection or ('midpoint' if midpoint else 'x' if t.data_ptr() == ptr else 'attention')
        ticket=Ticket(t.shape,t.stride(),i,t.nbytes,kind,projection=projection)
        self.groups[i].append(ticket)
        self.row['a_raw']+=t.nbytes
        self.row['a_calls']+=1
        if add is not None:
            # In single-buffer mode the last DMA can still read this slot.
            if not self.pipeline:
                self.main.wait_stream(self.out)
            ready=self.enc.start(flat,add)
            self.out.wait_stream(self.main)
            self.pending=(ticket,flat,ready)
            return ticket
        self.out.wait_stream(self.main)
        with _disable_current_modes(),torch.no_grad(),torch.cuda.stream(self.out):
            # Remaining includes this packet. Once this fits uncompressed, stop
            # encoding and use direct copies for the rest of this step.
            remaining=self.host_blocks+self.fixed+self.row['extra']-self.row['a_calls']+1
            if self.split_replay:
                remaining += BLOCKS
            if self.proj!='off':
                remaining+=self.gpu-self.row['extra']
            # Host QKV can use savings from all mandatory payloads.
            do_pack=bool(self.qkv and self.qkv.host) or self.enabled and need_packet_codec(
                self.row['route'],remaining,self.cursor,self.budget,self.size)
            ready=self.enc.start(raw(flat)[:self.enc.data.numel()]) if do_pack else None
        self.pending=(ticket,flat,ready)
        if ready is None:
            self.flush()
        return ticket

    def fetch(self,j,late=None):
        # Allocate on the main stream. All consumers run there after a wait.
        for ticket in self.groups[j] if late is None else (late,):
            # Restore large FFNs in place of the GEMM output, not two blocks
            # ahead. Reuse the single decode buffer on the same back stream.
            if late is None and ticket.kind=='ffn_up_gate':
                continue
            packed = (ticket.direct and len(ticket.chunks)==1 and ticket.chunks[0].layout is not None)
            if packed:
                chunk = ticket.chunks[0]
                flat = torch.empty(chunk.stored, dtype=torch.uint8, device=self.device)
            else:
                flat=torch.empty(ticket.raw_bytes//2,dtype=torch.bfloat16,device=self.device)
            self.back.wait_stream(self.main)
            self.back.wait_event(ticket.ready)
            with torch.cuda.stream(self.back),torch.no_grad():
                dst=raw(flat)
                for chunk in ticket.chunks:
                    if packed:
                        # Direct Q/K/V consumers decode in their own kernels.
                        chunk.copy_to(dst)
                    else:
                        chunk.restore_into(dst[chunk.offset:chunk.offset+chunk.size], self.backbuf)
                    self.row['returned']+=chunk.stored
                ticket.ready=self.back.record_event()
                ticket.result=flat if packed else flat.as_strided(ticket.shape,ticket.stride)
                self.row['reloads']+=1

    def finish(self,i,y):
        self.next=i+1
        if i==41:
            self.flush()
            if self.held:
                self.main.wait_event(self.held[0])
                self.held=None
            self.row.update(used=self.cursor,allocated=len(self.pages)*PAGE)
        def prefetch(grad):
            if i!=self.next-1 or torch.cuda.current_stream(self.device)!=self.main:
                raise RuntimeError("unexpected gradient order")
            self.next=i
            if self.split_replay:
                # Each checkpoint restores only what that subgraph needs.
                self.row['deferred'] += len(self.groups[i])
            elif i==41:
                self.fetch(i)
            if i and not self.split_replay:
                self.fetch(i-1)
            self.groups.pop(i)
            return grad
        y.register_hook(prefetch)

    def unpack(self,value):
        if isinstance(value,LocalPacket):
            return self.qkv.load(self,value)
        if isinstance(value,torch.Tensor):
            if self.saved_proj and value.data_ptr() in self.saved_proj:
                i,key=self.saved_proj.pop(value.data_ptr())
                if i!=self.next:
                    raise RuntimeError("out-of-order projection replay")
                self.row['proj_hits']+=1
            return value
        if (self.split_replay or value.kind=='ffn_up_gate') and value.chunks and value.seq==self.next:
            if torch.cuda.current_stream(self.device)!=self.main:
                raise RuntimeError("invalid on-demand restore stream")
            self.fetch(value.seq,late=value)
            value.chunks=()
        if value.result is None or torch.cuda.current_stream(self.device)!=self.main:
            raise RuntimeError('missing activation')
        self.main.wait_event(value.ready)
        out,value.result=value.result,None
        if value.projection:
            if self.next!=value.seq:
                raise RuntimeError('out-of-order host QKV')
            self.row['proj_hits']+=1
        self.row['unpacked']+=1
        return out

    def check_cycle(self):
        r=self.row
        if self.split_replay and not (r['deferred']==r['a_calls']==BLOCKS+r['midpoints']+r['flash']):
            raise RuntimeError("incomplete split checkpoint cycle")
        if self.qkv:
            self.qkv.check(self)
        if (self.next or self.direct or self.groups or self.held or self.pending or self.saved_proj or self.ffn_intent or
            r['proj_hits']!=sum(r[k] for k in ('q','k','v','ffn_up_gate')) or
            (not self.qkv and self.credit+r['proj_bytes']!=r['extra']*self.size) or
            not r['a_calls']==r['reloads']==r['unpacked'] or r['a_sent']!=r['returned']):
            raise RuntimeError(('incomplete cycle',r))

    def close(self):
        self.out.synchronize()
        self.back.synchronize()
        if hasattr(self, "main"):
            self.main.synchronize()
        self.groups.clear()
        self.pages.clear()
