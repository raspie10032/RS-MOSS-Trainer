"""Compare per-leaf streaming against one *independent* dense FP32 optimizer."""
import argparse
import copy
import io
import sys
import torch
from torch import nn
from master_stream import LeafStep, StreamStep, GroupedStep, MasterStore
from master_stream.codec import pack, unpack, packed_bytes


def same(x, y, key):
    if isinstance(x, dict):
        assert x.keys() == y.keys(), key
        for k in x:
            same(x[k], y[k], f"{key}.{k}")
    elif isinstance(x, torch.Tensor):
        assert x.dtype == y.dtype and x.shape == y.shape, key
        assert torch.equal(x.detach().reshape(-1).contiguous().view(torch.uint8).cpu(),
                           y.detach().reshape(-1).contiguous().view(torch.uint8).cpu()), key
    else:
        assert x == y, key


def optimizer(kind, params):
    if kind == "kohya":
        from transformers import Adafactor
        from library.adafactor_fused import patch_adafactor_fused
        opt = Adafactor(params, lr=1e-4, relative_step=False, scale_parameter=False, warmup_init=False)
        patch_adafactor_fused(opt)
        return opt
    cls = {"adamw": torch.optim.AdamW, "adafactor": torch.optim.Adafactor}[kind]
    return cls(params, lr=1e-4, foreach=False)


def check(kind, device, anima=False, fused=False, in_backward=False):
    torch.manual_seed(152)
    def rand(*dims):
        return torch.randn(*dims, device=device, dtype=torch.bfloat16)
    if anima:
        from library.anima_models import Block
        from library.attention import AttentionParams
        model = Block(256, 384, 4).to(device=device, dtype=torch.bfloat16)
        model.enable_gradient_checkpointing()
        def batch(i):
            return (rand(1, 1, 5, 7, 256), rand(1, 1, 256), rand(1, 11+i, 384),
                    AttentionParams.create_attention_params("torch", False))
    else:
        model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.SiLU(), nn.Flatten(),
                              nn.Linear(8*5*7, 259), nn.Linear(259, 9)).to(device=device, dtype=torch.bfloat16)
        def batch(i):
            return (rand(2, 3, 7, 9),)
    reference = copy.deepcopy(model)
    dense = {k: p.detach().float() for k, p in reference.named_parameters()}
    grouped = kind == "kohya"
    def groups(mapping):
        values = list(mapping.values())
        return [{"params": values[::2]}, {"params": values[1::2], "lr": 4e-5}]
    control = optimizer(kind, groups(dense) if grouped else list(dense.values()))
    cuda = device.type == 'cuda'
    def build():
        if fused:
            return StreamStep(model, 1e-4, split=True, overlap=True, fused=True, parallel=True, depth=4)
        if grouped:
            return GroupedStep(model.named_parameters(), lambda slots: optimizer(kind, groups(slots)),
                               min_elements=64, overlap=cuda, depth=4)
        return LeafStep(model.named_parameters(), lambda name, slot: optimizer(kind, [slot]),
                        min_elements=64, overlap=cuda, depth=4)
    worker = build()
    if not fused:
        for k, master in dense.items():
            master.add_(1e-7)  # exercise nonzero FP32 residuals from step zero
            dict(reference.named_parameters())[k].detach().copy_(master)
            worker.store.write(k, master)
        worker.store.finish(learn=False)
    assert worker.store.packed
    for i in range(4):
        inputs = batch(i)
        reference.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        expected = reference(*inputs).float().square().mean()
        loss = model(*inputs).float().square().mean()
        assert torch.isfinite(loss)
        same(expected, loss, 'loss')
        expected.backward()
        if not in_backward:
            loss.backward()
        for k, p in reference.named_parameters():
            dense[k].grad = p.grad.float()
            if not (fused or in_backward):
                same(p.grad, worker.store.params[k].grad, 'grad.'+k)
        if grouped:
            for opt in (control, worker.optimizer):
                for group in opt.param_groups:
                    group["lr"] *= 0.87
        control.step()
        if in_backward:
            worker.backward(loss)
            assert all(p.grad is None for p in model.parameters())
        elif fused:
            worker.finish()
        else:
            worker.step()
        for k, master in worker.store.tensors():
            same(dense[k], master, 'master.'+k)
            dict(reference.named_parameters())[k].detach().copy_(dense[k])
            if fused:
                slot, opt = worker.opts[k]
            else:
                slot, opt = worker.slots[k], worker.optimizer if grouped else worker.optimizers[k]
                assert not slot.numel() and slot.grad is None
            same(control.state[dense[k]], opt.state[slot], 'state.'+k)
        same(reference.state_dict(), model.state_dict(), 'model')
        if i == 1 and not fused:
            buf = io.BytesIO()
            torch.save(worker.state_dict(), buf)
            buf.seek(0)
            with torch.no_grad():
                for p in model.parameters():
                    p.zero_()
            worker = build()
            worker.load_state_dict(torch.load(buf, map_location="cpu", weights_only=True))
            same(reference.state_dict(), model.state_dict(), 'restored model')
    if fused:
        assert worker.fused_count
        worker.close()
    print("PASS", device, "Anima block" if anima else "Conv2d+MLP", kind,
          "fused" if fused else "hook + resume" if in_backward else "resume", len(dense), "leaves x 4 updates")


def conditional(device):
    # Branches disappear and reappear. Check both the master and the optimizer clock.
    model = nn.ModuleList([nn.Linear(13, 17, bias=False) for _ in range(3)]).to(device, torch.bfloat16)
    dense = {n: p.detach().float() for n, p in model.named_parameters()}
    ref = optimizer("adamw", list(dense.values()))
    worker = LeafStep(model.named_parameters(), lambda n, p: optimizer("adamw", [p]),
                      min_elements=1, overlap=device.type=="cuda", depth=2)
    for active in [(0,1,2), (1,), (0,2), (2,1,0)]:
        ref.zero_grad(set_to_none=True)
        for i in active:
            w = dense[f"{i}.weight"]
            w.grad = torch.ones_like(w)
        ref.step()
        worker.backward(sum(model[i].weight.float().sum() for i in active))
        for k, w in worker.store.tensors():
            same(dense[k], w, "conditional master")
            same(ref.state[dense[k]], worker.optimizers[k].state[worker.slots[k]], "conditional state")
    print("PASS", device, "conditional backward")


def switch_storage(device):
    """Resume FP32 -> split -> FP32 with accumulated and clipped BF16 grads."""
    torch.manual_seed(401)
    model = nn.Sequential(nn.Linear(25, 35), nn.SiLU(), nn.Linear(35, 5)).to(device, torch.bfloat16)
    reference = copy.deepcopy(model)
    dense = {name: p.detach().float() for name, p in reference.named_parameters()}
    control = optimizer("adamw", list(dense.values()))
    checkpoint = None
    for split in (False, True, False):
        worker = LeafStep(model.named_parameters(remove_duplicate=False),
                          lambda name, p: optimizer("adamw", [p]), split=split,
                          min_elements=64, overlap=split and device.type == "cuda")
        if checkpoint is not None:
            worker.load_state_dict(checkpoint)
        for _ in range(2):
            for net in (reference, model):
                net.zero_grad(set_to_none=True)
            for _ in range(2):
                x = torch.randn(3, 25, device=device, dtype=torch.bfloat16)
                for net in (reference, model):
                    (net(x).float().square().mean() / 2).backward()
            for net in (reference, model):
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.01, foreach=False)
            for name, p in reference.named_parameters():
                dense[name].grad = p.grad.float()
            control.step()
            worker.step()
            for name, p in reference.named_parameters():
                p.detach().copy_(dense[name])
                same(control.state[dense[name]], worker.optimizers[name].state[worker.slots[name]], name)
            same(reference.state_dict(), model.state_dict(), "storage switch model")
            same(dense, dict(worker.store.tensors()), "storage switch masters")
        checkpoint = copy.deepcopy(worker.state_dict())
    print("PASS", device, "FP32 -> split -> FP32, accumulation + clipping, 6 updates")


def codec(device):
    raw = torch.arange(65536, device=device, dtype=torch.int32)
    v = torch.cat([raw+h for h in (0, 0x3f800000, 0x3f810000, -0x80000000, -0x407f0000)]).view(torch.float32)
    for n in (0,1,7,8,9,1023,1024,1025,v.numel()-3):
        b = v[:n].bfloat16()
        data = pack(v[:n], b)
        assert data.numel() == packed_bytes(n)
        same(v[:n], unpack(data, b), 'roundtrip')
        if n:
            padded = torch.nn.functional.pad(data, (1, 0))
            same(v[:n], unpack(padded[1:], b), 'odd offset')
    # Each possible finite high word, on both sides of a rounding tie.
    hi = raw[(raw & 0x7f80) != 0x7f80]
    lo = raw.new_tensor([0, 1, 0x7fff, 0x8000, 0x8001, 0xfffe, 0xffff])
    bits = ((hi[:, None] << 16) | lo).flatten()
    rounded = (bits >> 16) + (((bits & 65535) + ((bits >> 16) & 1) + 0x7fff) >> 16)
    ok = (rounded & 0x7f80) != 0x7f80
    values = bits[ok].view(torch.float32)
    anchors = values.bfloat16()
    same(anchors.view(torch.int16), rounded[ok].short(), "BF16 tie to even")
    same(values, unpack(pack(values, anchors), anchors), "all finite high words")
    overflow = bits[~ok].view(torch.float32)
    assert overflow.numel() == 8 and torch.isinf(overflow.bfloat16()).all()
    try:
        pack(overflow, overflow.bfloat16())
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted BF16 overflow")
    print("PASS", device, "codec", values.numel(), "boundary cases and 8 overflows")


def guards(device):
    def reject(exc, fn):
        try:
            fn()
        except exc:
            return
        raise AssertionError("Expected rejection")
    p = nn.Parameter(torch.ones(9, dtype=torch.bfloat16, device=device))
    for value in [float('nan'), float('inf'), torch.finfo(torch.float32).max, 2.0]:
        v = torch.full_like(p, value, dtype=torch.float32)
        reject(ValueError, lambda: pack(v, p))
    reject(ValueError, lambda: MasterStore([('a', p), ('b', p)]))
    reject(ValueError, lambda: MasterStore([('a', p), ('a', p)]))
    reject(ValueError, lambda: MasterStore([('a', nn.Parameter(p.float()))]))
    pair = nn.ModuleList([nn.Linear(3, 4, bias=False) for _ in range(2)]).to(device, torch.bfloat16)
    def grouped(reverse=False):
        def build(slots):
            opt = torch.optim.SGD(list(slots.values())[::(-1 if reverse else 1)], lr=0.01)
            opt.step_param = lambda slot, group: slot.add_(slot.grad, alpha=-group["lr"])
            return opt
        return GroupedStep(pair.named_parameters(), build, min_elements=1)
    saved = grouped().state_dict()
    reject(ValueError, lambda: grouped(True).load_state_dict(saved))
    saved["optimizer"]["param_groups"][0]["params"].reverse()
    reject(ValueError, lambda: grouped().load_state_dict(saved))
    def adam():
        return LeafStep(pair.named_parameters(), lambda n, s: optimizer("adamw", [s]), min_elements=1)
    worker = adam()
    worker.backward(sum(m.weight.float().sum() for m in pair))
    saved = worker.state_dict()
    saved["optimizer"]["0.weight"]["state"][0]["exp_avg"].fill_(float("nan"))
    reject(FloatingPointError, lambda: adam().load_state_dict(saved))
    store = MasterStore([('a', p)], min_elements=1)
    store.write('a', p.float())
    reject(RuntimeError, lambda: store.read('a'))
    reject(RuntimeError, lambda: store.reseed('a', p.float()))
    reject(RuntimeError, lambda: list(store.tensors()))
    store.finish()
    with torch.no_grad():
        p.add_(1)
    reject(RuntimeError, lambda: store.read('a'))
    store.reseed("a", p.float())
    same(store.read("a"), p.float(), "explicit reseed")
    store = MasterStore([('a', p)], min_elements=1)
    store.write('a', torch.full_like(p, float('nan'), dtype=torch.float32))
    reject(FloatingPointError, store.finish)
    reject(RuntimeError, lambda: store.read('a'))
    if device.type == 'cuda':
        from master_stream.fused_factor import MatrixFactor
        w = torch.ones(257, 259, device=device)
        _, ok = MatrixFactor(1e-4).update(w.bfloat16(), w, torch.full_like(w, 1e30), {})
        assert not ok.item()
    print("PASS", device, "guards")


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    parser = argparse.ArgumentParser()
    parser.add_argument("--sd-scripts")
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda:0" if args.cuda else "cpu")
    if args.cuda:
        assert torch.cuda.device_count() == 1
        print(torch.cuda.get_device_name(0))
    torch.use_deterministic_algorithms(True)
    codec(device)
    guards(device)
    conditional(device)
    switch_storage(device)
    for kind in ("adafactor", "adamw"):
        check(kind, device)
    if args.sd_scripts:
        sys.path.insert(0, args.sd_scripts)
        for kind in ("adafactor", "adamw", "kohya"):
            check(kind, device, anima=True)
        check("kohya", device, anima=True, in_backward=True)
        if args.cuda:
            check("adafactor", device, anima=True, fused=True)
