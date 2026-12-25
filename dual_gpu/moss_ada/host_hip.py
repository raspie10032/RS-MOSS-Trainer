"""Optional gfx1036 HIPRTC AdamW prefix for the single CPU master process."""
import ctypes as c
import math
import mmap
from contextlib import ExitStack, contextmanager

import torch

P = c.c_void_p
SOURCE = b"""
extern "C" __global__ void adam(float *w, float *m, float *v, const float *g,
    unsigned short *out, float clip, float decay, float rate, float bias, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = g[i]*clip, a = m[i], b = v[i], p = w[i]*decay;
    a = __builtin_fmaf(x-a, .1f, a);
    b = __builtin_fmaf(x*.001f, x, b*.999f);
    p = p - (a*rate)/(__builtin_sqrtf(b)/bias + 1.e-8f);
    w[i] = p; m[i] = a; v[i] = b;
    if (out) {
        unsigned u = __float_as_uint(p);
        out[i] = (u + 32767 + ((u>>16)&1))>>16;
    }
}
"""


def check(status):
    if status:
        raise RuntimeError(f'Radeon HIP call failed ({status})')


def compile_code():
    rtc = c.CDLL('libhiprtc.so')
    prog = P()
    check(rtc.hiprtcCreateProgram(c.byref(prog), SOURCE, b'adam.hip', 0, None, None))
    try:
        flags = (c.c_char_p*2)(b'--gpu-architecture=gfx1036', b'-ffp-contract=off')
        size = c.c_size_t()
        if rtc.hiprtcCompileProgram(prog, len(flags), flags):
            check(rtc.hiprtcGetProgramLogSize(prog, c.byref(size)))
            log = c.create_string_buffer(size.value)
            check(rtc.hiprtcGetProgramLog(prog, log))
            raise RuntimeError(log.value.decode(errors='replace'))
        check(rtc.hiprtcGetCodeSize(prog, c.byref(size)))
        code = c.create_string_buffer(size.value)
        check(rtc.hiprtcGetCode(prog, code))
        return code
    finally:
        check(rtc.hiprtcDestroyProgram(c.byref(prog)))


class HipAdam:
    def __init__(self, stack: ExitStack, opt, box, tiles):
        self.n = tiles * opt.tile
        size = opt.w.numel()
        if not opt.native or opt.tile % 64 or not 0 < self.n <= min(size, 0xffffffff):
            raise ValueError('HIP prefix must fit the AVX-512 master')
        h = self.h = c.CDLL('libamdhip64.so')
        check(h.hipInit(0))
        module, self.fn = P(), P()
        check(h.hipModuleLoadData(c.byref(module), compile_code()))
        stack.callback(h.hipModuleUnload, module)
        check(h.hipModuleGetFunction(c.byref(self.fn), module, b'adam'))
        self.ptr = {}
        # Pin only the active prefixes. Merge rows when their prefixes
        # share a host page so HIP never registers the same page twice.
        for t, dtype, rows in [(x, torch.float32, 1) for x in (opt.w, opt.m, opt.v)] + [
                (box.grads, torch.float32, 2), (box.snap, torch.bfloat16, 2)]:
            if (t.device.type != 'cpu' or not t.is_contiguous() or t.dtype != dtype
                    or t.numel() != rows*size):
                raise ValueError('Invalid HIP AdamW host buffers')
            width = self.n * t.element_size()
            if rows == 2 and ((t.data_ptr()+width-1)//mmap.PAGESIZE <
                              t[1].data_ptr()//mmap.PAGESIZE):
                spans = [row[:self.n] for row in t]
            else:
                spans = [t.view(-1)[:(rows-1)*size+self.n]]
            for span in spans:
                host, dev = P(span.data_ptr()), P()
                check(h.hipHostRegister(host, c.c_size_t(span.nbytes), 2))
                stack.callback(self.unregister, span)
                check(h.hipHostGetDevicePointer(c.byref(dev), host, 0))
                self.ptr[host.value] = dev
                if rows == 2 and len(spans) == 1:
                    self.ptr[t[1].data_ptr()] = P(dev.value + size*t.element_size())
        self.state = [self.ptr[t.data_ptr()] for t in (opt.w, opt.m, opt.v)]
        self.calls = 0

    def unregister(self, tensor):
        check(self.h.hipHostUnregister(P(tensor.data_ptr())))

    @contextmanager
    def running(self, grad, dest, scale, step, lr):
        values = self.state + [self.ptr[grad.data_ptr()],
                               self.ptr[dest.data_ptr()] if dest is not None else P()]
        values += [c.c_float(x) for x in (float(scale) if scale is not None else 1.,
                                         1-lr*.01, lr/(1-.9**step), math.sqrt(1-.999**step))]
        values.append(c.c_uint(self.n))
        args = (P*len(values))(*(c.addressof(x) for x in values))
        check(self.h.hipModuleLaunchKernel(self.fn, (self.n+255)//256, 1, 1,
                                           256, 1, 1, 0, None, args, None))
        try:
            yield
        finally:
            check(self.h.hipDeviceSynchronize())
        self.calls += 1
