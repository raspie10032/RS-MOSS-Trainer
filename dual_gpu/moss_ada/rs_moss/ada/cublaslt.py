"""Inspect deterministic non-split-K BF16 matrix multiplication on this card."""

import ctypes as c

import torch

P, I, S, F = c.c_void_p, c.c_int, c.c_size_t, c.c_float
R = c.byref


class Choice(c.Structure):
    _fields_ = [
        ("algo", c.c_uint64 * 8),
        ("workspace", S),
        ("status", I),
        ("waves", F),
        ("reserved", I * 4),
    ]


lib = c.CDLL("libcublasLt.so.13")


def call(fn, *args):
    status = getattr(lib, "cublasLt" + fn)(*args)
    if status:
        raise RuntimeError(fn, status)


def create(fn, *args):
    x = P()
    call(fn + "Create", R(x), *args)
    return x


class Plan:
    def __init__(self, a, b):
        m, k = a.shape
        n = b.shape[1]
        assert a.is_contiguous() and (b.is_contiguous() or b.T.is_contiguous()) and b.shape[0] == k
        self.h = create("")
        self.desc = create("MatmulDesc", 68, 0)
        if not b.is_contiguous():
            call("MatmulDescSetAttribute", self.desc, 3, R(I(1)), S(4))

        def layout(t):
            x, y = t.shape if t.is_contiguous() else t.T.shape
            return create("MatrixLayout", 14, S(y), S(x), S(y))

        self.a = layout(a)
        self.b = layout(b)
        self.c = create("MatrixLayout", 14, S(n), S(m), S(n))
        self.one, self.zero = F(1.0), F(0.0)

    def apply(self, a, b, o, ix):
        out = P(o.data_ptr())
        call(
            "Matmul",
            self.h,
            self.desc,
            R(self.one),
            P(b.data_ptr()),
            self.b,
            P(a.data_ptr()),
            self.a,
            R(self.zero),
            out,
            self.c,
            out,
            self.c,
            self.opts[ix].algo,
            P(),
            S(0),
            P(torch.cuda.current_stream().cuda_stream),
        )
        return o

    def close(self):
        for prefix, h in [
            ("MatmulDesc", self.desc),
            ("MatrixLayout", self.a),
            ("MatrixLayout", self.b),
            ("MatrixLayout", self.c),
            ("", self.h),
        ]:
            call(prefix + "Destroy", h)


def alg(plan, idx):
    z = Choice()
    call("MatmulAlgoInit", plan.h, 68, 0, 14, 14, 14, 14, idx, z.algo)
    return z


def config(plan, key):
    idx, tile, stage, swiz, custom = key
    z = alg(plan, idx)
    for attr, v in [(1, tile), (6, stage), (4, swiz), (5, custom)]:
        if v:
            call("MatmulAlgoConfigSetAttribute", z.algo, attr, R(I(v)), S(4))
    chk = Choice()
    if (
        lib.cublasLtMatmulAlgoCheck(plan.h, plan.desc, plan.b, plan.a, plan.c, plan.c, z.algo, R(chk))
        or chk.workspace
        or chk.status
    ):
        return
    return z
