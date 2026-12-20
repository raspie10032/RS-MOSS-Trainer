"""Bit-checked CUDA fast path for this trainer's matrix Adafactor defaults."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from ._triton import _decode
from .codec import packed_bytes, unpack


@triton.jit
def _direction(G, R, C, Mean, U, GradOK, N, Cols, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    r = tl.load(R + i // Cols, i < N, other=0.)
    c = tl.load(C + i % Cols)
    g = tl.load(G + i, i < N, other=0.).to(tl.float32)
    # K=1 outer product. Use precise division and torch's CUDA rsqrt.
    v = libdevice.div_rn(r * c, tl.load(Mean))
    u = libdevice.rsqrt(tl.where(v < 1.4210854715202004e-14, 1.4210854715202004e-14, v)) * g
    tl.store(U + i, u, i < N)
    exp = g.to(tl.uint32, bitcast=True) & 0x7f800000
    bad = (exp == 0x7f800000) | (v != v)
    tl.store(GradOK + tl.program_id(0), tl.max(bad.to(tl.int32), axis=0) == 0)


@triton.jit
def _scale(WNorm, UNorm, Constants, Out):
    # PyTorch uses Python doubles for the two RMS scalars, then float for add_.
    root = tl.load(Constants)
    rho = tl.load(Constants + 1)
    eps = tl.load(Constants + 2)
    wrms = libdevice.div_rn(tl.load(WNorm).to(tl.float64), root)
    urms = libdevice.div_rn(tl.load(UNorm).to(tl.float64), root)
    alpha = tl.maximum(eps, wrms) * rho
    tl.store(Out, libdevice.div_rn(-alpha, tl.maximum(urms, 1.0)).to(tl.float32))


@triton.jit
def _commit(W, U, Scale, B, LOW, CARRY, Valid, N, TILE: tl.constexpr,
            PrevLow, PrevCarry, SAVE_NORM_INPUT: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * TILE + tl.arange(0, TILE)
    if PrevLow is None:
        w = tl.load(W+i, i<N, other=0.)
    else:
        w = _decode(B, PrevLow, PrevCarry, i, N)
    u = tl.load(U+i, i<N, other=0.)
    new = libdevice.fma_rn(u, tl.load(Scale), w)
    if SAVE_NORM_INPUT:
        # Reuse the consumed direction for ATen's exact reduction order.
        tl.store(U+i, new, i<N)
    rounded = new.to(tl.bfloat16, fp_downcast_rounding="rtne")
    bits = new.to(tl.uint32, bitcast=True)
    hi = rounded.to(tl.uint16, bitcast=True).to(tl.uint32)
    carry = (hi != (bits >> 16)).to(tl.int32)
    packed = tl.sum(tl.reshape(carry << (i % 8), (TILE//8, 8)), axis=1)
    j = pid * (TILE//8) + tl.arange(0, TILE//8)
    tl.store(B+i, rounded, i<N)
    tl.store(LOW+i, (bits & 65535).to(tl.int16), i<N)
    tl.store(CARRY+j, packed.to(tl.uint8), j*8<N)
    tl.store(Valid+pid, tl.max((hi & 0x7f80).to(tl.int32), axis=0) < 0x7f80)


class MatrixFactor:
    def __init__(self, lr):
        self.lr = lr
        self.constants = {}

    @torch.no_grad()
    def update(self, p, w, g, state):
        update, grad_ok, constants, divisor = self._prepare(p, g, state)
        scale = w.new_empty(())
        _scale[(1,)](w.norm(2), update.norm(2), constants, scale, num_warps=1)
        packed, valid = self._write(w, update, scale, p, p.numel(), grad_ok.shape)
        return packed, self._valid(grad_ok, valid, scale, state, divisor)

    def _prepare(self, p, g, state, *, private=False):
        # Keep the same FP32 input layout and reduction order as Adafactor.
        if not state:
            state["step"] = torch.tensor(0., device="cpu")
            state["row_var"] = g.new_zeros((g.size(0), 1), dtype=torch.float32)
            state["col_var"] = g.new_zeros((1, g.size(1)), dtype=torch.float32)
        state["step"] += 1
        step = state["step"].item()
        beta = step ** -0.8
        rho = min(self.lr, 1 / (step ** 0.5))
        n = p.numel()
        constants = self._constants(p, rho)
        row, col = state["row_var"], state["col_var"]
        for dim, var in ((-1, row), (-2, col)):
            mean = torch.linalg.vector_norm(g, dim=dim, keepdim=True, dtype=torch.float32).square_().div_(g.size(dim))
            var.lerp_(mean, beta)
        divisor = row.mean(dim=-2, keepdim=True).clamp_(min=torch.finfo(torch.float32).eps)
        # A private cast can be consumed in place after both ATen reductions.
        update = g if private else torch.empty_like(g)
        grid = (triton.cdiv(n, 1024),)
        grad_ok = torch.empty(grid, device=p.device, dtype=torch.bool)
        _direction[grid](g, row, col, divisor, update, grad_ok, n, p.size(1), 1024)
        return update, grad_ok, constants, divisor

    def _constants(self, p, rho):
        key = (p.device, p.numel())
        if key not in self.constants or self.constants[key][0] != rho:
            constants = torch.tensor([p.numel() ** 0.5, rho, 1e-3], device="cpu", dtype=torch.float64)
            self.constants[key] = (rho, constants.to(p.device, non_blocking=True))
        return self.constants[key][1]

    @torch.no_grad()
    def vector_update(self, p, w, grad, state):
        """Same ATen variance and norms as scalar Adafactor, without GPU .item()."""
        g = grad.float()
        if not state:
            state["step"] = torch.tensor(0., device="cpu")
            state["variance"] = torch.zeros_like(g)
        state["step"] += 1
        step = state["step"].item()
        constants = self._constants(p, min(self.lr, 1 / (step ** 0.5)))
        var = state["variance"]
        var.lerp_(g * g, step ** -0.8)
        u = var.clamp_min(torch.finfo(torch.float32).eps ** 2).rsqrt_().mul_(g)
        scale = w.new_empty(())
        _scale[(1,)](w.norm(2), u.norm(2), constants, scale, num_warps=1)
        n = p.numel()
        grid = (triton.cdiv(n, 1024),)
        out, valid = _write_raw(w, u, scale, p, n, grid)
        return out, valid.all() & torch.isfinite(var).all() & torch.isfinite(scale)

    @staticmethod
    def _valid(grad_ok, valid, scale, state, divisor):
        return ((grad_ok & valid).all() & torch.isfinite(divisor).all()
                & torch.isfinite(state["col_var"]).all() & torch.isfinite(scale))

    @torch.no_grad()
    def pipeline_update(self, store, name, grad, state):
        """Overlap direction RMS with DMA. Never mutate the caller's gradient."""
        p = store._check(name)
        tx = store.transfers
        ticket = tx.request(name, p.device) if name in store.buffers else None
        scratch = grad.to(p.device, dtype=torch.float32, copy=True)
        update, grad_ok, constants, divisor = self._prepare(p, scratch, state, private=True)
        unorm = update.norm(2)
        scale = update.new_empty(())
        wnorm = store.norms.get(name)
        if wnorm is not None:
            wnorm.record_stream(torch.cuda.current_stream(p.device))
            _scale[(1,)](wnorm, unorm, constants, scale, num_warps=1)

        # First dependency on the incoming bytes. Restored or externally
        # seeded masters have no cached norm and take one ordinary unpack.
        buf = tx.acquire(ticket) if ticket is not None else None
        direct = wnorm is not None
        if not direct:
            w = p.float() if buf is None else (unpack(buf, p) if store.packed else buf)
            _scale[(1,)](w.norm(2), unorm, constants, scale, num_warps=1)
        else:
            w = None
        n = p.numel()
        if store.packed:
            out, valid = self._write(w, update, scale, p, n, grad_ok.shape,
                                     previous=buf if direct else None, save=True)
        else:
            out, valid = self._write(w, update, scale, p, n, grad_ok.shape)
        torch.autograd.graph.increment_version(p)
        ok = self._valid(grad_ok, valid, scale, state, divisor)
        store._commit(name, out, ok)
        if store.packed:
            # Queue D2H before the norm, which only reads local scratch.
            store.norms[name] = update.norm(2)
        return direct

    def _write(self, w, update, scale, p, n, grid, *, previous=None, save=False):
        packed = torch.empty(packed_bytes(n), device=p.device, dtype=torch.uint8)
        valid = torch.empty(grid, device=p.device, dtype=torch.bool)
        low = previous[:2*n].view(torch.int16) if previous is not None else None
        carry = previous[2*n:] if previous is not None else None
        _commit[grid](w, update, scale, p, packed[:2*n].view(torch.int16), packed[2*n:],
                      valid, n, 1024, low, carry, save)
        return packed, valid


@triton.jit
def _raw_commit(W, U, Scale, B, Out, Valid, N, TILE: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * TILE + tl.arange(0, TILE)
    w = tl.load(W+i, i<N, other=0.)
    u = tl.load(U+i, i<N, other=0.)
    new = libdevice.fma_rn(u, tl.load(Scale), w)
    rounded = new.to(tl.bfloat16, fp_downcast_rounding="rtne")
    hi = rounded.to(tl.uint16, bitcast=True).to(tl.uint32)
    tl.store(B+i, rounded, i<N)
    tl.store(Out+i, new, i<N)
    tl.store(Valid+pid, tl.max((hi & 0x7f80).to(tl.int32), axis=0) < 0x7f80)


def _write_raw(w, update, scale, p, n, grid):
    out = torch.empty_like(w)
    valid = torch.empty(grid, device=p.device, dtype=torch.bool)
    _raw_commit[grid](w, update, scale, p, out, valid, n, 1024)
    return out, valid


class RawFactor(MatrixFactor):
    _write = staticmethod(_write_raw)


@torch.no_grad()
def preflight_vectors(device, lr):
    gen = torch.Generator(device=device).manual_seed(731)
    candidate = MatrixFactor(lr)
    count = 0
    for n in (16, 128, 3072, 8193, 18432):
        ref = torch.randn(n, device=device, dtype=torch.float32, generator=gen)
        if n == 16:
            ref.mul_(1e-5)
        w, p = ref.clone(), ref.bfloat16()
        opt = torch.optim.Adafactor([ref], lr=lr, foreach=False)
        state = {}
        for magnitude in (0., 1., 1e-7, 50., 0.003):
            grad = torch.randn(n, generator=gen, device=device, dtype=torch.bfloat16) * magnitude
            ref.grad = grad.float()
            opt.step()
            w, ok = candidate.vector_update(p, w, grad, state)
            pairs = [(w, ref), (p, ref.bfloat16())]
            pairs.extend((state[k], v) for k, v in opt.state[ref].items())
            if not ok.item() or any(not torch.equal(a.reshape(-1).view(torch.uint8),
                                                   b.reshape(-1).view(torch.uint8)) for a, b in pairs):
                raise RuntimeError(f"Vector Adafactor mismatch at size {n}, step {state['step'].item()}")
            count += 1
    _, ok = candidate.vector_update(p, w, torch.full_like(p, 1e30), {})
    if ok.item():
        raise RuntimeError("Failed to reject vector variance overflow")
    return count


@torch.no_grad()
def preflight(device, lr, *, raw=False, pipeline=False):
    from .codec import unpack, pack
    from .storage import MasterStore
    gen = torch.Generator(device=device).manual_seed(314159)
    candidate = (RawFactor if raw else MatrixFactor)(lr)
    count = 0
    for shape in ((257, 259), (512, 3072), (3072, 512)):
        p = torch.randn(shape, generator=gen, device=device, dtype=torch.bfloat16)
        ref = p.float()
        opt = torch.optim.Adafactor([ref], lr=lr, foreach=False)
        state = {}
        w = ref.clone()
        if pipeline:
            p = torch.nn.Parameter(p)
            store = MasterStore([("w", p)], route="raw" if raw else "split", overlap=True)
            store.write("w", w)
            store.finish(learn=False)
        for index, magnitude in enumerate((0., 1., 1e-7, 50., 0.003)):
            g = (torch.randn(shape, generator=gen, device=device, dtype=torch.bfloat16) * magnitude).float()
            ref.grad = g
            opt.step()
            if pipeline:
                try:
                    direct = candidate.pipeline_update(store, "w", g.bfloat16(), state)
                    store.finish()
                    if direct != (not raw and index > 0):
                        raise RuntimeError("Unexpected direct update count")
                    buf = store.buffers["w"].to(device)
                    ok = torch.isfinite(g).all()
                    if not raw and not torch.equal(store.norms["w"].view(torch.int32), ref.norm().view(torch.int32)):
                        raise RuntimeError("Stale master norm")
                except Exception:
                    store.abort()
                    raise
            else:
                buf, ok = candidate.update(p, w, g, state)
            w = buf if raw else unpack(buf, p)
            pairs = [(p, ref.bfloat16()), (w, ref)]
            if not raw:
                pairs.append((buf, pack(ref, ref.bfloat16())))
            pairs.extend((state[k], v) for k, v in opt.state[ref].items())
            for a, b in pairs:
                if not ok.item() or not torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)):
                    raise RuntimeError(f"Fused Adafactor mismatch at {shape}, step {state['step'].item()}, {a.dtype} {a.shape}")
            count += 1
    w = torch.ones(257, 259, device=device, dtype=torch.float32)
    _, ok = candidate.update(w.bfloat16(), w, torch.full_like(w, 1e30), {})
    if ok.item():
        raise RuntimeError("Fused Adafactor failed to reject overflow in variance factors")
    return count


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    print("matched updates", preflight(torch.device("cuda:0"), 1e-4))
