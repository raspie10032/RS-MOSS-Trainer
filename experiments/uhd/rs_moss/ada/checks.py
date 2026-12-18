"""Run once per exact length, before saving training activations."""

import torch

from . import ffn, ffn_input, rank32, skin_epilogue, tail_first


def equal(x, y):
    return x.shape == y.shape and torch.equal(x.view(torch.int16), y.view(torch.int16))


@torch.no_grad()
def probe(n, device, rank=32, scale=1.0):
    from library.moss_training_ops import _table, situ

    rng = torch.Generator(device=device).manual_seed(13791 + n)

    def sample(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device=device, generator=rng)

    result = dict(rank=rank, scale=scale, dd=False, dp=False, du=False)
    a, h = sample(n, 3072), sample(n, rank)
    d = sample(3, rank, 3072)
    combined = a @ d.flatten(0, 1).T
    result["merge"] = all(equal(y, a @ w.T) for y, w in zip(combined.split(rank, 1), d))
    w = sample(3072, 3072)
    up = d[0].T.contiguous()
    low = (h @ up.T) * scale
    result["square"] = equal(skin_epilogue.square(a, w.T, h, up, True, scale=scale), (a @ w.T) + low)
    # The FFN output uses the same adapter expansion even when the full
    # square kernel passed. Probe the low-rank products independently.
    result["expand"] = equal(rank32.expand(a.clone(), h, up, True, scale=scale), a + low)
    low = h @ d[1]
    result["expand_dx"] = equal(rank32.expand(a.clone(), h, d[1], False), a + low)
    result["reverse"] = equal(skin_epilogue.square(a, w, h, d[1], False), (a @ w) + low)
    cfg = skin_epilogue.square_config(a, False, chain=True, rank=rank)
    prev = combined.new_zeros(a.shape)
    prev.copy_(a)
    expected = (a + low) + (a @ w)
    first = skin_epilogue.project(a, w, h, d[1], False, None, None, cfg)
    chained = skin_epilogue.project(a, w, h, d[1], False, prev, None, cfg)
    result["chain"] = equal(first, (a @ w) + low) and equal(chained, expected)
    del w, d, combined, low, up, prev, expected, first, chained
    table = _table(device)
    w, u = sample(16384, 3072), sample(16384, rank)
    # Two rank fragments put pressure on registers in the 128-row Ada tile.
    # Use the probed configuration for the whole bucket.
    result["pair_cfg"] = ((64, 128, 64, 4, 3, 8)
                          if 32 < rank <= 64 and torch.cuda.get_device_capability(device) == (8, 9)
                          else (128, 128, 64, 4, 2, 32))
    pair, y = ffn.paired(a, w.T, h, u, table[:, :2].T.contiguous(), result["pair_cfg"], scale=scale)
    result["pair"] = equal(pair, (a @ w.T) + (h @ u.T) * scale) and equal(y, situ(*pair.chunk(2, -1)))
    del pair, y, u
    pair = sample(n, 16384)
    base, dh, d = sample(n, 8192), sample(n, rank), sample(rank, 8192)
    lut = ffn.pack_lut(table)
    with torch.enable_grad():
        x = pair.detach().requires_grad_()
        y = situ(*x.chunk(2, -1))
        dy = base + (dh @ d)
        result["expand_dy"] = equal(rank32.expand(base.clone(), dh, d, False), dy)
        ref, = torch.autograd.grad(y, x, dy)
        del dy
    ref_dd, ref_du = dh.T @ y, ref.T @ h
    # The fused gradient reductions have a 32-wide accumulator and
    # compute du1 from raw dSiTU. Only unit scale may use that product.
    specialized = rank == 32 and scale == 1.0
    if not specialized or torch.cuda.get_device_capability(device) == (12, 0):
        from .bw_situ import apply
        dp, out = apply(pair, base, dh, d, *lut)
        result['bw_situ'] = equal(ref, dp) and equal(y, out)
        del out, dp
        if specialized and 160 <= n <= (2**31 // 16384) - 128:
            from .bw_reduce import fused
            dp, dd, du = fused(pair, base, dh, d, h, *lut)
            result['bw_reduce'] = equal(ref, dp) and equal(dd, ref_dd) and equal(du, ref_du)
            del dp, dd, du
    del x, y
    # The trailing K fragment that cuBLAS visits first can be 32 or
    # 64 rows wide. Only probe a second order if it is actually distinct.
    for tile in ((32, 64) if specialized else ()):
        dp, dd, du = tail_first.fused(pair, base, dh, d, h, *lut, (tile, 64, 4, 2, True))
        candidate = equal(dp, ref), equal(dd, ref_dd), equal(du, ref_du)
        del dp, dd, du
        if tile == 32 or all(candidate):
            result["dp"], result["dd"], result["du"] = candidate
            result["tile"] = tile
        if all(candidate) or n % 64 < 32:
            break
    if not (result["dp"] and result["dd"]):
        # Recompute both gradient products from native SiTU in this case.
        result["du"] = False
    del pair, base
    down = d[:, :3072].contiguous()
    result["dx"] = equal(
        ffn_input.run(ref, w, dh, down, ffn_input.config(device)), (ref @ w) + (dh @ down)
    )
    return result
