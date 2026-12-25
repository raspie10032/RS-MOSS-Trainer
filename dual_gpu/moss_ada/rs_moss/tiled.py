"""Overlap-add no-grad FLUX.2 encoding. Returns unnormalized, unpatchified means."""
import torch

def cache_suffix(tile, overlap):
    # The sd-scripts size parser expects exactly one suffix after _WxH.
    # Keep the wildcard *_moss.npz reserved for whole-frame encoding.
    starts(tile, tile, overlap)
    return f"_mosstilev1t{tile}o{overlap}.npz"

def starts(length, tile, overlap):
    if tile <= 0 or not 0 < overlap < tile or any(x % 8 for x in (tile, overlap, length)):
        raise ValueError("tile, image and overlap must align with the 8x VAE grid")
    if length <= tile:
        return [0]
    # Spread the overlap, avoiding a very short tile on the right or bottom.
    steps = (length - overlap - 1) // (tile - overlap)
    return [8 * ((i * (length - tile) // 8) // steps) for i in range(steps+1)]

def axis(stops, i, n, dev):
    w = torch.ones(n, device=dev, dtype=torch.float32)
    for neighbor in (i-1, i+1):
        if 0 <= neighbor < len(stops):
            length = n - abs(stops[i] - stops[neighbor]) // 8
            if length > 0:
                ramp = torch.arange(1, length+1, device=dev, dtype=torch.float32)/(length+1)
                if neighbor < i:
                    w[:length].mul_(ramp)
                else:
                    w[-length:].mul_(ramp.flip(0))
    return w

@torch.no_grad()
def tiled(encode, x, tile=1280, overlap=192):
    h,w = x.shape[-2:]
    ys,xs = starts(h,tile,overlap),starts(w,tile,overlap)
    if len(ys)==len(xs)==1:
        return encode(x)
    out = None
    for j,y in enumerate(ys):
        for i,x0 in enumerate(xs):
            patch = x[...,y:y+tile,x0:x0+tile].contiguous()
            z = encode(patch)
            a,b = z.shape[-2:]
            assert (8*a,8*b) == patch.shape[-2:]
            if out is None:
                out=torch.zeros((*z.shape[:-2],h//8,w//8),device=z.device,dtype=torch.float32)
                norm=torch.zeros_like(out[0,0])
                dtype=z.dtype
            weight=axis(ys,j,a,z.device)[:,None]*axis(xs,i,b,z.device)[None,:]
            region=(slice(y//8,y//8+a),slice(x0//8,x0//8+b))
            out[...,region[0],region[1]].add_(weight*z.float())
            norm[region].add_(weight)
            del z,patch
    if not (norm>0).all():
        raise RuntimeError("Tiling left uncovered pixels")
    return out.div_(norm).to(dtype)

def install(vae, tile, overlap):
    original = vae.AutoEncoder.encode
    def encode(self,x):
        if torch.is_grad_enabled():
            raise RuntimeError('VAE tiling is cache-only')
        z=tiled(lambda patch: original(self,patch),x,tile,overlap)
        print("TILED VAE", tile,overlap,tuple(x.shape),tuple(z.shape),torch.cuda.max_memory_allocated()/2**20,flush=True)
        return z
    vae.AutoEncoder.encode=encode
