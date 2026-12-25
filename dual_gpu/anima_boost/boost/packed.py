"""Opt-in frozen Anima projections. One private bank per fusion worker."""
import torch


def fast_product(a, w):
    from torch.nn import functional as F
    per = F.ScalingType.TensorWise
    return F.scaled_mm(a.values, w.values.T, a.scales, per, w.scales, per,
                       output_dtype=torch.bfloat16, use_fast_accum=True)


class Bank:
    def __init__(self, model, hits):
        from rs_moss.ada import ada_fp8, gb206_accel, gb206_kernels, nvfp4
        device = model.blocks[0].mlp.layer1.weight.device
        arch = torch.cuda.get_device_capability(device)
        if arch not in ((8, 9), (12, 0)):
            raise ValueError("Anima packed projections require SM89 or SM120")
        self.ada = arch == (8, 9)
        self.encode = ada_fp8.encode if self.ada else gb206_kernels.encode
        self.reverse = self.encode if self.ada else nvfp4.encode
        self.product = fast_product if self.ada else gb206_accel._product
        self.dx = fast_product if self.ada else nvfp4.product
        self.bad = torch.zeros((), dtype=torch.int32, device=device)
        self.hits = hits
        self.originals = []
        try:
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                for b in model.blocks:
                    for layer in (b.mlp.layer1, b.mlp.layer2, b.self_attn.q_proj,
                                  b.self_attn.k_proj, b.self_attn.v_proj, b.self_attn.output_proj,
                                  b.cross_attn.q_proj, b.cross_attn.output_proj):
                        w = layer.weight
                        if w.requires_grad or w.dtype != torch.bfloat16 or not w.is_contiguous():
                            raise ValueError("Expected frozen contiguous BF16 weights")
                        f = self.encode(w, self.bad)
                        r = (gb206_accel._Packed(f.values.T.contiguous(), f.scales)
                             if self.ada else self.reverse(w.T.contiguous(), self.bad))
                        # The worker never saves the base model. Keep CPU originals for cleanup.
                        self.originals.append((w, w.detach().cpu()))
                        w.data = f.values
                        w._rs_panel = (self, f, r)
                self.check()
        except BaseException:
            self.close()
            raise

    def check(self):
        if self.bad.item():
            raise FloatingPointError("Nonfinite input to Anima lossy projection")

    def close(self):
        for w, original in self.originals:
            w.data = original
            del w._rs_panel
        self.originals.clear()


def mm(x, panel, reverse=False, shared=None, peaks=None):
    bank, f, r = panel
    with torch.autocast("cuda", enabled=False):
        if peaks is not None and shared is None:
            if peaks.numel() != ((len(x)+63)//64)*64 or x.shape[1] != 8192:
                raise ValueError("Invalid MLP range tiles")
            encoder = bank.reverse if reverse else bank.encode
            shared = encoder(x, bank.bad, peaks=peaks)
        if reverse:
            y = bank.dx(shared if shared is not None else bank.reverse(x.contiguous(), bank.bad), r)
            bank.hits["fp8_dx" if bank.ada else "nvfp4_dx"] += 1
        else:
            a = shared if shared is not None else bank.encode(x.contiguous(), bank.bad)
            y = bank.product(a, f) if bank.ada else bank.product(a, f, output_dtype=torch.bfloat16)
            bank.hits["fp8_forward" if bank.ada else "mxfp8_forward"] += 1
    return y[:len(x)]


class _Snapshot(torch.autograd.Function):
    @staticmethod
    def forward(ctx, param, view):
        return view

    @staticmethod
    def backward(ctx, grad):
        return grad.float(), None


def cast(param):
    snapshot = getattr(param, "_rs_bf16", None)
    if snapshot is None or snapshot[0] != param._version:
        return param.bfloat16()
    return _Snapshot.apply(param, snapshot[1])


def gradient(g, scale, panel, need_dx, peaks=None):
    # Write the adapter input while packing the same values for frozen dX.
    if not need_dx or panel is None or scale == 1:
        return (g if scale == 1 else g * scale), None
    bank = panel[0]
    with torch.autocast("cuda", enabled=False):
        if bank.ada:
            z = torch.empty_like(g)
            return z, bank.reverse(g, bank.bad, peaks=peaks, factor=scale, z=z)
        return bank.reverse(g, bank.bad, peaks=peaks, factor=scale)
