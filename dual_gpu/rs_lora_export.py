"""Preserve fractional network alpha without increasing the adapter weight size."""


class AlphaExportMixin:
    def _save_model(self, *, args, unwrapped_nw, save_dtype, **kwargs):
        import torch

        save = super()._save_model
        if save_dtype == torch.bfloat16:
            alpha = torch.tensor(args.network_alpha, dtype=torch.float32, device="cpu")
            if not torch.equal(alpha, alpha.bfloat16().float()):
                def cast_for_export(module, state, prefix, metadata):
                    # sd-scripts normally casts every tensor, including alpha.
                    # Convert here so its own metadata hashes cover the final bytes.
                    for key, value in state.items():
                        dtype = torch.float32 if key.endswith(".alpha") else save_dtype
                        state[key] = value.detach().to(device="cpu", dtype=dtype, copy=True)

                # Scope the hook to this one weight export. Accelerate's training
                # checkpoints and the model's live parameters stay untouched.
                with unwrapped_nw.register_state_dict_post_hook(cast_for_export):
                    return save(args=args, unwrapped_nw=unwrapped_nw, save_dtype=None, **kwargs)
        return save(args=args, unwrapped_nw=unwrapped_nw, save_dtype=save_dtype, **kwargs)
