"""Stage complete, small Anima disk caches in the dataset's native RAM fields."""
import os


def stage(dataset, latent, text, budget):
    if budget <= 0 or text is None or latent is None or text.supports_multiple_caption_candidates:
        return 0, 0
    import torch
    used = count = 0
    for ds in dataset.datasets:
        for info in getattr(ds, "image_data", {}).values():
            if (info.latents is not None or info.text_encoder_outputs is not None
                    or not info.latents_npz or not info.text_encoder_outputs_npz):
                continue
            z, size, crop, flip, mask = latent.load_latents_from_disk(info.latents_npz, info.bucket_reso)
            outputs = text.load_outputs_npz(info.text_encoder_outputs_npz)
            # Mirror the disk branch in sd-scripts, including FP32 promotion.
            z, flip, mask = [torch.FloatTensor(x) if x is not None else None for x in (z, flip, mask)]
            cost = sum(x.nbytes for x in (z, flip, mask, *outputs) if x is not None)
            if used + cost > budget:
                return count, used
            info.latents, info.latents_flipped, info.alpha_mask = z, flip, mask
            info.latents_original_size, info.latents_crop_ltrb = size, crop
            info.text_encoder_outputs = outputs
            used += cost
            count += 1
    return count, used


def stage_anima(dataset):
    from library.strategy_base import LatentsCachingStrategy, TextEncoderOutputsCachingStrategy
    mib = int(os.getenv("RS_ANIMA_RAM_MIB", "512"))
    if mib < 0:
        raise ValueError("RS_ANIMA_RAM_MIB must be nonnegative")
    count, used = stage(dataset, LatentsCachingStrategy.get_strategy(),
                        TextEncoderOutputsCachingStrategy.get_strategy(), mib << 20)
    print("Fusion RAM cache", count, "images,", used >> 20, "MiB", flush=True)
