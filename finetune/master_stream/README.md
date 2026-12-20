# FP32 master streaming for BF16 fine-tuning

This package depends on PyTorch. It does not import a model or training framework. The optional CUDA kernels use Triton. See [the test driver](../check_common.py) and [MOSS results](../../benchmarks/ft50/master-comparison.csv).

## Storage contract

For each finite FP32 master with a finite BF16 cast, keep the live BF16 weight on the compute device. Save the low 16 bits and a bit indicating whether rounding incremented the high word. Recover the original high word by subtracting the flag modulo 65536. This requires the same BF16 anchor throughout the update. The residual alone is not a checkpoint. Use normal nearest-even BF16 casts with subnormals preserved. Do not enable flush-to-zero or substitute stochastic rounding.

For N values the auxiliary storage is 2N + ceil(N/8) bytes. With the live BF16 weight the total approaches 33 bits per value. Tensors smaller than min_elements (default 65536) keep a full FP32 master. Optimizer moments are separate and stay on the compute device. Dense AdamW moments can still exhaust memory. The code materializes a working FP32 tensor per update.

## Automatic storage selection

Pass `route="auto"` to MasterStore, LeafStep, GroupedStep or StreamStep. Inspect `worker.store.decision` for the selected mode, reason, available bytes and scratch timings. Recreate the worker to reselect at a checkpoint boundary. Omit route to retain existing split behavior.

* `resident` keeps FP32 masters on the compute device. Auto prefers this when the masters and the larger of `reserve_mib` (default 3072) and estimated working space fit. CPU auto always uses this mode.
* `raw` offloads full FP32 masters. `split` offloads 17-bit residuals for eligible tensors. Both support CUDA lookahead with `overlap=True`. Parallel StreamStep keeps small masters on the GPU.
* Auto checks estimated transfer buffers and available Linux host RAM minus `host_reserve_mib` (default 4096). If both offload modes fit, the split median must beat raw by more than 5% on synthetic round trips. This includes the specialized fused update when enabled. Other optimizers use a simple addition during the probe. The probe uses separate parameters and checks recovered FP32 and BF16 bytes.
* Budget for future activations, optimizer state and other processes explicitly. These estimates cannot ensure a full step fits. Host memory probing uses /proc/meminfo when available and does not account for cgroup limits. Never retry a partially applied update. Manual modes skip the automatic budget and performance checks.

## Optional Adafactor pipeline

Use `StreamStep(model, lr, route="auto", fused=True, overlap=True, parallel=True, depth=4, pipeline=True)` for the single-device CUDA training path. This targets PyTorch Adafactor defaults with a fixed learning rate. It requires Triton. The MOSS CLI runs byte checks before training. Other callers should run the same checks in `fused_factor.py` on their target device.

1. Request the offloaded bytes and compute both FP32 factored statistics and the update norm before waiting for the upload. Use a private FP32 gradient buffer for the update direction.
2. For split storage, decode each weight inside the update kernel once the previous norm is available. Write the BF16 anchor and packed residual together. Reuse direction storage for the updated FP32 norm input, retaining PyTorch's reduction order. The first update after initialization, restore or reseed computes the norm from the current master. The cache is never serialized.
3. Raw offload also overlaps statistics with the upload. Resident masters skip the transfer pipeline. With parallel updates, all three routes compute small vector RMS scaling on the GPU. To try just the vector path, use `fused_vectors=True` with parallel updates and omit `pipeline`.

## Typical integration

Start with trainable contiguous BF16 leaves on a single CPU or the current CUDA device. No shared storage. Missing masters initially expand from BF16 exactly. For a pretrained FP32 source, call worker.store.write(name, original_fp32.to(device)) for each trainable parameter followed by worker.store.finish(learn=False) before forward.

```python
import torch
from master_stream import LeafStep

worker = LeafStep(
    model.named_parameters(remove_duplicate=False),
    lambda name, slot: torch.optim.Adafactor([slot], lr=1e-4, foreach=False),
    split=True, overlap=next(model.parameters()).is_cuda, depth=4,
)
for batch in batches:
    model.zero_grad(set_to_none=True)
    loss = compute_loss(model, batch)
    loss.backward()
    # Finish accumulation, unscaling and any global clipping before step().
    worker.step()
```

Use route="raw" as the full offloaded master control. Overlap pins the offloaded storage on the host and prefetches by previous update order. Depth ranges from 1 to 6. Check host memory before enabling this. LeafStep requires per-parameter optimizer semantics and lazily initialized states. It creates one optimizer per leaf. StreamStep is the specialized PyTorch Adafactor path with fixed settings and optional CUDA fusion. It expects gradients for all trainable leaves every step.

For sd-scripts, keep one optimizer with multiple groups through GroupedStep. The factory receives a mapping of names to temporary FP32 slots and must preserve membership and order. Example for the tested sd-scripts library on PYTHONPATH

```python
from transformers import Adafactor
from library.adafactor_fused import patch_adafactor_fused
from master_stream import GroupedStep

def make_optimizer(slots):
    opt = Adafactor(list(slots.values()), lr=1e-4, relative_step=False,
                    scale_parameter=False, warmup_init=False)
    patch_adafactor_fused(opt)
    return opt

worker = GroupedStep(model.named_parameters(remove_duplicate=False), make_optimizer,
                     split=True, overlap=True, depth=4)
model.zero_grad(set_to_none=True)
worker.backward(compute_loss(model, batch))
```

This last example requires CUDA. Advance learning rates on worker.optimizer.param_groups once per completed update. Never call the empty-slot optimizer's step directly. The adapter uses step_param on FP32 slots. The original sd-scripts BF16 stochastic rounding path has different semantics. An upstream option must explicitly opt into persistent FP32 masters. Compare with an independent FP32 master control using the same optimizer, gradients, rounding and learning rates.

## Boundaries and recovery

- Use worker.backward(loss) only when each parameter finishes once per update, without accumulation, gradient scaling, distributed reduction or global clipping. Otherwise use ordinary backward and worker.step() after gradient processing. Skip the entire update on overflow. Only single-device training has been tested.
- The version check detects normal in-place changes. Writes through .data, raw kernels or aliases can bypass it. Do not swap out anchors. If a step fails, discard the partially updated model and optimizer and restore a known-good checkpoint.
- LeafStep and GroupedStep state_dict() materialize all FP32 masters on CPU and include optimizer state. Serialize immediately after a successful step. Save the model, buffers, scheduler, input position and RNG separately. Restore the model first, create a fresh worker, then load_state_dict using the same parameter names and groups. Compressed storage settings may change. Full-sized save and readback were tested with MOSS StreamStep only.
- For low-level use, MasterStore.read(name) returns a fresh FP32 tensor. Call write(name, updated) once per updated leaf, then finish() before forward or export. External streams must be joined before finish. Use tensors() to export masters one at a time.

## Verification from the parent directory

```bash
python check_routing.py
python check_routing.py --cuda
python check_common.py
python check_common.py --sd-scripts /path/to/sd-scripts
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 python check_common.py --cuda --sd-scripts /path/to/sd-scripts
```

Run with assertions enabled. The tested library/adafactor_fused.py SHA-256 is f300446a375002cba77f5ca44d1948a848666ca9b789987b911844e0786e79cc. Tests compare byte representations within each device. The reduced Anima test uses one checkpointed block, variable context length and four updates. Separate tests cover nonfinite values, aliasing, conditional gradients, optimizer group ordering and storage changes with gradient accumulation and clipping.
