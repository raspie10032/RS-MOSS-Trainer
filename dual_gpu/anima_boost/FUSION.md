# Anima dual GPU LoRA

Run from the same sd-scripts checkout and Python environment used by train_anima.py.
Use an existing cached Anima training dataset. Populate latent and text caches
before launching workers to avoid concurrent cache writes.

Replace the script and its optional Ada flag with

```bash
python "$REPO/anima_boost/fusion_train.py" --devices 0,1 --host-avx512 \
  --group-size 7 --output "$NEW_RUN" -- "${ANIMA_ARGS[@]}"
python "$REPO/anima_boost/verify_fusion.py" "$NEW_RUN" "$OUTPUT_NAME"
```

Device order is Ada then Blackwell. Omit --host-avx512 on unsupported CPUs.
ANIMA_ARGS contains the usual BF16 Anima DiT-only networks.lora_anima options,
including --output_name, a fixed seed, constant AdamW LR, batch 1, gradient
accumulation 1, loader workers 0, both disk cache flags and --max_train_steps.
Remove --output_dir, --save_state, --save_state_on_train_end and --resume.
Replace --max_train_epochs with --max_train_steps equal to epochs times
ceil(dataset length including repeats / group size). No validation dataset.

Each worker claims individual images from the group and submits one gradient
per nonempty local subset. CPU AdamW applies arrivals without an age bound.
The sequence of updates is timing dependent. Checkpoints flush both workers.
Use ada/weights for export. Optimizer resume is unsupported. The verifier
checks position coverage, updates and both final exports. Its time window
includes the first training group and excludes loading and final file writing.
For full epochs with no repeats or duplicate latents, append the expected unique image count to the verification command to check latent hash coverage across epochs.

Anima fusion reserves GPU space for adapter casts while the host holds AdamW
moments. Linux workers default to expandable CUDA segments unless an allocator
configuration is already set. Set PYTORCH_ALLOC_CONF=expandable_segments:False
to disable this. Each nonempty training group can upload its gradient while
reading a published snapshot. Workers recheck its version after submission.
Checkpoint groups still read the synchronized FP32 master.

The two workers each stage up to 512 MiB of latent and text cache payloads
in host memory. Set RS_ANIMA_RAM_MIB=0 to disable staging or specify a
per-worker budget in MiB. The remaining entries stay on disk. Supported
intermediate BF16 safetensors exports use an independent CPU snapshot and a
background writer per worker. Allow extra RAM for both snapshots and casts.

Direct blocks share the rotary table within a forward pass. Checkpointed
blocks rebuild it so backward replay sees the original operation sequence.
With enough VRAM the host optimizer path retains normalized Q/K values.
On the 36-SM Blackwell GPU, streamed self-attention at 3840–4096 tokens
uses groups of four heads. The runtime checks dQ, dK and dV against native
deterministic FlashAttention before timing that route.

## Opt-in lossy projections

Add `--lossy` before the argument separator for SM89 Ada and SM120 Blackwell.
The training workers pack frozen MLP, self-attention and cross-attention
query/output matrices once. Ada uses tensor-scaled E4M3 with fast accumulation.
Blackwell uses MXFP8 forward and NVFP4 for the frozen input derivative.
The three self-attention projections share one packed input. Cross-attention
keys and values and the trainable adapter products keep BF16 inputs.
The CPU optimizer and accumulated gradients stay FP32. The BF16 publication
is reused for adapter products until a full master refresh. Expect numerical
differences. No convergence or image quality equivalence has been established.
Use the standalone exported adapter for inference. Do not sample or export
the packed training base in this mode.

Lossy workers allow nondeterministic Flash Attention backward. The backward
call restores the previous deterministic setting on return or error. Run
training in dedicated worker processes because this setting is process-wide.
The default path keeps its original attention implementation.

Report images/hour from the first worker start through the last worker
finish, including epoch barriers. Model loading, cache construction and
final file writes are outside this interval. A group is not an AdamW step.
