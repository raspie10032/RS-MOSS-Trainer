# RS MOSS Trainer

**English** · [한국어](README.ko.md)

[Dual GPU LoRA for MOSS and Anima](dual_gpu/) · Experimental Linux CLI for Ada + Blackwell with asynchronous CPU AdamW. [Training reports](dual_gpu/reports/)

Train **LoRA adapters** or **fine-tune the full MOSS-Image Base diffusion transformer (DiT)** on a single NVIDIA GPU with BF16 support.

[Download the GUI](https://github.com/raspie10032/RS-MOSS-Trainer/releases/latest) · [Desktop setup and usage](docs/desktop.md) · [LoRA setup](docs/guide.md) · [Full fine-tuning](finetune/README.md)

The Linux GUI lets you run stock LoRA, Ada Boost, and Blackwell Boost, prepare caches, and fine-tune the full DiT. The download contains Python source. Set up the training environment and model separately. Windows and WSL2 remain untested. Most setup guides are in Korean.

[![English illustration of the training settings and sample log](docs/desktop-en.png)](docs/desktop.md)

The [source version](https://github.com/raspie10032/RS-MOSS-Trainer/archive/refs/heads/main.zip) opens in **English** by default. Use the top-right menu to switch to **한국어**. The GUI remembers your choice. The illustration above shows a sample log.

## Training report · RTX 5060 Ti 16 GB

The integrated RS trainer completed **17,020 LoRA steps in 11 h 54 min 16 s** with Blackwell MXFP8 Dense. It averaged **2.518 s/step** at batch size 1 and peaked at **11.79 GiB** of allocated GPU memory.

[Read the English report](benchmarks/moss-17020/README.md) · [한국어 학습 리포트](benchmarks/moss-17020/README.ko.md)

The report compares five prompts across the base model and the epoch 5 and 10 checkpoints. MXFP8 quantization can change training results. This run had no matched BF16 control to isolate its effect on image quality.

## Choose a training mode

| Goal | Where to start | Output |
|---|---|---|
| Compare stock and accelerated LoRA | [Setup and usage](docs/guide.md) · [Benchmarks](benchmarks/README.md) | LoRA |
| Train LoRA with variable input lengths | [Ada](experiments/uhd/ADA.md) · [Blackwell](experiments/uhd/BLACKWELL.md) | LoRA |
| Use lossy MXFP8 acceleration on Blackwell | [Source installation and 200-step comparison](experiments/uhd/MXFP8.md) | LoRA |
| Train LoRA at 4K or with limited VRAM | [UHD guide](experiments/uhd/RUN.md) | LoRA |
| Fine-tune the full DiT (experimental) | [Training, resuming, MXFP8 Dense and lossless compression](finetune/README.md) · [50-step validation](benchmarks/ft50/README.md) | Standalone BF16 DiT |
| Stream FP32 master weights in another trainer | [master_stream API](finetune/master_stream/README.md) | Python module |

For standard LoRA and full fine-tuning, run `bootstrap.py` from the repository root. It sets up separate copies of [stock sd-scripts v0.12.2](https://github.com/kohya-ss/sd-scripts/tree/11d8cedd0c67b93a10f8b2d75f43554f6f12c794) and the RS-patched version. Install the Ada, Blackwell, and UHD LoRA profiles separately under `experiments/uhd/`.

## Full fine-tuning · RTX 5060 Ti 16 GB

This run updated all 5,082,308,608 DiT parameters across the model, including all 42 MOSS blocks. The text encoder and VAE stayed frozen, and training used their cached outputs.

| 832×1216 · 50 steps | Initial RS implementation | Boost |
|---|---:|---:|
| Training time (s/step) | 21.189 | **7.956** |
| FP32 master weight storage (GiB) | 18.93 | **10.06** |
| Relative throughput | 1.00× | **2.66×** |

With identical inputs, the loss at every step and the final model, master weights, optimizer state, and RNG state matched bit for bit. This comparison measures the combined effect of several optimizations against the initial RS implementation. Timing excludes loading, cache preparation, and saving. [Test conditions and limitations](benchmarks/ft50/README.md)

## Variable-length LoRA on Blackwell and Ada (experimental)

[Blackwell setup and validation](experiments/uhd/BLACKWELL.md) · [Ada setup and validation](experiments/uhd/ADA.md) · [Shared code](experiments/uhd/rs_moss/ada)

Choose a profile in `experiments/uhd/`. Both support variable input lengths, `--rank`, and `--alpha`. The trainer checks the specialized kernels for each input length and uses available memory to decide which activations to keep or recompute.

| GPU and option | Mixed 1K, stock → Boost (s/step) | Throughput gain | Swapped blocks | Version tested |
|---|---:|---:|---:|---|
| RTX 5060 Ti 16 GB · `--blackwell` | 7.199 → 3.569 | **2.02×** | 18 → 18 | Public implementation |
| RTX 4070 Ti SUPER · `--ada-1k` | 3.141 → 0.951 | **3.30×** | 32 → 18 | Earlier Ada 1K prototype |

Each row compares 12 measured steps after 6 warm-up steps on the same GPU with BF16, batch size 1, and rank/alpha 32/32. The two GPUs used different swap settings and were tested at different times. See the individual guides for other ranks and input lengths.

**Blackwell 1K** · [Full report (PDF)](experiments/uhd/report/blackwell/MOSS-Blackwell-1K-en.pdf) · [Speed and memory](experiments/uhd/report/blackwell/01-results-en.png) · [Algorithm](experiments/uhd/report/blackwell/02-algorithm-en.png) · [Transfer waits](experiments/uhd/report/blackwell/03-bottleneck-en.png) · [Bitwise checks](experiments/uhd/report/blackwell/04-validation-en.png)

## 4K LoRA (experimental)

[Code and benchmarks](experiments/uhd) · [Run guide](experiments/uhd/RUN.md) · [PDF report](experiments/uhd/report/MOSS-4K-LoRA-en.pdf) · [Algorithm diagram](experiments/uhd/report/MOSS-4K-algorithm-en.png) · [Measurements (CSV)](experiments/uhd/report/measurements.csv)

At 3840×2160 on an RTX 4070 Ti SUPER 16 GB, stock LoRA ran out of memory during the first step with a 13,600 MiB PyTorch allocation cap. The experimental trainer completed six steps and saved a checkpoint with a 6,144 MiB cap. Observed peak memory usage across the entire card was 6,566 MiB.

Build and run the experimental trainer in its own directory to leave the standard trainer unchanged.

[![How 4K LoRA uses activation caching, split backpropagation and smaller buffers](experiments/uhd/report/MOSS-4K-algorithm-en.png)](experiments/uhd/report/MOSS-4K-algorithm-en.svg)

**4K report figures** · [Training times](experiments/uhd/report/01-comparison-en.png) · [Activation storage](experiments/uhd/report/02-replay-en.png) · [dQ and SiTU](experiments/uhd/report/03-kernels-en.png) · [Checkpoint validation](experiments/uhd/report/04-validation-en.png)

## Standard LoRA benchmarks

![Reusing activations from the forward pass during backpropagation](docs/replay-en.png)

| GPU | Stock sd-scripts v0.12.2 → RS prototype (s/step) | Time saved | Relative throughput | Peak allocated VRAM (MiB) |
|---|---:|---:|---:|---:|
| RTX 4070 Ti SUPER | 3.2324 → 1.3028 | **59.70%** | **2.48×** | 9,825 → 12,418 |
| RTX 5060 Ti | 7.2594 → 3.7973 | **47.69%** | **1.91×** | 9,825 → 12,418 |

Both GPUs used the same checkpoint, input order, and uncompressed transfers. The prototype combined activation reuse, kernel fusion, and deterministic attention backward passes. Timing excludes model loading, cache preparation, and saving.

| Validation | Matches |
|---|---:|
| Prototype loss and gradient norm | 24/24 steps per GPU |
| Prototype weights, gradients, AdamW state, and RNG state | 5/5 snapshots per GPU |
| Intermediate and final LoRA checkpoints from the standalone trainer (RTX 4070 Ti SUPER) | 756/756 tensors in each |

The speed measurements come from the prototype. After porting the optimizations to the standalone trainer, we checked saved checkpoints from a short run. Results may vary in longer runs or other environments.

## Standard LoRA requirements and settings

| Item | Details |
|---|---|
| Environment | Linux, one NVIDIA GPU, PyTorch 2.14.0+cu130, Triton 3.8.0 |
| Training | BF16, batch size 1, rank/alpha 32/32, AdamW |
| System memory | Boost checks for at least 28,000 MiB of available RAM at startup |
| Modes | `stock` and `boost` |

[License](LICENSE) · [Attribution](NOTICE)
