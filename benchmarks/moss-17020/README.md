# MOSS Base LoRA on one RTX 5060 Ti 16 GB

[한국어](README.ko.md) · [Full-size PNG](report-en.png) · [Download standalone SVG (25 MiB)](https://raw.githubusercontent.com/raspie10032/RS-MOSS-Trainer/main/benchmarks/moss-17020/report-en.svg)

The integrated RS trainer completed **17,020 LoRA steps in 11 h 54 min 16 s** with [Blackwell MXFP8 Dense](../../experiments/uhd/MXFP8.md) (`linear8-dense`). At batch size 1, that averages **2.518 seconds per step** or **1,430 samples per hour**. Peak allocated GPU memory reached **11.79 GiB**.

![Loss and speed by epoch, transfer volume and five scenes with the base model, epoch 5 and epoch 10](report-en.png)

## Reading the results

- **Timing.** The progress timer includes the final save and excludes preparation. Each epoch covers 1,702 steps. Epoch 7 took 2.651 s/step, up from 2.468 in epoch 6. Epoch 8 returned to 2.496. The timings alone cannot identify the cause.
- **Transfers.** For weights sent to the GPU and activations sent to the CPU, the trainer logged 180.81 TB against 271.42 TB of uncompressed payloads. The difference was **90.61 TB (33.4%)**. These counters exclude activation transfers back to the GPU and other PCIe traffic. The raw sizes come from the same run.
- **Images.** Each row holds the prompt and seed fixed. From left to right, the columns show the base model, step 8,510 and step 17,020. Notice how the barista's pose changes by epoch 5 while the lighthouse stays in a similar position across all three versions.
- **Limits.** MXFP8 quantization is lossy. The five scenes show how the LoRA changes the base output. Isolating the effect of quantization would require a matched BF16 training run. The chart uses rounded training `avr_loss` at each epoch boundary. No validation set was scored.

[Training and inference settings](settings.txt) · [Five prompts and seeds](prompts.txt) · [Epoch timings and loss](epochs.csv) · [Transfer counters in bytes](transfer.csv)
