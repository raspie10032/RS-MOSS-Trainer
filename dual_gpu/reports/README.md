# Dual GPU LoRA training reports

These runs used an RTX 4070 Ti SUPER, an RTX 5060 Ti and a Ryzen 7 9800X3D running asynchronous AdamW. Both used 1 MP buckets and ten epochs. The figures count image presentations, including repeats across epochs. They measure training time and exclude cache preparation and export.

| Model | Rank / alpha | Images processed | Timed images | Training time | Images/h |
|---|---:|---:|---:|---:|---:|
| [MOSS-Image Base](#moss) | 32 / 16 | 17,020 | 17,014 | 2h 55m 38s | 5,812 |
| [Anima Base v1.0](#anima) | 128 / 64 | 26,950 | 26,950 | 1h 58m 02s | 13,700 |

Throughput uses total timed images divided by total measured hours. These are separate training runs with different models and datasets. The reports are in Korean. Each standalone SVG embeds the sample images.

## MOSS

[Download SVG](https://raw.githubusercontent.com/raspie10032/RS-MOSS-Trainer/main/dual_gpu/reports/moss/MOSS-Fusion.svg) · [Full PNG](moss/MOSS-Fusion.png) · [Epoch CSV](moss/epochs.csv)

Epochs 1–4 used fixed allocation. Epochs 5–10 used dynamic allocation and a fresh AdamW state initialized with the epoch 4 model weights. Timing began at the first completed update in each segment, excluding five images and one image respectively. The totals exclude 311 images from an interrupted attempt and restart downtime.

The five sample rows show the base model, single-GPU LoRA and dual-GPU LoRA from left to right.

![MOSS training timeline, device allocation and five sample triples](moss/MOSS-Fusion.png)

## Anima

[Download SVG](https://raw.githubusercontent.com/raspie10032/RS-MOSS-Trainer/main/dual_gpu/reports/anima/Anima-N5.svg) · [Full PNG](anima/Anima-N5.png) · [Epoch CSV](anima/epochs.csv)

The CSV records mean, median and peak loss, including the increase in epochs 8–9. The logs do not establish its cause. Each of the five sample pairs uses the same prompt and seed for the base model and the N5 LoRA.

![Anima N5 training throughput, loss and five sample pairs](anima/Anima-N5.png)
