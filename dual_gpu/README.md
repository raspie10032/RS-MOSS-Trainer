# Dual GPU LoRA · MOSS and Anima

Experimental Linux CLI for one Ada GPU (SM 8.9) and one Blackwell GPU (SM 12.0).
The [single-GPU trainer](../README.md) has a separate runtime. This CLI supports LoRA training only.

[Training reports and epoch data](reports/) · MOSS (5,812 images/h) and Anima (13,700 images/h)

| Preset | Ada forward / input gradient | Blackwell forward / input gradient | Rank / alpha | Images per group |
|---|---|---|---:|---:|
| MOSS-Image Base | FP8 / FP8 | MXFP8 / NVFP4 | 32 / 16 | 4 |
| Anima Base 2B | FP8 / FP8 | MXFP8 / NVFP4 | 128 / 64 | 7 |

Each GPU holds its own model and claims examples dynamically. The shared
[launcher](moss_ada/fusion.py) also distributes disk cache work. CPU AdamW
applies arriving gradients without a staleness limit. Workers can train on
older weights. Results depend on timing and quantization. Quality equivalence
with BF16 has not been established. Larger Anima variants are unverified.

## Prepare the environment

Use a dedicated Python 3.12 environment, CUDA 13.0 toolkit with nvcc, GCC
with OpenMP, Git and sufficient RAM and writable /dev/shm for the host
optimizer. Keep the whole dual_gpu directory together. Run from the repo root.

```bash
cd dual_gpu
python bootstrap.py
python -m pip install torch==2.14.0 torchvision --index-url https://download.pytorch.org/whl/cu130
(cd .runtime/stock && python -m pip install -r requirements.txt)
python -c 'import torch,triton; assert torch.__version__.split("+")[0]=="2.14.0" and torch.version.cuda=="13.0" and triton.__version__=="3.8.0"'
python moss_ada/build_kernel.py
python moss_ada/build_kernel.py --ada-1k
python anima_boost/build_kernel.py
python anima_boost/build_kernel.py --stream
```

Bootstrap verifies sd-scripts v0.12.2 and applies separate patches in
`.runtime/moss` and `.runtime/anima`. Use `python bootstrap.py --local /path/to/sd-scripts`
with a Git clone containing that tag. The builders fetch pinned FlashAttention
sources. The launcher sets HF_HUB_OFFLINE=1, so provision tokenizer and config
files in the Hugging Face cache before starting. Use local model files.

## Run a short training job

Replace the paths below. Use a batch-one sd-scripts dataset TOML with absolute
image paths, writable disk caches, fixed captions and no validation split.
Each output directory must be new. DEVICES lists CUDA indices in Ada,Blackwell
order. MOSS RAM_MIB is a per-worker cache budget in multiples of 256 MiB.
The wrapper selects the AVX-512 CPU kernel on hosts with AVX512F and BW.

```bash
DEVICES=0,1 bash run.sh anima /models/anima.safetensors /models/qwen3.safetensors \
  /models/qwen_image_vae.safetensors /data/anima.toml runs/anima-demo 10

DEVICES=0,1 RAM_MIB=32000 bash run.sh moss /models/moss.safetensors /models/qwen35.safetensors \
  /models/flux2-vae.safetensors /data/moss.toml runs/moss-demo 10
```

The final number counts groups. For complete epochs use
`epochs × ceil(images including repeats / group size)`. Each active worker
can submit one update per group. Logs are in `host.log`, `metrics.csv` and
each worker's `train.log` and `fusion.jsonl`. Use the finished adapter in
`ada/weights/`. Optimizer resume is unsupported. See [Anima details](anima_boost/FUSION.md).

```bash
python anima_boost/verify_fusion.py runs/anima-demo adapter
# CPU tests with pytest installed
python -m pytest -q moss_ada
```

## 한국어 요약

Linux에서 Ada와 Blackwell을 한 장씩 사용하는 **LoRA 전용** 실험판입니다.
위 설치 명령을 실행한 뒤 모델, 텍스트 인코더, VAE, 데이터셋 TOML, 새 출력 폴더,
그룹 수 순서로 지정하세요. GPU 순서가 반대라면 `DEVICES=1,0`으로 바꾸세요.
두 GPU가 캐시 생성과 학습을 나눠 맡고 CPU가 기울기를 도착 순서대로 반영합니다.
양자화 손실과 비동기 갱신 시차가 있으며 옵티마이저 이어하기는 지원하지 않습니다.
마지막 숫자는 그룹 수입니다. 전체 학습은 에포크당 이미지 수를 그룹 크기로 나눠
올림한 뒤 에포크 수를 곱하세요. 최종 LoRA는 출력 폴더의 `ada/weights/`에 있습니다.
