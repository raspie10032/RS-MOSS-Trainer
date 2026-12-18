# MOSS 4K 실험판 실행 안내

[Blackwell SM 12.0](BLACKWELL.md) · [Ada SM 8.9](ADA.md) — 가변 길이 및 랭크·알파 옵션은 각 프로필의 추가 빌드와 실행 예시를 확인하세요.

[측정 결과](README.md) · [저메모리 대조 실험](LOW_MEMORY.md) · [원본 sd-scripts 모델 안내](https://github.com/kohya-ss/sd-scripts/blob/v0.12.2/docs/moss_image_train_network.md)

이 디렉터리는 고해상도 경로를 재현하기 위한 별도 실험판입니다. 저장소 루트의 기본 학습기와 같은 모듈 이름을 쓰므로 **아래 명령은 모두 `experiments/uhd`에서** 실행하세요. 다른 학습기의 경로를 PYTHONPATH에 넣지 마세요.

## 모델 없이 결과 확인

```bash
cd experiments/uhd
python3.12 report/check.py
```

CSV와 실행별 JSON에서 스텝 시간, 할당 피크, 저장 실험, 최종 가중치 해시를 대조합니다. 원본 텐서, 학습 데이터, 캐시, 전체 로그, 바이너리는 배포하지 않습니다. 순정 OOM은 CSV에 기록한 관찰입니다. `report/audit.py`와 실행 이름을 고정한 검증기는 실험 당시의 원본 파일이 추가로 필요합니다. 보고서 수치는 각 단계의 기록이며 최종 코드에서 모든 과거 경로를 다시 측정한 값은 아닙니다.

## 검증 환경과 설치

| 항목 | 조건 |
|---|---|
| 시스템 | Linux x86-64, Python 3.12, Git, Bash, coreutils, util-linux, nvidia-smi |
| 가속 경로 | 단일 NVIDIA BF16 GPU, PyTorch 2.14.0 CUDA 13.0 또는 13.1, Triton 3.8.0 |
| 전용 역전파 | CUDA Toolkit과 호환 C++ 컴파일러, CC 8.0 이상, 블록당 공유 메모리 80 KiB 이상 144 KiB 미만, SM 최대 192개, 실행 전 검사 통과 |
| 가용 메모리 | 실행기 시작 시 시스템 RAM 28,000 MiB 이상 검사. 모델 로딩과 캐시 생성에는 더 필요할 수 있음 |
| 4K 비교 | 16GB 카드 1장, 배치 1, rank/alpha 32/32, AdamW, 40개 블록 교체, 타일 1,280 px, 겹침 192 px |

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
python bootstrap.py
python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install triton==3.8.0
(cd .runtime/stock && python -m pip install -r requirements.txt)
python -m unittest discover -s . -p 'test_*.py'
python build_kernel.py
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m rs_moss.preflight
```

`bootstrap.py`는 sd-scripts v0.12.2 커밋을 검사하고 복사본에 패치를 적용합니다. `build_kernel.py`는 FlashAttention 2.8.3.post2 소스의 SHA-256을 검사한 후 임시 헤더와 이 실험판 전용 `rs_moss/build/kv.so`를 만듭니다. 오프라인에서는 각각 `--local /path/to/sd-scripts`, `--archive /path/to/flash_attn-2.8.3.post2.tar.gz`를 사용합니다. 기본 학습기에서 빌드한 파일은 입력 길이 조건이 다릅니다. 전용 커널이 거부되면 기본 역전파를 사용할 수 있어 시간과 메모리 요구량이 달라집니다. 사전 검사와 실제 실행의 JSON에서 선택된 경로를 확인하세요.

## 입력 준비

`run.sh`는 네트워크를 쓰지 않도록 설정하고 아래 파일을 사용합니다. 모델 폴더와 토크나이저는 직접 준비합니다.

```text
models/
  diffusion_models/moss_image_base_bf16.safetensors
  text_encoders/qwen3.5_9b_int8_convrot.safetensors
  vae/flux2-vae.safetensors
  tokenizer/
```

- 기본 경로를 바꾸려면 `MOSS_MODELS`, `MOSS_TOKENIZER`, `MOSS_RUNS`, `MOSS_WALLPAPERS`에 절대 경로를 지정하세요. 기본 출력은 이 폴더의 `runs/`입니다.
- 원 실험은 KDE의 Altai와 Coast 배경화면을 사용했습니다. `/usr/share/wallpapers/{Altai,Coast}/contents/images/5120x2880.png` 아래 두 파일을 확인하세요. 다른 입력을 쓰면 해시와 성능이 달라질 수 있습니다.
- 아래 준비 명령은 **비어 있는 새 경로**에서 한 번만 실행합니다. 캡션은 이미지별 고정 문구입니다. 두 장을 각 3회 반복해 6스텝입니다. 직접 준비한 데이터는 별도 TOML로 `python train.py --help`를 참고하세요.

```bash
python prepare.py
python tiled_dataset.py
MOSS_LIMIT=13600 MOSS_BWD=auto MOSS_ROUTE=auto bash run.sh 0 uhd_tiled boost 40 first4k --audit 3
```

첫 실행은 텍스트와 타일 VAE 캐시도 생성합니다. 캐시 생성부터 낮은 상한을 걸면 학습 전에 메모리가 부족할 수 있습니다. 같은 모델과 캡션, 타일 캐시를 사용해 아래 경로를 비교합니다. 전체 프레임 VAE와 타일 VAE의 결과는 달라집니다.

## 저메모리 실험

GPU 번호 0은 예시입니다. 실행 이름은 매번 다르게 지정하세요. 아래 설정은 RTX 4070 Ti SUPER에서 사용한 조건입니다. `MOSS_LIMIT`는 PyTorch 할당 상한, `MOSS_RAM`은 활성값 보관용 RAM 상한이며 단위는 MiB입니다. CUDA 드라이버 등은 별도로 메모리를 사용합니다.

```bash
(
  set -e
  export MOSS_RAM=13312 MOSS_KEEP=0 MOSS_ROUTE=a MOSS_CODEC=tile128
  export MOSS_SPLIT_REPLAY=1 MOSS_DEVICE_STATS=1 MOSS_BWD=wide
  export MOSS_LIMIT=6144 MOSS_DQ_HEADS=4
  MOSS_SITU=reuse bash run.sh 0 uhd_tiled boost 40 check_reuse --audit 3
  MOSS_SITU=packet bash run.sh 0 uhd_tiled boost 40 check_packet --audit 3
  MOSS_SITU=packet MOSS_STATS=1 bash run.sh 0 uhd_tiled boost 40 save_packet --epochs 1
)
```

`--audit 3`은 예열 1회 후 2회 동안의 경과 시간을 재고 종료합니다. 검증용 텐서와 로그를 생성하며 배포용 LoRA는 마지막 저장 명령에서 생성합니다. 출력은 `runs/<이름>/`, 로그는 `logs/`, 감사 결과는 `results/<이름>.json`에 기록됩니다. 짧은 측정용 실행기에는 1,700초 제한이 있습니다. 이 설정은 실제 6GB 카드의 실행을 보장하지 않습니다.

7,168 MiB 대조군과 추가 실행은 [세부 옵션](LOW_MEMORY.md)을 참고하세요. 원 실험의 GPU 번호는 4070 Ti SUPER가 0, 5060 Ti가 1이었습니다. 일부 진단 스크립트는 두 GPU와 원 실험 로그를 전제로 하므로 결과 확인에는 `report/check.py`를 사용하세요.

## 출처

저장소의 [Apache-2.0 라이선스](../../LICENSE)와 [NOTICE](../../NOTICE)는 같은 이름의 실험판 패치와 커널에도 적용됩니다. [sd-scripts](../../licenses/sd-scripts.md), [FlashAttention](../../licenses/FlashAttention.txt), [CUTLASS](../../licenses/CUTLASS.txt)의 고지를 함께 확인하세요.
