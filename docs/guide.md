# 기본 LoRA 설치와 실행

[학습 방식 선택](../README.md) · [전체 파인튜닝](../finetune/README.md) · [Ada·Blackwell·UHD LoRA](../experiments/uhd/README.md)

| 항목 | 검증 환경 및 지원 범위 |
|---|---|
| 환경 | Linux x86-64, Python 3.12, NVIDIA CUDA 단일 GPU |
| 가속 버전 | PyTorch 2.14.0+cu130, torchvision 0.29.0+cu130, Triton 3.8.0 |
| 선택 빌드 | CUDA Toolkit 13.0, nvcc, 호환 C++ 컴파일러, Git |
| 모델 | MOSS-Image Base BF16, Qwen3.5-9B 텍스트 인코더, FLUX.2 VAE |
| LoRA | DiT만 학습, rank/alpha 32/32, 배치 1, AdamW, 블록 교체 16/42 |
| 입력 | 1024 기준 버킷, 이미지와 텍스트 합계 최대 4,352토큰 |
| 메모리 | 가속 시작 시 가용 RAM 28,000 MiB 이상 검사. 중간값용 고정 RAM 8,712 MiB 외에 모델·전송 버퍼 필요 |
| 전용 어텐션 역전파 | 3,900~4,352토큰, 24헤드 × 128, 공유 메모리 80 KiB 이상 144 KiB 미만, CC 8.0 이상 |

다른 GPU 작업을 비우고 시작하세요. 가용 RAM 검사만으로 메모리 부족을 모두 막을 수는 없습니다. 긴 캡션은 토큰 한도에 걸릴 수 있습니다. 가속 모드는 다중 GPU, 검증 분할, 샘플 생성, 양자화 DiT를 지원하지 않습니다.

## 프로젝트 루트에서 설치

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
python bootstrap.py
python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install triton==3.8.0
(cd .runtime/stock && python -m pip install -r requirements.txt)
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=42
python build_kernel.py
python -m rs_moss.preflight
```

`bootstrap.py`는 Git 태그의 커밋을 확인하고 복사본에만 패치를 적용합니다. 오프라인에서는 `--local /path/to/sd-scripts`로 해당 태그가 있는 저장소를 지정하세요. 새 환경에서 의존성 전체 재설치는 미검증입니다.

`build_kernel.py`는 FlashAttention 소스의 SHA-256을 확인한 뒤 로컬 빌드합니다. `--archive /path/to/flash_attn-2.8.3.post2.tar.gz`도 지원합니다. 전용 커널 없이 쓸 때는 빌드를 생략하고 `--native-backward`를 추가하세요. 사전 검사에서 호환성·정확도·속도 조건을 통과하지 못하면 어텐션 역전파에 PyTorch를 사용합니다. 그 외 메모리·형상·전송 오류는 학습을 중단합니다.

## 학습

[모델 준비 안내](https://github.com/kohya-ss/sd-scripts/blob/v0.12.2/docs/moss_image_train_network.md)에 따라 모델을 준비하세요. [데이터 설정](../examples/dataset.toml)의 `image_dir`에 쓰기 가능한 이미지·캡션 폴더를 지정하세요. 캐시는 해당 폴더에 기록합니다. 토크나이저는 로컬 폴더를 지정하거나 `--tokenizer`를 생략해 자동 다운로드합니다.

```bash
inputs=(
  --dit ./models/moss_image_base_bf16.safetensors
  --text-encoder ./models/qwen3.5_9b_int8_convrot.safetensors
  --vae ./models/flux2-vae.safetensors
  --tokenizer ./models/tokenizer
  --dataset examples/dataset.toml
)
python train.py "${inputs[@]}" --mode boost --output runs/first --epochs 2 --save-state
```

| 모드 | 동작 |
|---|---|
| `stock` | 순정 소스에서 결정론적 학습 |
| `boost` | 중간값 재사용, 연산 융합, 선택적 전용 역전파 |

중간 에포크는 번호가 붙은 파일로, 마지막 에포크는 `moss_lora.safetensors`로 저장합니다. 출력 폴더는 매번 비어 있어야 합니다. `--save-state`로 저장한 신뢰할 수 있는 에포크 종료 상태만 재개하세요. 데이터·모델·설정은 그대로 두고 `--epochs`에 목표 총 에포크를 적습니다.

```bash
python train.py "${inputs[@]}" --mode boost --output runs/next \
  --epochs 3 --save-state --resume runs/first/moss_lora-state
```

## 내 데이터에서 비교

동일한 캐시와 설정으로 순차 실행합니다. 학습 스텝이 충분하도록 에포크를 지정하세요. 감사 모드는 보고서를 쓰고 종료하며 LoRA를 저장하지 않습니다.

```bash
for mode in stock boost
do
  python train.py "${inputs[@]}" --mode "$mode" --output "runs/check-$mode" --epochs 30 --audit 24 || break
done
python compare.py runs/check-stock/audit.json runs/check-boost/audit.json
python -m unittest discover -s tests
```

비교기는 기록한 해시와 일부 실행 조건을 검사합니다. 모델 파일이나 데이터가 같은지 직접 확인하세요. 기존 보고서와 새 실행은 서로 다른 입력이므로 한 쌍으로 비교할 수 없습니다.
