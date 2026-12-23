# MOSS-Image Base 전체 파인튜닝

[학습 방식 선택](../README.md) · [50스텝 비교](../benchmarks/ft50/README.md) · [FP32 마스터 모듈](master_stream/README.md)

DiT 전체를 BF16으로 학습하고 FP32 마스터 가중치와 Adafactor 통계를 유지합니다. 결과물은 단독으로 로드할 수 있는 DiT입니다. 생성할 때는 텍스트 인코더와 VAE를 별도로 연결하세요.

| 항목 | 검증 범위 |
|---|---|
| 실행 | Linux x86-64, Python 3.12, PyTorch 2.14.0+cu130, Triton 3.8.0 |
| GPU | RTX 5060 Ti 16GB 한 장, PyTorch 할당 상한 13,312 MiB |
| 학습 | BF16 DiT, 기본 배치 1, 누적 1, PyTorch Adafactor, 결정론 활성화 |
| 입력 | 이미지마다 캡션 1개, 드롭아웃 0, 고정 VAE·텍스트 캐시 |
| 저장 | 매 에포크 모델 약 9.47 GiB, 선택적 재개 상태 약 18.94 GiB 추가 |

## Blackwell 전체 파인튜닝 실험 옵션

GUI의 **Full DiT**에서 두 옵션을 독립적으로 선택할 수 있습니다. 기본값은 둘 다 꺼짐입니다. CLI에서는 기존 전체 학습 명령에 아래 옵션을 추가합니다.

| 옵션 | 동작 |
|---|---|
| `--mxfp8-dense` | SM120 손실 가속. Q, K, V, O, FFN Up/Gate와 Down의 순전파, 재계산, 입력 기울기와 가중치 기울기를 MXFP8로 계산합니다. |
| `--compress-inputs` | 블록 입력 BF16 비트를 무손실 압축합니다. 예외가 많거나 정렬 조건을 만족하지 않으면 원본을 유지합니다. `--offload-inputs`와 병용할 수 있습니다. |

`--boost`와 함께 사용할 수 있습니다. PyTorch에 `torch.nn.functional.scaled_mm`이 필요합니다. 각 행렬곱에서 현재 가중치와 입력을 해당 축을 따라 32개씩 패킹합니다. 가중치 기울기는 배치와 토큰을 합친 축을 128의 배수로 0 패딩합니다. 가중치 업데이트 후 이전 패킹 결과를 재사용하지 않습니다. 마스터와 Adafactor 경로는 그대로 유지합니다.

Q·K·V는 동일한 입력 텐서와 버전일 때 한 번 패킹한 값을 공유합니다. 42블록의 순전파와 재계산에서 `steps.jsonl`의 `mx_shared`가 168이면 입력 패킹을 168회 생략한 것입니다. 역전파는 출력 기울기를 한 번 읽고 두 축의 스케일을 각각 계산합니다.

Dense 실행 중에는 결정론적 알고리즘을 유지하면서 PyTorch의 미초기화 메모리 자동 채우기를 끕니다. 패킹 커널이 패딩과 스케일을 모두 기록합니다. 이 설정은 프로세스 전체에 적용되며 학습 종료 및 예외 발생 시 이전 값으로 복원합니다.

MXFP8은 기본 BF16과 학습 결과가 달라집니다. 장기 수렴과 품질은 미검증입니다. 수치 이상이 감지되면 해당 실행은 중단되며 마지막으로 저장된 정상 에포크에서만 재개하세요. 재개 시 옵션을 동일하게 유지하세요.

### Dense 최적화 비교

RTX 5060 Ti 16GB, 832×1216, 배치 1, 시드 42에서 블록 입력 압축을 켠 채 [6스텝씩 두 차례](dense-6.csv) 실행했습니다. 두 번째는 순서를 뒤집었습니다. 각 실행의 첫 스텝을 제외했습니다.

| Dense 구성 | 1차 | 2차 | 평균 |
|---|---:|---:|---:|
| 변경 전 (beforeShare6, refReverse6) | 5.584초 | 5.543초 | 5.563초 |
| QKV 공유, 양방향 패킹, 임시 버퍼 초기화 생략 (nofill6, optReverse6) | 5.390초 | 5.382초 | 5.386초 |

네 실행에서 스텝별 Loss와 최종 BF16 모델 및 마스터·옵티마이저 상태 해시가 일치했습니다. CSV의 해시는 각 실행 마지막 행에 있습니다.

단일 SM120 GPU를 선택한 뒤 저장소 루트에서 검증할 수 있습니다.

```bash
python finetune/check_dense_mx.py
python finetune/check_resume.py --mxfp8-dense
```

## 1. 설치와 입력 준비

이 문서의 Bash 명령은 **저장소 루트**에서 실행합니다. [공통 설치](../docs/guide.md#프로젝트-루트에서-설치)에서 가상환경, `bootstrap.py`, PyTorch, Triton, sd-scripts 의존성 설치까지 진행하세요. 기존 루트 설치를 그대로 쓸 수 있습니다. 전체 파인튜닝에는 LoRA 전용 `build_kernel.py`와 `rs_moss.preflight`가 필요 없습니다.

```bash
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTORCH_ALLOC_CONF=expandable_segments:True
```

[데이터 설정 예시](../examples/dataset.toml)의 `image_dir`에 쓰기 가능한 이미지·캡션 폴더를 지정하세요. 파일 이름은 예를 들어 `a.png`, `a.txt`입니다. [모델 준비](https://github.com/kohya-ss/sd-scripts/blob/v0.12.2/docs/moss_image_train_network.md) 후 아래 경로를 실제 파일에 맞추세요.

이미 호환 캐시가 있다면 다음 명령은 생략합니다. 새 캐시는 sd-scripts의 VAE와 텍스트 인코더 처리 후 DiT 로드 직전에 종료하는 방식으로 만듭니다. 16GB에서는 미리 변환된 ConvRot INT8 텍스트 인코더를 쓸 수 있습니다. BF16 9B 텍스트 인코더는 캐시를 만드는 동안 VRAM이 부족할 수 있습니다. 캐시 생성용 모델과 설정을 바꾼 경우 별도 폴더에서 다시 만드세요.

```bash
python finetune/prepare_cache.py --dataset examples/dataset.toml \
  --vae ./models/flux2-vae.safetensors \
  --text-encoder ./models/qwen3.5_9b_int8_convrot.safetensors \
  --tokenizer ./models/tokenizer
```

토크나이저를 자동으로 내려받으려면 `--tokenizer`를 생략하세요. 학습기는 `--cache` 아래 모든 하위 폴더를 읽습니다. `a_0832x1216_moss.npz`와 `a_moss_te.npz`처럼 같은 폴더에 같은 이름으로 한 쌍씩 두세요. 한 에포크는 캐시 쌍을 한 번씩 순회합니다. TOML의 반복 수나 증강 설정은 학습 루프에 전달되지 않습니다. BBox JSON 학습 효과는 아직 검증하지 않았습니다.

## 2. 동일 입력으로 먼저 확인

다음 두 배열은 이후 명령에도 사용합니다. `--cache`에는 학습할 쌍만 들어 있는 폴더를 지정하세요. 모든 실행은 새 출력 경로가 필요합니다.

```bash
inputs=(
  --dit ./models/moss_image_base_bf16.safetensors
  --vae ./models/flux2-vae.safetensors
  --cache ./data --limit-mib 13312 --lr 1e-4 --seed 42
)
fast=(--boost --master-route auto --overlap --depth 4 --fused --parallel --pipeline)

# 최소 두 쌍 필요. 감사 모드는 로그와 해시만 남깁니다.
python finetune/train.py "${inputs[@]}" --deferred --master-route raw \
  --output runs/ft-check-control --audit-only --steps 2
python finetune/train.py "${inputs[@]}" "${fast[@]}" \
  --output runs/ft-check-fast --audit-only --steps 2
python finetune/compare.py runs/ft-check-control runs/ft-check-fast
```

비교기는 설정, 샘플 순서, 해상도, 스텝별 손실값, 최종 BF16 모델과 FP32 마스터·옵티마이저 해시를 대조합니다. 같은 모델과 캐시 파일을 유지하세요. 모델은 경로와 수정 시각, 캐시는 상대 경로·크기·수정 시각으로 확인합니다. 불일치하면 학습에 적용하기 전에 원인을 확인하세요.

### 같은 해상도끼리 묶어서 처리하기

`--batch-size`가 2 이상이면 실제 잠재값의 높이와 너비가 같은 이미지끼리 묶습니다. 각 이미지의 캡션과 위치 정보, 노이즈, 시점은 독립적으로 처리합니다. 마지막에 남는 이미지는 작은 배치로 처리합니다. 한 번의 갱신에 배치 전체의 평균 손실을 사용하므로 배치 크기에 따라 학습 결과가 달라집니다.

아래 예시는 각 해상도에 8장씩 총 24장이 있는 캐시를 사용합니다. 먼저 위의 `inputs` 배열을 설정하세요. 결과 해시만 남기는 명령입니다.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True,pinned_max_round_threshold_mb:32
common=(--boost --overlap --parallel --fused --pipeline --bucket-by-resolution --audit-only)
multi=(--offload-inputs --split-attention)
python finetune/train.py "${inputs[@]}" "${common[@]}" --master-route split \
  --batch-size 1 --depth 4 --steps 24 --output runs/b1
for route in split raw; do
  python finetune/train.py "${inputs[@]}" "${common[@]}" "${multi[@]}" --master-route "$route" \
    --batch-size 2 --depth 4 --steps 12 --output "runs/b2-$route"
  python finetune/train.py "${inputs[@]}" "${common[@]}" "${multi[@]}" --master-route "$route" \
    --batch-size 4 --depth 1 --split-checkpoints --steps 6 --output "runs/b4-$route"
done
python finetune/compare.py runs/b2-raw runs/b2-split
python finetune/compare.py runs/b4-raw runs/b4-split
```

| 설정 | 효과 |
|---|---|
| `--bucket-by-resolution` | 배치 1도 같은 순서로 처리합니다. 같은 시드와 에포크에서 배치 크기를 바꿔도 이미지 순서를 유지합니다. |
| `--split-attention` | 캡션 길이가 달라도 각 이미지의 유효한 토큰만 어텐션에 넣고 큰 행렬곱은 묶습니다. |
| `--offload-inputs` | 역전파에 필요한 블록 입력을 호스트 고정 RAM에 보관합니다. |
| `--split-checkpoints` | 어텐션과 FFN을 따로 재계산해 역전파 피크를 낮춥니다. 보관할 입력은 블록당 두 개로 늘어납니다. |

배치 2와 4는 RTX 5060 Ti에서 단기 해시 비교용으로 검증했습니다. 저장하려면 `--audit-only`와 `--steps`를 빼고 아래의 학습 옵션을 사용하세요. 재개할 때는 배치와 분할 설정을 유지하세요. 4장 묶음은 1K급에서도 블록 입력에만 고정 RAM 약 8 GiB가 추가로 필요하고, 저장·재개에는 더 많은 RAM이 필요합니다.

## 3. 학습과 재개

```bash
python finetune/train.py "${inputs[@]}" "${fast[@]}" \
  --epochs 1 --save-state --output runs/ft-01

# 선택 사항. 같은 원본 DiT, 캐시, 학습 설정으로 총 2에포크까지 이어갑니다.
python finetune/train.py "${inputs[@]}" "${fast[@]}" \
  --epochs 2 --save-state --output runs/ft-02 \
  --resume runs/ft-01/moss-e001.state.safetensors
```

| 출력 | 용도 |
|---|---|
| `moss-e001.safetensors` | QKV를 결합한 원본 형식의 생성용 BF16 DiT |
| `moss-e001.state.safetensors` | `--save-state`로 저장하는 FP32 마스터, 옵티마이저 통계, CUDA 난수 상태 |
| `steps.jsonl` | 선택한 경로, 입력 순서, 손실값, 시간, 최대 할당량과 저장 확인 |

저장한 텐서를 다시 읽어 바이트 단위로 확인합니다. 재개는 에포크 경계에서만 지원합니다. 전체 모델은 저장과 재로딩까지, 연속 학습과 재개 결과 비교는 축소 모델에서 확인했습니다. 로그와 재개 파일에는 로컬 경로가 들어갑니다. 공개할 때는 생성용 파일만 선별하세요.

## 4. 메모리와 연산 설정

| 옵션 | 역할 |
|---|---|
| `--deferred --master-route raw` | RS 초기판 대조군. 모든 기울기를 CPU에 모은 뒤 갱신 |
| `--boost` | 장치 사전 검사 후 SiTU·RoPE 커널 적용 |
| `--master-route auto` | 모델 로드 후 한 번만 GPU 상주, 무압축 전송, 무손실 분할 전송 중 선택 |
| `--overlap --depth 4` | 고정 RAM을 사용해 직전 갱신 순서 기준으로 다음 가중치를 미리 전송 |
| `--fused --parallel --pipeline` | 별도 CUDA 스트림으로 역전파와 행렬 갱신을 겹치고 복원·갱신·저장을 융합 |

자동 선택은 FP32 마스터와 예비 공간이 GPU에 들어가면 `resident`를 택합니다. 두 전송 방식이 모두 가능하면 시험 전송 중앙값이 무압축보다 5% 넘게 짧을 때 `split`을 선택하고, 그 외에는 `raw`를 사용합니다. 결과는 로그 첫 줄의 `routing.mode`에 남습니다.

- `--master-reserve-mib` 기본값은 3,072, `--host-reserve-mib`는 4,096입니다. 자동 선택 시 저장·기울기 공간을 추가로 추산합니다. 수동 모드는 저장 실행에 가용 RAM 42,000 MiB 이상을 요구합니다. 전송을 겹치면 분할 경로에서 약 10 GiB가 고정 RAM으로 사용됩니다.
- 입력 길이, 다른 프로세스, 컨테이너 메모리 상한에 따라 OOM이 날 수 있습니다. 일부 파라미터가 이미 갱신된 상태에서 실패하면 마지막 정상 저장본으로 재시작하세요.
- `--lr`은 Adafactor 상대 스텝의 상한입니다. 전역 기울기 클리핑, 기울기 누적, 다중 GPU, 양자화 DiT는 지원하지 않습니다.

## 검증 명령

```bash
python finetune/check_routing.py
python finetune/check_batching.py
python finetune/check_common.py --sd-scripts .runtime/accelerated
# 선택 사항. 다음 명령은 실제 GPU를 사용합니다.
python finetune/check_routing.py --cuda
python finetune/check_resume.py
```
