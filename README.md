# RS MOSS Trainer

MOSS-Image Base용 LoRA 학습기입니다. [sd-scripts 순정](https://github.com/kohya-ss/sd-scripts/tree/11d8cedd0c67b93a10f8b2d75f43554f6f12c794)과 RS 가속본을 별도 폴더에 설치해 같은 설정으로 비교할 수 있습니다.

[설치와 실행](docs/guide.md) · [실측 조건과 검증 기록](benchmarks/README.md) · [라이선스](LICENSE) · [출처](NOTICE)

![순전파 중간값을 보관해 역전파에서 재사용하는 과정](docs/replay.png)

## Blackwell · Ada 가변 길이 LoRA 실험판

[Blackwell 실행 및 검증](experiments/uhd/BLACKWELL.md) · [Ada 실행 및 검증](experiments/uhd/ADA.md) · [공통 코드](experiments/uhd/rs_moss/ada)

`experiments/uhd`에서 프로필을 선택하세요. 두 옵션 모두 가변 입력 길이와 `--rank`, `--alpha`를 지원합니다. 각 길이에서 전용 연산을 검사하고 현재 메모리에 맞춰 중간값을 보관하거나 재계산합니다.

| GPU / 옵션 | 혼합 1K 순정 → 부스트 (초/스텝) | 처리량 | 스왑 블록 | 측정 버전 |
|---|---:|---:|---:|---|
| RTX 5060 Ti 16GB · `--blackwell` | 7.199 → 3.569 | **2.02배** | 18 → 18 | 공개용 코드 |
| RTX 4070 Ti SUPER · `--ada-1k` | 3.141 → 0.951 | **3.30배** | 32 → 18 | 앞서 측정한 Ada 1K 실험판 |

각 행은 같은 GPU에서 BF16, 배치 1, 랭크/알파 32/32로 예열 6스텝 후 12스텝을 비교한 결과입니다. 두 카드의 스왑 조건과 측정 시점이 다릅니다. 다른 랭크와 입력에서의 시간은 각 가이드를 확인하세요.

## 4K LoRA 실험판

[코드와 성능표](experiments/uhd) · [실행 방법](experiments/uhd/RUN.md) · [보고서 PDF](experiments/uhd/report/MOSS-4K-LoRA.pdf) · [알고리즘](experiments/uhd/report/MOSS-4K-algorithm.png) · [실측 CSV](experiments/uhd/report/measurements.csv)

RTX 4070 Ti SUPER 16GB에서 3840×2160 LoRA를 시험했습니다. 순정은 PyTorch 할당 상한 13,600 MiB에서 첫 스텝 중 메모리가 부족했습니다. 실험판은 상한 6,144 MiB에서도 6스텝을 마치고 저장했습니다. 이때 카드 전체 사용량의 관측 피크는 6,566 MiB였습니다.

실험판은 별도 디렉터리 안에서 빌드하고 실행합니다. 아래 기본 학습기의 설치와 동작은 그대로입니다.

## 기본 학습기 · MOSS LoRA 학습 실측

| GPU | 순정 sd-scripts v0.12.2 → RS 실험판 (초/스텝) | 시간 단축 | 처리량 | 최대 할당 VRAM (MiB) |
|---|---:|---:|---:|---:|
| RTX 4070 Ti SUPER | 3.2324 → 1.3028 | **59.70%** | **2.48배** | 9,825 → 12,418 |
| RTX 5060 Ti | 7.2594 → 3.7973 | **47.69%** | **1.91배** | 9,825 → 12,418 |

두 GPU 모두 같은 체크포인트와 입력 순서로 무압축 전송을 측정했습니다. 중간값 재사용, 연산 융합, 결정론적 어텐션 역전파를 함께 적용했습니다. 모델 로딩과 캐시 생성, 저장 시간은 제외했습니다.

| 검증 범위 | 일치한 결과 |
|---|---:|
| 실험판 손실값·기울기 노름 | GPU별 24/24스텝 |
| 실험판 가중치·기울기·AdamW·난수 상태 | GPU별 5/5시점 |
| 별도 학습기에서 저장한 중간·최종 LoRA (RTX 4070 Ti SUPER) | 각 756/756텐서 |

속도는 실험판에서 측정했습니다. 별도 학습기로 옮긴 뒤에는 소규모 학습의 저장 결과를 확인했습니다. 장기 학습이나 다른 환경에서는 결과가 달라질 수 있습니다.

## 사용 범위

| 항목 | 조건 |
|---|---|
| 환경 | Linux, 단일 NVIDIA GPU, PyTorch 2.14.0+cu130, Triton 3.8.0 |
| 설정 | BF16, 배치 1, rank/alpha 32/32, AdamW |
| 메모리 | 가속 시작 시 가용 RAM 최소 28,000 MiB 확인 |
| 모드 | 순정 `stock` · 가속 `boost` |
