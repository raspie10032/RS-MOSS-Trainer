# RS MOSS Trainer

[English](README.md) · **한국어**

[MOSS · Anima 듀얼 GPU LoRA](dual_gpu/) · Ada와 Blackwell을 함께 쓰는 Linux 실험용 CLI입니다. CPU에서 AdamW를 비동기로 실행합니다. [학습 리포트](dual_gpu/reports/)

MOSS-Image Base의 LoRA와 **전체 DiT 파인튜닝**을 지원합니다. BF16을 지원하는 NVIDIA GPU 한 장을 사용합니다.

**[GUI 다운로드](https://github.com/raspie10032/RS-MOSS-Trainer/releases/latest) · [설치와 사용법](docs/desktop.md)**
**RTX 5060 Ti 16GB · MOSS LoRA · 17,020 steps** — [English training report](benchmarks/moss-17020/README.md) · [한국어 학습 리포트](benchmarks/moss-17020/README.ko.md)


Linux에서 순정 LoRA, Ada Boost, Blackwell Boost, 전체 DiT 캐시 생성과 파인튜닝을 한 창에서 실행합니다. Python 소스 배포판으로, 학습 환경과 모델은 별도로 준비하세요. Windows와 WSL2는 실기 검증 전입니다.

[최신 소스판](https://github.com/raspie10032/RS-MOSS-Trainer/archive/refs/heads/main.zip)은 처음 실행하면 영어로 열립니다. 오른쪽 위 **English** 메뉴에서 **한국어**를 선택하면 즉시 전환되고 다음 실행에도 유지됩니다.

[![RS MOSS Trainer의 학습 설정과 예시 로그](docs/desktop.png)](docs/desktop.md)

## 학습 방식 선택

| 목적 | 시작 위치 | 저장 결과 |
|---|---|---|
| 기본 LoRA · 순정과 가속 비교 | [설치와 실행](docs/guide.md) · [실측](benchmarks/README.md) | LoRA |
| Ada · Blackwell 가변 입력 LoRA | [Ada](experiments/uhd/ADA.md) · [Blackwell](experiments/uhd/BLACKWELL.md) | LoRA |
| Blackwell 손실 가속 · MXFP8 | [소스판 설치와 200스텝 비교](experiments/uhd/MXFP8.md) | LoRA · 양자화로 학습 결과가 달라집니다 |
| 4K · 저메모리 LoRA | [UHD 실행 가이드](experiments/uhd/RUN.md) | LoRA |
| 전체 파인튜닝 · 실험판 | [실행과 재개 · MXFP8 Dense 및 무손실 압축](finetune/README.md) · [50스텝 검증](benchmarks/ft50/README.md) | 독립 BF16 DiT |
| 다른 학습기에 FP32 마스터 전송 적용 | [master_stream API](finetune/master_stream/README.md) | Python 모듈 |

기본 LoRA와 전체 파인튜닝은 루트의 `bootstrap.py`로 설치합니다. [sd-scripts v0.12.2](https://github.com/kohya-ss/sd-scripts/tree/11d8cedd0c67b93a10f8b2d75f43554f6f12c794)와 RS 패치본을 각각 준비합니다. Ada·Blackwell·UHD LoRA는 `experiments/uhd/`에서 별도로 설치합니다.

## 전체 파인튜닝 · RTX 5060 Ti 16GB

MOSS의 42개 블록을 포함해 DiT 파라미터 5,082,308,608개를 갱신했습니다. 텍스트 인코더와 VAE는 동결하고 캐시를 사용합니다.

| 832×1216 · 50스텝 | RS 초기판 | 부스트 |
|---|---:|---:|
| 학습 시간 (초/스텝) | 21.189 | **7.956** |
| FP32 마스터 저장량 (GiB) | 18.93 | **10.06** |
| 처리량 | 1.00배 | **2.66배** |

동일 입력에서 모든 스텝의 손실값과 최종 모델·마스터·옵티마이저·난수 상태가 비트 단위로 일치했습니다. RS 초기판 대비 여러 최적화의 합산 결과입니다. 로딩, 캐시 생성, 저장은 제외했습니다. [측정 조건과 한계](benchmarks/ft50/README.md)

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

![순전파 중간값을 보관해 역전파에서 재사용하는 과정](docs/replay.png)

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

## 기본 LoRA 사용 범위

| 항목 | 조건 |
|---|---|
| 환경 | Linux, 단일 NVIDIA GPU, PyTorch 2.14.0+cu130, Triton 3.8.0 |
| 설정 | BF16, 배치 1, rank/alpha 32/32, AdamW |
| 메모리 | 가속 시작 시 가용 RAM 최소 28,000 MiB 확인 |
| 모드 | 순정 `stock` · 가속 `boost` |

[라이선스](LICENSE) · [출처](NOTICE)
