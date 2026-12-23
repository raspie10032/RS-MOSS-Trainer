# MOSS Base LoRA · Blackwell 손실 가속

기본 Blackwell Boost는 그대로 사용할 수 있습니다. 이 옵션은 동결 가중치와 입력, 역전파 기울기 일부를 MXFP8로 양자화합니다. BF16과 다른 LoRA가 만들어지며 생성 품질과 장기 수렴은 검증하지 않았습니다.

## 실행

1. 이 기능이 들어간 소스에서 [GUI 환경](../../docs/desktop.md)과 [Blackwell 빌드](BLACKWELL.md#실행)를 준비합니다. Linux, Python 3.12, PyTorch 2.14.0+cu130, Triton 3.8.0, CUDA Toolkit 13에서 시험했습니다. GB206 모듈은 포함되어 있습니다.
2. 저장소 루트에서 `python gui.py`를 실행하고 **LoRA · Blackwell 손실 가속 (MXFP8)** 을 선택합니다. 모델과 이미지·캡션 폴더, 출력 폴더를 지정합니다. 비교를 시작하기 좋은 값은 해상도 1024, Rank 32, Alpha 16입니다.
3. 일반 Blackwell Boost로 돌아가려면 프로필을 바꿉니다. 각 실험은 같은 초기 조건과 새 출력 경로를 쓰세요.

CLI에서는 [데이터셋과 모델 경로](RUN.md)를 설정하고 이 디렉터리에서 실행합니다. 아래 예시는 GPU 0과 `$MOSS_RUNS/custom.toml`을 사용합니다.

```bash
export MOSS_RUNS="$PWD/runs/blackwell" MOSS_LIMIT=13600
MOSS_STATS=1 bash run.sh 0 custom boost 18 pack_test --blackwell --gb206 linear8-pack --rank 32 --alpha 16 --epochs 1
```

- `--gb206` 생략 시 기본 Blackwell Boost입니다. `exact`는 FFN 출력 바이트 대조 실험입니다. `linear8`은 양방향 손실 가속, `linear8-cal`은 채널별 보정 추가, `linear8-pack`은 패킹 융합과 16 MiB 전송 단위까지 적용합니다.
- 저장 학습 시 출력 폴더의 `stream.jsonl`에서 `gb206.products`를 확인하세요. 완전한 스텝은 504회입니다. `native_situ`가 참이면 일반 SiTU 미분 후 별도로 패킹하므로 앞단 융합은 294회에서 252회로 줄어듭니다.
- SM 12.0 한 장, 배치 1, 18블록 스왑, 분할 역전파가 필요합니다. 전체 DiT는 [전용 옵션](../../finetune/README.md)을 사용합니다. 실측 GPU는 RTX 5060 Ti 16GB입니다. 다른 SM 12.0 카드의 속도와 호환성은 미확인입니다.
- Rank 32 고정이나 특정 이미지 해상도 목록은 없습니다. 32의 배수가 아닌 랭크는 임시 버퍼를 위해 활성값 예산에서 1 GiB를 덜 씁니다. 가용 RAM 28,000 MiB 시작 검사 외에도 가중치 준비 시 가용 RAM 24 GiB가 필요합니다. 중간값이 메모리에 들어가지 않으면 이 모드는 중단됩니다. 이때 해상도를 낮추거나 재계산을 지원하는 기본 Boost를 사용하세요.

## Dense 실험 모드

GUI에서 **LoRA · Blackwell 손실 가속 (MXFP8 Dense 실험)** 을 선택하거나 다음 명령을 사용합니다.

```bash
MOSS_STATS=1 bash run.sh 0 custom boost 18 dense_test --blackwell --gb206 linear8-dense --rank 32 --alpha 16 --epochs 1
```

Pack의 활성값 캐시와 동적 스케일을 유지하면서 FFN Up/Gate 42회도 PyTorch `scaled_mm`으로 계산합니다. 채널 보정 전에 BF16으로 반올림하므로 Pack과 결과가 달라질 수 있습니다. `stream.jsonl`에서 스텝별로 `gb206.products=504`, `gb206.dense_up=42`를 확인하세요.

통합 학습기에서 RTX 5060 Ti, Rank 32, 시드 42로 각 16스텝을 실행했습니다. 첫 스텝을 제외한 [15개 구간](report/blackwell/dense-16.csv)의 평균은 Exact 3.741초, Pack 3.184초, Dense 3.105초였습니다. Pack 대비 스텝 시간은 2.49% 줄었지만 로딩과 저장을 포함한 전체 실행은 112.0초에서 114.1초로 늘었습니다. 기존 Exact와 Pack의 200스텝 비교는 별도 실험입니다.

### Dense 활성값 무손실 압축

Dense에서 CPU로 보내는 연속 BF16 FFN Up/Gate 활성값은 기본적으로 부호·가수와 지수 하위 비트를 12비트로 묶고 예외 위치와 나머지 지수 비트를 따로 저장합니다. 예외가 너무 많거나 크기 조건을 벗어나면 원본을 전송합니다. MXFP8 양자화 손실은 그대로 남습니다.

- `stream.jsonl`에서 `activation_format=bf16-lossless12`와 전송량 `a_raw`, `a_sent`, `returned`를 확인하세요. `a_fallback`은 압축 공간이 부족해 원본으로 보낸 횟수입니다.
- 압축을 끄려면 실행 전에 `export RS_DENSE_SPILL12=0`을 설정합니다. 기본 동작으로 돌아가려면 `unset RS_DENSE_SPILL12`을 실행하세요.

RTX 5060 Ti, Rank 32 통합 학습기에서 이식 전 [200스텝](report/blackwell/dense-spill-200.csv)을 비교했습니다. 스텝 로그 사이 199개 구간의 평균과 200개 스텝의 평균 활성값 왕복 전송량입니다.

| Dense | 평균 시간 | 왕복 전송량 |
|---|---:|---:|
| 압축 끔 | 2.717초 | 13.66 GB |
| 압축 켬 | 2.462초 | 10.89 GB |

이 실험에서 스텝별 Loss, 모델 756개, 옵티마이저 1,512개, 내보낸 LoRA 756개 텐서가 일치했습니다.

## 원리와 비교

42개 블록의 Q·K·V·O와 FFN Up/Gate·Down에 대해 순전파와 입력 기울기용 가중치를 각각 한 번 준비합니다. 32개 값이 공유하는 지수 스케일과 E4M3 값으로 행렬곱을 수행하고 FP32로 누산합니다. 순전파 가중치는 출력 채널마다 16개 배율 중 제곱오차가 작은 것을 고릅니다. SiTU와 기울기 처리 과정에서 다음 행렬곱 입력도 패킹해 BF16 재읽기를 줄입니다. LoRA 저랭크 연산과 어텐션 내부 연산은 기존 경로를 사용합니다.

[스텝별 원자료](report/blackwell/mxfp8-200.csv)는 공개판 이식 전 통합 학습기에서 각각 200스텝 측정했습니다. 같은 이미지 4장과 캐시를 50회 반복했습니다. 1K 버킷, 배치 1, Rank 32, Alpha 16, AdamW, 학습률 0.0001, 시드 42입니다. 시간은 5~200스텝, Loss는 전체 평균입니다.

| 모드 | 초/스텝 | 평균 Loss | PyTorch 피크 MiB |
|---|---:|---:|---:|
| Blackwell Exact | 3.582 | 0.513715 | 13,070 |
| 손실 가속 linear8-pack | 2.719 | 0.518629 | 13,087 |

설정 전체를 바꿨을 때 스텝 시간은 24.11% 감소하고 평균 Loss는 약 0.96% 증가했습니다. 패킹 단독 효과는 분리하지 않았습니다. 모델 로딩과 저장을 포함한 실행 시간은 760.9초에서 584.1초로 줄었습니다.
