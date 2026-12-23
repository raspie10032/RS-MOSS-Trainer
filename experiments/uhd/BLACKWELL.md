# RTX 5060 Ti에서 MOSS-Image Base LoRA 학습하기

[Blackwell 손실 가속(MXFP8)](MXFP8.md)은 별도 선택 옵션입니다. 아래는 기본 Blackwell Boost의 설명입니다.

`--blackwell`은 NVIDIA SM 12.0 전용 실험 옵션입니다. RTX 5060 Ti 16GB 한 장에서 확인했습니다. RTX 5090 등 다른 카드의 동작과 성능은 검증하지 않았습니다. [Ada SM 8.9](ADA.md)는 `--ada-1k`를 사용하세요.

## 공개 코드로 비교한 결과

2026-12-18에 같은 GPU에서 각 조건을 한 쌍씩 측정했습니다. 양쪽 모두 sd-scripts v0.12.2 기반, BF16, 배치 1, AdamW, 학습률 0.0001, 시드 42, 스왑 18블록입니다. 같은 잠재값·텍스트 캐시를 사용했습니다.

| 입력 | 랭크 / 알파 | 예열 + 측정 | 순정 초/스텝 | 부스트 초/스텝 | 처리량 | PyTorch 할당 피크 MiB |
|---|---:|---:|---:|---:|---:|---:|
| 혼합 1K | 32 / 32 | 6 + 12 | 7.199 | 3.569 | **2.02배** | 9,312 → 13,123 |
| 해상도·캡션 8종 | 64 / 24.5 | 8 + 8 | 6.396 | 3.662 | **1.75배** | 10,715 → 12,817 |

시간은 예열 후 학습 루프 평균입니다. 모델 로딩, 캐시 준비, 최종 저장 시간은 제외했습니다. 혼합 1K는 1344×768, 768×1344, 1024×1024이며, 8종은 이미지 패치와 캡션을 합친 길이 592, 3155, 4112, 4128, 4159, 4224, 4225, 5153입니다. 서로 다른 입력군의 배율 차이로 랭크의 영향만 분리할 수는 없습니다.

| 순정과 해시가 일치한 항목 | 혼합 1K | 8종 |
|---|---:|---:|
| 손실값·기울기 노름 | 18/18 | 16/16 |
| 가중치·기울기·AdamW·난수 상태 | 7/7 | 9/9 |
| 최종 검증용 가중치 파일 | 일치 | 일치 |
| 전용 어텐션 역전파 사용 횟수 | 756/756 | 672/672 |

상태는 예열 스텝과 마지막 스텝에서 검사했습니다. 준비 단계의 호스트 난수 상태는 달랐지만 첫 배치 시점부터 검사한 값은 일치했습니다. 별도의 저장 학습에서 랭크 37·알파 19.1로 6스텝을 돌려 순정과 LoRA 텐서 756개의 이름·형상·자료형·바이트가 모두 일치했습니다. BF16으로 보존할 수 없는 알파 252개를 양쪽에서 FP32로 저장했습니다. 임의의 장비와 모든 길이에서 일치한다는 보장은 없습니다.

### 이전 실험판과 장기 학습

- [이전 FIFO 실험 보고서](report/blackwell/MOSS-Blackwell-1K.pdf) · [측정표](report/blackwell/measurements.csv) · [별도 교차 실험의 PCIe 기록](report/blackwell/pcie.csv). 초기 FIFO 실험판의 혼합 1K는 2.990초/스텝이었습니다. 그때 순정을 두 번 측정한 6.759초, 7.084초 대비 2.26~2.37배입니다. 같은 시스템의 별도 교차 실험에서 부하 중 PCIe 4.0 ×4를 확인했습니다. 개별 실행의 링크 속도를 전부 기록하지는 않았습니다.
- [통합 학습기 에포크 기록](report/blackwell/epochs.csv). 832×1216, 288장, 10에포크, 2,880스텝에서 RTX 5060 Ti는 화면 출력을 겸했고 32/16으로 2시간 48분 2초(평균 3.501초/스텝), RTX 4070 Ti SUPER는 32/32로 47분 29초(평균 0.989초/스텝)가 걸렸습니다. 트리거와 알파가 달랐고 장기 순정 대조군은 없습니다.

## 무엇을 바꿨나

1. 실제 입력 길이, 랭크, 가용 RAM·VRAM에 따라 순전파 중간값을 남깁니다. 일부는 고정 RAM에 두고 역전파 한 블록 전에 복사합니다. 공간이 부족하면 선택적으로 재계산합니다.
2. 중간값 보관 경로에서 가중치와 활성값을 GPU로 돌려보낼 때 같은 복사 스트림에 순서대로 넣습니다. 각 전송은 최대 8 MiB 단위로 나누며 BF16을 무압축 전송합니다.
3. 어텐션 역전파에서 헤드 그룹마다 임시 공간을 재사용합니다. FFN과 LoRA 연산은 새 길이에서 대조 검사를 통과한 커널을 사용합니다. 특정 기울기 합산 커널은 랭크 32와 배율 1에서만 사용합니다.

## 실행

[설치, 원본 모델, 토크나이저 준비](RUN.md) 후 `experiments/uhd`에서 실행합니다. Linux x86-64, Python 3.12, PyTorch 2.14.0+cu130, Triton 3.8.0, CUDA Toolkit 13, cuBLASLt 13 환경을 사용했습니다. 실행기는 가용 시스템 RAM 28,000 MiB, 빈 VRAM 13,900 MiB 이상을 검사합니다. 고정 RAM 상한은 기본 13,312 MiB이며 별도로 모델·캐시·운영체제 공간이 필요합니다. 입력이 너무 크면 메모리가 부족할 수 있습니다.

```bash
python build_kernel.py
python build_kernel.py --blackwell
python -m unittest discover -s . -p 'test_*.py'
```

두 번째 명령은 Ada와 공유하는 `ada_dstream.so`를 만듭니다. 이미 `--ada-1k`로 같은 버전을 빌드했다면 재사용할 수 있습니다.

### 내 데이터셋으로 저장 학습

GPU 0을 사용하는 예시입니다. `$MOSS_RUNS/custom.toml`에 sd-scripts 데이터셋 설정을 준비하고 각 image_dir에 절대 경로를 넣으세요. 배치 1, 검증 분할 없음, 매 에포크 저장입니다. 실행마다 새 이름을 사용하세요.

```bash
export MOSS_RUNS="$PWD/runs/blackwell" MOSS_LIMIT=13600
MOSS_CACHED=0 MOSS_STATS=1 bash run.sh 0 custom boost 18 bw_train --blackwell --rank 32 --alpha 16 --epochs 10
```

`--rank`는 양의 정수이며 기본 32입니다. `--alpha`는 양의 유한한 값이며 생략하면 랭크와 같습니다. 모델 기본 토크나이저의 4,096토큰 제한은 유지합니다. 가변 길이 검사와 재계산에 대한 설명은 [Ada 가이드](ADA.md)를 참고하세요.

### 측정값 검산

아래는 GPU 없이 실행할 수 있습니다. JSON에 남은 해시와 실행 조건을 비교합니다.

```bash
cd experiments/uhd  # 저장소 루트에서 시작할 때
python compare_ada_lengths.py report/blackwell/publicbwstock18.json report/blackwell/publicbw18.json
python compare_ada_lengths.py report/blackwell/publicbwstock64.json report/blackwell/publicbw64.json
```

### 직접 재현

[혼합 1K 입력용 배경 이미지](ADA.md#실행)를 준비합니다. 디렉터리와 실행 이름은 기존 파일과 겹치지 않게 지정하세요. `--audit`는 검증 전용으로 최종 배포용 LoRA를 저장하지 않습니다.

```bash
export MOSS_RUNS="$PWD/runs/bw_test" MOSS_LIMIT=13600
for data in mix1k lengths; do
    if [[ "$data" == mix1k ]]; then
        params=(--epochs 3 --rank 32 --alpha 32 --audit 18 --audit-warmup 6)
    else
        params=(--epochs 2 --rank 64 --alpha 24.5 --audit 16 --audit-warmup 8)
    fi
    MOSS_CACHED=0 bash run.sh 0 "$data" stock 18 "prep_$data" --epochs 1 --audit 2
    MOSS_CACHED=1 bash run.sh 0 "$data" boost 18 "bw_$data" --blackwell "${params[@]}"
    MOSS_CACHED=1 bash run.sh 0 "$data" stock 18 "stock_$data" "${params[@]}"
    python compare_ada_lengths.py "results/stock_$data.json" "results/bw_$data.json"
done
```
