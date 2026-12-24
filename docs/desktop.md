# RS MOSS 학습기 GUI

[최신 소스판](https://github.com/raspie10032/RS-MOSS-Trainer/archive/refs/heads/main.zip)은 처음 실행하면 영어로 열립니다. 오른쪽 위 **English** 메뉴에서 **한국어**를 선택하면 즉시 전환되고 다음 실행에도 유지됩니다.

Linux 소스판에서 [Blackwell 손실 가속(MXFP8)](../experiments/uhd/MXFP8.md)을 선택할 수 있습니다. 같은 메뉴의 MXFP8 Dense 실험 프로필은 FFN Up/Gate에도 `scaled_mm`을 사용합니다. Dense는 FFN 활성값을 전송할 때 무손실 압축도 사용합니다. 두 모드 모두 MXFP8 양자화로 학습 결과가 달라집니다.

**Full DiT**에서는 [MXFP8 Dense와 블록 입력 무손실 압축](../finetune/README.md)을 각각 선택합니다. 둘 다 기본값은 꺼짐입니다.

저장소 루트에서 실행합니다. GUI는 PySide6로 동작하며 학습은 선택한 Python의 별도 프로세스에서 진행합니다. 학습용으로 BF16을 지원하는 NVIDIA GPU 한 장이 필요합니다.

| 실행 환경 | 순정 LoRA · 캐시 생성 | Ada · Blackwell · 전체 DiT |
|---|---|---|
| Linux | 선택 가능 | 선택 가능 |
| Windows 기본 환경 | 선택 가능 | 비활성 |
| Windows WSL2 + WSLg | Linux 경로 사용 | Linux 커널 설치 후 시도 가능 |

Linux에서 실제 창과 진행 중인 학습 로그를 확인했습니다. 학습 명령과 프로세스 제어는 자동 검사로 확인했습니다. Windows 및 WSL2 실기와 GUI로 시작하는 전체 GPU 학습은 검증 전입니다. 부스트는 Linux 공유 라이브러리와 시스템 메모리 조회에 의존합니다. WSL2에서 메모리 상한과 고정 RAM 할당이 충분한지 확인하세요.

## Linux 또는 WSL2

이 저장소에 이미 사용할 프로필의 학습 환경을 설치했다면 해당 가상환경에서 아래 두 명령으로 시작하세요. GUI의 모든 LoRA 모드는 `experiments/uhd/.runtime`을, 전체 DiT와 캐시 생성은 루트의 `.runtime`을 사용합니다. 이전 버전에서 옮겨 왔다면 새로 압축을 푼 폴더에도 필요한 런타임을 설치하세요.

```bash
python -m pip install -r requirements-gui.txt
python gui.py
```

새 환경은 Python 3.12와 Git을 준비한 뒤 아래 순서대로 설치합니다. 이미 설치한 모드의 bootstrap 단계는 건너뛰세요.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
python -m pip install -r requirements-gui.txt
python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install triton==3.8.0
# GUI의 LoRA 3종용
(cd experiments/uhd && python bootstrap.py)
(cd experiments/uhd/.runtime/stock && python -m pip install -r requirements.txt)
# Full DiT 캐시 및 파인튜닝을 사용할 경우
python bootstrap.py
# 순정 LoRA 또는 전체 DiT로 시작할 때
bash gui.sh
```

**LoRA 부스트**를 처음 실행하기 전에 CUDA Toolkit 13과 호환 C++ 컴파일러를 설치하고, 위 가상환경에서 커널 두 개를 빌드하세요. 부스트 시작 시 가용 시스템 RAM 28,000 MiB 이상을 확인합니다.

```bash
(cd experiments/uhd && python build_kernel.py && python build_kernel.py --ada-1k)
bash gui.sh
```

[Blackwell SM 12.0](../experiments/uhd/BLACKWELL.md)에서도 같은 커널을 사용합니다. 빌드 옵션 `--blackwell`과 `--ada-1k`는 같은 동작을 합니다. 학습할 때는 GPU에 맞게 [Ada SM 8.9](../experiments/uhd/ADA.md) 또는 Blackwell 프로필을 선택하세요. [전체 DiT](../finetune/README.md)는 이 두 커널을 빌드할 필요가 없습니다.

WSL에서는 Linux용 Python과 Linux 경로를 쓰세요. WSL의 홈 폴더에 별도로 설치하고 WSL 터미널에서 실행하는 방식을 권장합니다. Windows 드라이브에 설치한 경우 기본 WSL 배포판에서 해당 폴더가 보이면 gui-wsl.bat로도 실행할 수 있습니다. 두 환경에서 .venv와 .runtime을 공유하지 마세요.

## Windows 기본 환경

Git for Windows와 Python 3.12 x64가 필요합니다. PowerShell에서 압축을 푼 폴더로 이동합니다. 아래 CUDA 패키지 버전은 Linux 검증 환경 기준이며 Windows용 휠과 드라이버 호환성을 확인하세요.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -r requirements-gui.txt
.\.venv\Scripts\python.exe -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe experiments\uhd\bootstrap.py
Push-Location experiments\uhd\.runtime\stock
..\..\..\..\.venv\Scripts\python.exe -m pip install -r requirements.txt
Pop-Location
# Full DiT 캐시를 만들 때만 실행
.\.venv\Scripts\python.exe bootstrap.py
.\gui.bat
```

## 작업 순서

![Blackwell 학습 설정과 예시 로그](desktop.png)

화면의 수치는 기능 설명을 위한 예시입니다. [모델 파일 준비](https://github.com/kohya-ss/sd-scripts/blob/v0.12.2/docs/moss_image_train_network.md) 후 아래 순서로 진행하세요.

1. 프로필과 GPU를 선택하세요. GPU 목록을 읽지 못하면 번호나 UUID 하나를 입력합니다.
2. 이미지와 같은 이름의 캡션(.txt)이 바로 들어 있는 쓰기 가능한 폴더를 선택합니다. MOSS Native JSON은 한 줄로 저장합니다. 캐시는 이미지 옆에 기록됩니다. 이미지·캡션·인코더가 바뀌면 기존 캐시와 분리하세요.
3. **모델 폴더 검색**에서 ComfyUI의 models 폴더를 고르거나 직접 파일을 지정하세요. 기본 검색 위치는 저장소의 models, experiments/uhd/models, 홈의 AI/ComfyUI/models와 ComfyUI/models입니다. MOSS_MODELS, MOSS_PYTHON, MOSS_OUTPUT 환경 변수로 기본 위치를 지정할 수 있습니다.
4. **학습 설정**에서 에포크와 학습률 등을 확인합니다. LoRA는 배치 1, 블록 스왑은 순정 32개, 부스트 18개로 실행합니다. Ada와 Blackwell의 추가 VRAM 여유는 중간값 보관 예산에서 차감하는 값입니다. 기본 0 MiB이고 큰 값은 재계산을 늘릴 수 있습니다. CLI에서는 MOSS_LAYOUT_RESERVE_MIB로 지정합니다.
5. **명령 확인** 후 시작합니다. 전체 DiT는 먼저 캐시를 만들고 페어가 있는 데이터 폴더를 선택하세요. 하위 폴더까지 포함되므로 전용 폴더를 권장합니다.
6. 새 실행 폴더에 settings.json, train.log와 학습 결과 weights가 생깁니다. 가중치는 에포크마다 저장됩니다. 재개하려면 학습 전에 상태 저장을 켜고 이후 본인이 저장한 LoRA 상태 폴더 또는 전체 DiT의 .state.safetensors를 지정하세요. 목표 에포크는 완료한 횟수를 포함합니다.

**기존 로그 열기**는 읽기 전용입니다. GUI로 시작한 학습만 중단할 수 있습니다. 중단 시 저장되지 않은 진행분이 사라지며 6초 뒤에도 종료되지 않으면 강제로 종료합니다. 저장 중에는 중단하지 마세요.
