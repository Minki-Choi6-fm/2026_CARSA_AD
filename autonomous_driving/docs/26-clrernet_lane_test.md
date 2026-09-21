# 26. CLRerNet pretrained 차선인지 테스트 (2026-09-06)

## 배경

기존 `lane_binarize.py`(HSV 이진화 기반, camera4 전용)가 잘 안 잡히는 문제가 있어서,
직접 학습 없이 CULane으로 pretrained된 CLRerNet을 우리 환경(MORAI K-City)에
그대로 돌려서 얼마나 잡히는지 먼저 확인하기로 함. 잘 잡히면 fine-tuning 없이
그대로 쓰고, 안 잡히면 그때 확보해둔 주행 프레임(~1300장)으로 fine-tuning 고려.

카메라는 camera4(차선 전용)가 아니라 **camera1**을 그대로 씀 - CULane이 전방
대시캠 시점 데이터라 camera1의 일반적인 전방 시야가 더 가깝다고 판단.

참고: https://github.com/hirotomusiker/CLRerNet (CULane 학습, DLA34 backbone)

## 설치 (각자 PC에서, conda로 python3.11 + nvcc 확보)

버전은 CLRerNet 공식 `docker-compose.yaml` 그대로 pin (2026-09-06 기준):
Python 3.11.9, torch 2.1.0+cu121, torchvision 0.16.0,
mmengine 0.10.5, mmcv 2.1.0, mmdet 3.3.0

**venv/apt가 아니라 conda인 이유**: Ubuntu 20.04(focal)는 deadsnakes PPA로도
python3.11을 못 구한다 (jammy 22.04부터 지원 시작 - 2026-09-06에 실제로 걸림).
conda는 배포판 파이썬 버전과 무관하게 자체 빌드된 python3.11을 주고, 커스텀 NMS
레이어 컴파일에 필요한 nvcc도 root 없이 깔아준다 - 이 두 문제를 한번에 해결.

```bash
# 1) Miniconda 설치 (root 불필요, 이미 conda/miniconda 있으면 건너뛸 것)
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh
bash ~/miniconda.sh -b -p ~/miniconda3
source ~/miniconda3/bin/activate

# 2) python3.11 + nvcc(CUDA 12.1) 전용 환경
#    주의: conda tos 미동의 에러가 나면 먼저
#      conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
#      conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda create -n clrernet python=3.11 -y
conda activate clrernet
# cuda-nvcc만으로는 컴파일러 실행파일만 오고 cuda_runtime.h 등 헤더가 없어서
# 5번 NMS 컴파일이 "cuda_runtime.h 없음"으로 실패한다 - cuda-toolkit 전체를 깐다.
conda install -c nvidia cuda-toolkit=12.1 -y
nvcc --version   # 12.1대로 나오면 성공 (5번 컴파일에 이게 필요)

# 3) clone (catkin_ws 밖, 홈 디렉토리 기본)
git clone https://github.com/hirotomusiker/CLRerNet.git ~/clrernet
cd ~/clrernet

# 4) 버전 고정 설치
pip install -U pip
# 최신 setuptools는 pkg_resources가 빠져있어서 albumentations==0.4.6(레거시 setup.py)
# 빌드가 ModuleNotFoundError: No module named 'pkg_resources' 로 실패한다 - 낮춰서 고정.
pip install "setuptools<81"
pip install "numpy<2.0"
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
pip install -U openmim==0.3.9
mim install mmcv==2.1.0
mim install mmengine==0.10.5
mim install mmdet==3.3.0
pip install -r requirements.txt
pip install "numpy<2.0"   # mmdet 계열이 다시 numpy 2.0으로 끌어올리는 경우가 있어 재고정

# 5) 커스텀 NMS CUDA 레이어 컴파일 (nvcc + cuda-toolkit 헤더 필요, 2번 참고)
cd libs/models/layers/nms
python setup.py install
cd ~/clrernet

# 6) pretrained weight (EMA 버전, F1 81.55 - 기본 DLA34보다 우수)
wget https://github.com/hirotomusiker/CLRerNet/releases/download/v0.1.0/clrernet_culane_dla34_ema.pth

# 7) 설치 확인 - ROS 없이 공식 데모 이미지로 먼저
# PYTHONPATH에 저장소 루트를 넣어야 한다 - "python demo/image_demo.py"로 실행하면
# 파이썬은 demo/ 폴더만 sys.path에 넣고 저장소 루트(~/clrernet)는 안 넣어서,
# demo 스크립트가 import하는 libs 패키지(저장소 루트에 있음)를 못 찾아
# ModuleNotFoundError: No module named 'libs' 로 죽는다.
# (공식 Dockerfile도 ENV PYTHONPATH $PYTHONPATH:/work 로 이걸 해결함 - 새 터미널마다 다시 필요)
export PYTHONPATH=$PYTHONPATH:~/clrernet
python demo/image_demo.py demo/demo.jpg \
  configs/clrernet/culane/clrernet_culane_dla34_ema.py \
  clrernet_culane_dla34_ema.pth --out-file=/tmp/clrernet_result.png
# /tmp/clrernet_result.png 에 차선 라인 그려져 있으면 성공

# 8) 이 conda 환경에서 rospy가 import 되는지 (run_camera_detection_39.sh와 같은
#    이유로 3.11도 pure-python ROS 모듈은 문제없이 import될 것으로 예상 - 검증 필요)
source /opt/ros/noetic/setup.bash
python -c "import rospy; print('rospy OK')"
```

conda 환경 이름이나 miniconda 설치 위치를 기본값(`~/miniconda3`, env명 `clrernet`)과
다르게 했다면 `run_clrernet_lane.sh`가 못 찾으니 실행 전에 지정할 것:
```bash
CLRERNET_ENV=/그경로/envs/clrernet roslaunch autonomous_driving clrernet_lane_test.launch
```

## 실행

```bash
roslaunch autonomous_driving clrernet_lane_test.launch
```

`/clrernet_lane_debug/compressed` 를 `rqt_image_view`로 보면서 판단:
- 대부분(체감상 90%+) 프레임에서 정상 검출 -> fine-tuning 없이 그대로 채택
- 상당수 프레임에서 누락/오검출 -> 확보한 주행 프레임(~1300장)으로 fine-tuning 논의

clone 위치를 `~/clrernet` 이 아닌 다른 곳으로 했다면:
```bash
roslaunch autonomous_driving clrernet_lane_test.launch clrernet_root:=/그경로
```

## 아직 안 한 것 (이번 테스트 범위 밖)

- base_link 좌표 변환, `/lane_lines` 발행 등 실제 파이프라인 연동 - 검출 품질부터
  확인한 다음 논의
- fine-tuning 여부/방법
- camera4 전용 `lane_binarize.py`/`lane_lines_publisher.py`와의 통합 또는 대체 여부
