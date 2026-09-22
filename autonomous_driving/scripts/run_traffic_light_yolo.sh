#!/usr/bin/env bash
# traffic_light_yolo.py 를 YOLO 전용 Python 3.9 (/opt/yolo39) 로 실행한다.
#
# 왜 래퍼가 필요한가
#   이 노드는 ultralytics(YOLO) 와 torch 를 쓰는데, ROS Noetic 의 시스템 파이썬
#   3.8 에는 둘 다 없다. run_camera_detection_39.sh 와 같은 이유이고 같은 방식이다.
#
# 원래는 파일 자체가 인터프리터를 하드코딩하고 있었다 (2026-09-07 제거):
#   #!/root/miniconda3/envs/yolo_gpu/bin/python
#   os.execv("/root/miniconda3/envs/yolo_gpu/bin/python", ...)
#   그 경로는 작성자 PC 에만 있다. 우리 컨테이너는 dev 사용자라 /root 를 못 읽어서
#   os.execv 가 예외로 죽었고, 노드가 아예 안 떴다. 팀원 PC 도 각자 경로가 다르다.
#   -> .py 는 표준 셔뱅(#!/usr/bin/env python3)으로 되돌리고, 어느 파이썬으로
#      돌릴지는 이 래퍼가 정한다. 환경이 다르면 이 파일만 고치면 된다.
set -e

# /opt/yolo39 는 우리 도커 이미지에만 있는 venv 다. 없으면 시스템 파이썬으로 돈다.
# ⚠️ 폴백으로 갈 때는 그 파이썬에 torch / ultralytics / opencv 가 있어야 한다.
#    없으면 여기서가 아니라 노드 안에서 ImportError 로 죽는다.
PY39=/opt/yolo39/bin/python

if [ -x "$PY39" ]; then
  PY="$PY39"
else
  PY="$(command -v python3 || true)"
  if [ -z "$PY" ]; then
    echo "[run_traffic_light_yolo] python3 를 못 찾았다." >&2
    exit 1
  fi
  echo "[run_traffic_light_yolo] $PY39 가 없어 시스템 파이썬으로 돈다: $PY" >&2
  echo "  torch / ultralytics 가 이 파이썬에 깔려 있어야 한다." >&2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NODE="$HERE/../src/perception/traffic_light_yolo.py"

if [ ! -f "$NODE" ]; then
  echo "[run_traffic_light_yolo] 노드 파일이 없다: $NODE" >&2
  exit 1
fi

# "$@" 로 roslaunch 가 주는 __name:= / __log:= 인자를 그대로 넘긴다.
exec "$PY" "$NODE" "$@"
