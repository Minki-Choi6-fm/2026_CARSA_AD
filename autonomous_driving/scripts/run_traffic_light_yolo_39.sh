#!/usr/bin/env bash
# traffic_light_yolo.py 를 YOLO 전용 Python 3.9 (/opt/yolo39) 로 실행한다.
#
# run_camera_detection_39.sh 와 완전히 같은 이유/같은 방식이다 (그쪽 주석 참고).
# 요약: RTX 5070 등 Blackwell(sm_120) GPU는 cu128 PyTorch가 필요한데 그건
# cp39부터만 있어서, 이 노드만 3.9 venv로 돌린다. 팀 코드(traffic_light_yolo.py)
# 셔뱅은 그대로 두고(#!/usr/bin/env python3) 이 래퍼가 인터프리터만 바꿔 끼운다.
# /opt/yolo39 가 없는 머신(Blackwell이 아닌 GPU)은 시스템 파이썬으로 자동 폴백.
set -e

PY39=/opt/yolo39/bin/python

if [ -x "$PY39" ]; then
  PY="$PY39"
else
  PY="$(command -v python3 || true)"
  if [ -z "$PY" ]; then
    echo "[run_traffic_light_yolo_39] python3 를 못 찾았다." >&2
    exit 1
  fi
  echo "[run_traffic_light_yolo_39] $PY39 가 없어 시스템 파이썬으로 돈다: $PY" >&2
  echo "  torch / ultralytics 가 이 파이썬에 깔려 있어야 한다." >&2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NODE="$HERE/../src/perception/traffic_light_yolo.py"

if [ ! -f "$NODE" ]; then
  echo "[run_traffic_light_yolo_39] 노드 파일이 없다: $NODE" >&2
  exit 1
fi

# "$@" 로 roslaunch 가 주는 __name:= / __log:= 인자를 그대로 넘긴다.
exec "$PY" "$NODE" "$@"
