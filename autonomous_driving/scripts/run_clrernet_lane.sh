#!/usr/bin/env bash
# clrernet_lane_node.py 를 CLRerNet 전용 conda 환경(python3.11)으로 실행한다.
#
# run_camera_detection_39.sh / run_traffic_light_yolo_39.sh 와 같은 이유의 래퍼다:
# mmcv/mmdet/mmengine 이 시스템 파이썬(3.8)엔 없고, CLRerNet 자체가 python3.11 +
# 정확히 pin된 버전 조합을 요구해서 전용 환경으로 분리했다.
#
# venv가 아니라 conda 인 이유: Ubuntu 20.04(focal)는 deadsnakes PPA로도
# python3.11을 못 구한다(jammy 22.04부터 지원) - conda가 배포판 파이썬 버전과
# 무관하게 자체 빌드된 python3.11을 주고, 커스텀 NMS 레이어 컴파일에 필요한
# nvcc도 root 없이 설치 가능해서 conda로 감(docs/26-clrernet_lane_test.md 참고).
#
# 저 두 래퍼와 달리 이건 "없으면 시스템 파이썬으로 폴백" 옵션이 없다 - mmdet 계열이
# 시스템 파이썬에 있을 가능성이 사실상 없기 때문. 환경이 없으면 그냥 에러로 죽는다.
set -e

CLRERNET_ENV="${CLRERNET_ENV:-$HOME/miniconda3/envs/clrernet}"
PY="$CLRERNET_ENV/bin/python"

if [ ! -x "$PY" ]; then
  echo "[run_clrernet_lane] CLRerNet conda 환경 파이썬이 없다: $PY" >&2
  echo "  CLRerNet 설치가 안 됐거나 conda 환경 이름/miniconda 설치 위치가 다르다." >&2
  echo "  다른 위치/이름으로 설치했으면: CLRERNET_ENV=/그경로 roslaunch ..." >&2
  exit 1
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NODE="$HERE/../src/perception/clrernet_lane_node.py"

if [ ! -f "$NODE" ]; then
  echo "[run_clrernet_lane] 노드 파일이 없다: $NODE" >&2
  exit 1
fi

# "$@" 로 roslaunch 가 주는 __name:= / __log:= / _clrernet_root:= 등을 그대로 넘긴다.
exec "$PY" "$NODE" "$@"
