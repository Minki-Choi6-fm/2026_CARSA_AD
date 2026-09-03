#!/usr/bin/env python3
"""
lane_lines_publisher.py
-------------------------
/lane_pixels(원본 카메라 픽셀 좌표)를 구독해서:
1) IPM(Inverse Perspective Mapping) 공식으로 픽셀 -> 실제 차량좌표계(base_link, m) 변환
   (카메라4 실측값: h=0.78m, pitch=25도, HFOV=90도, 640x480 -> VFOV 역산)
2) 좌/우 각각 3차 다항식(y = c0+c1*x+c2*x^2+c3*x^3, m 단위) 피팅
3) 변환된 점들의 x 방향 분포로 실선/점선 판별 (간격 벌어지면 점선)
4) Planning 팀 스펙에 맞는 /lane_lines (LaneLineArray) 발행
   - header.stamp: 원본 카메라 촬영 시각 그대로 (lane_pixels의 stamp를 그대로 씀)
   - frame_id: "base_link"
   - x_min/x_max: 실제로 관측된 구간만 (외삽 금지)
"""
import math
import numpy as np
import rospy

from autonomous_driving.msg import LanePixels, LaneLine, LaneLineArray

# ---- 카메라4 실측 파라미터 (MORAI Sensor Settings 화면 값) ----
CAMERA_HEIGHT = 0.78          # h [m]
CAMERA_PITCH_DEG = 25.0       # theta0, 수평 기준 하방 각도
CAMERA_X_OFFSET = 5.44        # base_link 기준 카메라 전방 오프셋 [m] (Y=0이라 좌우 오프셋 없음)
IMG_WIDTH = 640
IMG_HEIGHT = 480
HALF_HFOV_DEG = 45.0           # alpha_c = Horizontal FOV(90)/2
# alpha_r = Vertical FOV/2. 정사각 픽셀 가정: fx = (W/2)/tan(HFOV/2), VFOV = 2*atan((H/2)/fx)
_fx = (IMG_WIDTH / 2.0) / math.tan(math.radians(HALF_HFOV_DEG))
HALF_VFOV_DEG = math.degrees(math.atan((IMG_HEIGHT / 2.0) / _fx))

THETA0 = math.radians(CAMERA_PITCH_DEG)
ALPHA_R = math.radians(HALF_VFOV_DEG)
ALPHA_C = math.radians(HALF_HFOV_DEG)

# 핀홀 카메라 모델 파라미터 (지면 교차점 직접 계산용)
CX = IMG_WIDTH / 2.0
CY = IMG_HEIGHT / 2.0
FX = (IMG_WIDTH / 2.0) / math.tan(ALPHA_C)
FY = FX  # 정사각 픽셀 가정
SIN_THETA0 = math.sin(THETA0)
COS_THETA0 = math.cos(THETA0)

# ---- 실선/점선 판별 ----
DASH_GAP_THRESHOLD_M = 1.0     # 변환된 점들 사이 이 이상 비면 점선으로 판단
MIN_POINTS_FOR_LINE = 30       # 이보다 적으면 그 프레임에서 해당 선은 신뢰 안 함
MAX_VALID_X = 60.0             # 이보다 먼 변환 결과는 IPM 특성상 오차가 커서 버림


class LaneLinesPublisher:
    def __init__(self):
        rospy.init_node('lane_lines_publisher')
        self.pub = rospy.Publisher('/lane_lines', LaneLineArray, queue_size=1)
        self.sub = rospy.Subscriber('/lane_pixels', LanePixels, self.on_pixels, queue_size=1)
        rospy.loginfo(
            "[lane_lines_publisher] started. h=%.2f pitch=%.1fdeg HFOV=%.1fdeg(a_c=%.1f) "
            "VFOV(derived)=%.2fdeg(a_r=%.2f) x_offset=%.2f",
            CAMERA_HEIGHT, CAMERA_PITCH_DEG, 2 * HALF_HFOV_DEG, HALF_HFOV_DEG,
            2 * HALF_VFOV_DEG, HALF_VFOV_DEG, CAMERA_X_OFFSET
        )

    @staticmethod
    def pixels_to_vehicle_xy(us, vs):
        """us, vs: 0-indexed 픽셀 좌표 numpy 배열 (u=col, v=row).
        핀홀 카메라 모델 + 지면(z=0) 평면 교차로 직접 유도한 변환.
        반환: (x_vehicle, y_vehicle) numpy 배열 [m], base_link 기준. 유효하지 않은 점은 걸러냄."""
        a = (us.astype(np.float64) - CX) / FX
        b = (vs.astype(np.float64) - CY) / FY

        denom = SIN_THETA0 + b * COS_THETA0
        ground_hit = denom > 1e-6  # 이 조건 아니면 그 픽셀은 지면이 아니라 지평선 위(하늘)를 봄
        a = a[ground_hit]
        b = b[ground_hit]
        denom = denom[ground_hit]

        t = CAMERA_HEIGHT / denom
        x_vehicle = CAMERA_X_OFFSET + t * (COS_THETA0 - b * SIN_THETA0)
        y_vehicle = -t * a

        valid = np.isfinite(x_vehicle) & np.isfinite(y_vehicle) & (x_vehicle > 0) & (x_vehicle < MAX_VALID_X)
        return x_vehicle[valid], y_vehicle[valid]

    @staticmethod
    def classify_solid_dashed(xs):
        """변환된 x좌표들의 간격 분포로 실선/점선 판별."""
        if len(xs) < 2:
            return LaneLine.TYPE_UNKNOWN
        rounded = np.unique(np.round(xs, 1))
        if len(rounded) < 2:
            return LaneLine.TYPE_UNKNOWN
        diffs = np.diff(rounded)
        max_gap = float(np.max(diffs))
        return LaneLine.TYPE_DASHED if max_gap > DASH_GAP_THRESHOLD_M else LaneLine.TYPE_SOLID

    @staticmethod
    def build_line(xs, ys, side, color):
        n = len(xs)
        if n < MIN_POINTS_FOR_LINE:
            return None

        if n >= 4:
            deg = 3
        elif n == 3:
            deg = 2
        else:
            deg = 1

        try:
            raw_coeff = np.polyfit(xs, ys, deg)
        except np.linalg.LinAlgError:
            return None

        coeff = [0.0, 0.0, 0.0, 0.0]
        for i, c in enumerate(raw_coeff[::-1]):
            coeff[i] = float(c)

        line = LaneLine()
        line.side = side
        line.type = LaneLinesPublisher.classify_solid_dashed(xs)
        line.color = int(color) if color else LaneLine.COLOR_UNKNOWN
        line.coeff = coeff
        line.x_min = float(np.min(xs))
        line.x_max = float(np.max(xs))
        line.confidence = float(min(1.0, n / 150.0))
        return line

    def on_pixels(self, msg):
        out = LaneLineArray()
        out.header.stamp = msg.header.stamp  # 카메라 원본 촬영 시각 그대로 (매우 중요)
        out.header.frame_id = "base_link"
        out.lines = []

        if msg.left_present and len(msg.left_points) > 0:
            us = np.array([p.x for p in msg.left_points])
            vs = np.array([p.y for p in msg.left_points])
            xs, ys = self.pixels_to_vehicle_xy(us, vs)
            line = self.build_line(xs, ys, LaneLine.SIDE_LEFT, msg.left_color)
            if line is not None:
                out.lines.append(line)

        if msg.right_present and len(msg.right_points) > 0:
            us = np.array([p.x for p in msg.right_points])
            vs = np.array([p.y for p in msg.right_points])
            xs, ys = self.pixels_to_vehicle_xy(us, vs)
            line = self.build_line(xs, ys, LaneLine.SIDE_RIGHT, msg.right_color)
            if line is not None:
                out.lines.append(line)

        self.pub.publish(out)
        rospy.loginfo_throttle(
            1.0, "[lane_lines_publisher] published %d line(s): %s",
            len(out.lines),
            ", ".join(
                "side=%d type=%d color=%d x=[%.1f,%.1f] conf=%.2f" % (
                    l.side, l.type, l.color, l.x_min, l.x_max, l.confidence
                ) for l in out.lines
            ) if out.lines else "(empty)"
        )


def main():
    LaneLinesPublisher()
    rospy.spin()


if __name__ == '__main__':
    main()
