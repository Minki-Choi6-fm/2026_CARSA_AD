#!/usr/bin/env python3
import rospy
import numpy as np
import cv2
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String


class LaneFitting:
    def __init__(self):
        rospy.init_node('lane_fitting', anonymous=True)

        self.POLY_DEGREE = 3
        self.MIN_POINTS = 30

        # ---- 이탈 판단 기준 (BEV 픽셀 거리 기준, 아직 실제 미터 환산 전) ----
        self.WARNING_THRESHOLD_PX = 60

        self.mask_sub = rospy.Subscriber(
            "/lane_bev_mask/compressed", CompressedImage, self.callback, queue_size=1
        )
        self.debug_pub = rospy.Publisher(
            "/lane_fitting_debug/compressed", CompressedImage, queue_size=1
        )
        self.warning_pub = rospy.Publisher(
            "/lane_departure_warning", String, queue_size=1
        )

        rospy.spin()

    def check_departure(self, left_coeffs, right_coeffs, left_ys, right_ys, center_x, h):
        # 다항식을 화면 끝까지 억지로 외삽하면 데이터 없는 구간에서 값이 폭주할 수 있어서,
        # 실제 픽셀이 존재하는 가장 아래쪽(차량과 가장 가까운) 지점 기준으로만 판단함.
        near_bottom_margin = h * 0.25
        left_dist = None
        right_dist = None
        status = "OK"

        if left_coeffs is not None and len(left_ys) > 0:
            max_y = float(np.max(left_ys))
            if max_y >= (h - 1) - near_bottom_margin:
                left_x = np.polyval(left_coeffs, max_y)
                left_dist = center_x - left_x
                if left_dist < self.WARNING_THRESHOLD_PX:
                    status = "LEFT_DEPARTURE"

        if right_coeffs is not None and len(right_ys) > 0:
            max_y = float(np.max(right_ys))
            if max_y >= (h - 1) - near_bottom_margin:
                right_x = np.polyval(right_coeffs, max_y)
                right_dist = right_x - center_x
                if right_dist < self.WARNING_THRESHOLD_PX:
                    status = "RIGHT_DEPARTURE"

        return status, left_dist, right_dist

    def fit_side(self, xs, ys):
        if len(xs) < self.MIN_POINTS:
            return None
        # x를 y의 함수로 피팅 (차선이 세로로 길게 뻗어있어서 이게 더 안정적)
        coeffs = np.polyfit(ys, xs, self.POLY_DEGREE)
        return coeffs

    def callback(self, msg):
        np_arr = np.frombuffer(msg.data, np.uint8)
        mask = cv2.imdecode(np_arr, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        h, w = mask.shape[:2]
        ys, xs = np.where(mask == 255)

        center_x = w / 2.0
        left_idx = xs < center_x
        right_idx = xs >= center_x

        left_coeffs = self.fit_side(xs[left_idx], ys[left_idx])
        right_coeffs = self.fit_side(xs[right_idx], ys[right_idx])

        debug_img = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        y_plot = np.linspace(0, h - 1, 50)

        if left_coeffs is not None:
            x_plot = np.polyval(left_coeffs, y_plot)
            for x, y in zip(x_plot, y_plot):
                if 0 <= x < w:
                    cv2.circle(debug_img, (int(x), int(y)), 3, (255, 0, 0), -1)  # 파란색 = 왼쪽

        if right_coeffs is not None:
            x_plot = np.polyval(right_coeffs, y_plot)
            for x, y in zip(x_plot, y_plot):
                if 0 <= x < w:
                    cv2.circle(debug_img, (int(x), int(y)), 3, (0, 0, 255), -1)  # 빨간색 = 오른쪽

        rospy.loginfo_throttle(
            2.0, "[lane_fitting] left_pts=%d right_pts=%d left_ok=%s right_ok=%s",
            int(np.count_nonzero(left_idx)), int(np.count_nonzero(right_idx)),
            left_coeffs is not None, right_coeffs is not None
        )

        status, left_dist, right_dist = self.check_departure(
            left_coeffs, right_coeffs, ys[left_idx], ys[right_idx], center_x, h
        )
        self.warning_pub.publish(String(data=status))

        text = "status=%s" % status
        if left_dist is not None:
            text += " left=%dpx" % left_dist
        if right_dist is not None:
            text += " right=%dpx" % right_dist
        color = (0, 255, 0) if status == "OK" else (0, 0, 255)
        cv2.putText(debug_img, text, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        out_msg = CompressedImage()
        out_msg.header.stamp = rospy.Time.now()
        out_msg.format = "jpeg"
        out_msg.data = np.array(cv2.imencode('.jpg', debug_img)[1]).tobytes()
        self.debug_pub.publish(out_msg)


if __name__ == '__main__':
    try:
        LaneFitting()
    except rospy.ROSInterruptException:
        pass
