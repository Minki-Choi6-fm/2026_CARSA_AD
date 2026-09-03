#!/usr/bin/env python3
import rospy
import numpy as np
import cv2
from sensor_msgs.msg import CompressedImage


from geometry_msgs.msg import Point32
from autonomous_driving.msg import LanePixels


class LaneBinarizer:
    def __init__(self):
        rospy.init_node('lane_binarize', anonymous=True)

        # ---- RoI trapezoid, ratio of (w, h): [bl, tl, tr, br] ----
        # lane_tune.py로 실측 튜닝된 값 (Sunny, 직선 구간 기준)
        self.roi_ratio = np.array([
            [0.02, 0.98],
            [0.05, 0.40],
            [0.95, 0.40],
            [0.98, 0.98],
        ], dtype=np.float32)

        # ---- White lane: HSV, V threshold relative to ROI-region max (Foggy 대응) ----
        self.WHITE_V_REL_RATIO = 0.90
        self.WHITE_S_MAX = 60

        # ---- Yellow lane: OpenCV H is 0-179 ----
        self.YELLOW_LOWER = np.array([15, 60, 100])
        self.YELLOW_UPPER = np.array([35, 255, 255])

        # ---- 정지선 제외 기준 ----
        self.STOPLINE_ASPECT_RATIO = 3.5
        self.STOPLINE_WIDTH_RATIO = 0.35

        # ---- 자잘한 노이즈(아스팔트 텍스처/압축 아티팩트) 제거 기준 ----
        self.MIN_LANE_AREA = 400

        # ---- 화살표/방향표시 등 "뾰족한 모양" 제외 기준 ----
        # 차선(대각선) 모양에 딱 맞게 회전된 최소 사각형 기준 채움비율(rotated extent).
        # 순수 점선은 거의 꽉 채움(~0.9), 화살표는 삼각형 머리 때문에 빈 공간이 뚜렷함(~0.5~0.6)
        self.MIN_ROTATED_EXTENT = 0.65

        # ---- 거의 수직인 덩어리 제외 (진행방향 화살표 몸통 대응) ----
        # 진짜 차선은 원근 때문에 항상 대각선, 화살표 몸통은 차량 진행방향과 정렬돼서 거의 수직
        self.MAX_VERTICAL_ANGLE_DEG = 15

        # ---- 뭉툭한(길쭉하지 않은) 덩어리 제외 (횡단보도 블록 등) ----
        self.MIN_ELONGATION_RATIO = 2.0

        # ---- 길쭉한 덩어리가 너무 많으면(횡단보도 등) 프레임 전체 스킵 ----
        # 진짜 차선은 항상 좌/우 2개뿐
        self.MAX_DASH_CANDIDATES = 3

        # ---- 살아남은 2개가 서로 너무 가까우면(횡단보도 줄무늬 2개) 스킵 ----
        # 진짜 좌/우 차선은 차로 폭만큼 떨어져 있어야 함
        self.MIN_LANE_GAP_RATIO = 0.35

        # ---- 시간적 추적(temporal tracking) ----
        # 직전 프레임에 차선이 있던 위치 근처만 신뢰함 -> 화살표/횡단보도/셰브론 등
        # 처음 보는 표시가 나와도 "차선이 있던 자리가 아니면" 자동으로 걸러짐
        self.prev_left_x = None
        self.prev_right_x = None
        self.left_lost_count = 0
        self.right_lost_count = 0
        self.MAX_TRACK_JUMP_PX = 80
        self.TRACK_LOST_FRAMES = 10

        # ---- Otsu가 실패(노이즈를 억지로 이분화)했을 때 감지하는 기준 ----
        # 실제 차선은 RoI 면적의 일부만 차지함 - 이 비율 넘으면 오탐으로 간주하고 버림
        self.MAX_WHITE_RATIO_IN_ROI = 0.25

        self.image_sub = rospy.Subscriber(
            "/camera4/image_jpeg/compressed", CompressedImage, self.callback, queue_size=1
        )
        self.debug_pub = rospy.Publisher(
            "/lane_binarize_debug/compressed", CompressedImage, queue_size=1
        )
        self.mask_pub = rospy.Publisher(
            "/lane_mask/compressed", CompressedImage, queue_size=1
        )
        self.pixels_pub = rospy.Publisher(
            "/lane_pixels", LanePixels, queue_size=1
        )

        rospy.spin()

    def get_roi_polygon(self, w, h):
        pts = self.roi_ratio * np.array([[w, h]] * 4, dtype=np.float32)
        return pts.astype(np.int32).reshape((1, -1, 2))

    def get_roi_mask(self, roi_poly, w, h):
        roi_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(roi_mask, roi_poly, 255)
        return roi_mask

    def make_white_mask(self, img_hsv, roi_mask):
        v_channel = img_hsv[:, :, 2]
        roi_values = v_channel[roi_mask == 255]
        if roi_values.size < 50:
            return np.zeros(v_channel.shape[:2], dtype=np.uint8)

        # RoI 안 밝기 분포로 도로(어두움)/차선(밝음) 경계를 프레임마다 자동 산출
        # (Sunny든 짙은 Foggy든 고정 비율보다 훨씬 안정적으로 적응함)
        otsu_thresh, _ = cv2.threshold(
            roi_values.astype(np.uint8).reshape(-1, 1), 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        v_thresh = max(1, int(otsu_thresh))
        lower = np.array([0, 0, v_thresh])
        upper = np.array([179, self.WHITE_S_MAX, 255])
        mask = cv2.inRange(img_hsv, lower, upper)
        rospy.loginfo_throttle(2.0, "[lane_binarize] otsu_v_thresh=%d white_px=%d",
                               v_thresh, int(np.count_nonzero(mask)))
        return mask

    def make_yellow_mask(self, img_hsv):
        return cv2.inRange(img_hsv, self.YELLOW_LOWER, self.YELLOW_UPPER)

    def _match_track(self, candidates, prev_x):
        """candidates: [(mask, center_x), ...]. prev_x 근처(MAX_TRACK_JUMP_PX 이내)에서
        가장 가까운 후보를 찾아 반환, 없으면 None."""
        if prev_x is None or not candidates:
            return None
        best = None
        best_dist = None
        for mask, cx in candidates:
            dist = abs(cx - prev_x)
            if dist <= self.MAX_TRACK_JUMP_PX and (best_dist is None or dist < best_dist):
                best = (mask, cx)
                best_dist = dist
        return best

    def _acquire_or_track(self, candidates, prev_x, other_x, side, frame_w):
        """이 side('left'/'right')의 차선 후보를 결정.
        추적 중(prev_x 있음)이면 그 근처에서 매칭 시도. 실패하면(추적 끊김)
        반대쪽 위치(other_x) 기준으로 차로 폭만큼 떨어진 후보를 새로 탐색해서 복구함
        -> 한쪽만 계속 추적되고 있어도 반대쪽을 독립적으로 재획득 가능."""
        match = self._match_track(candidates, prev_x)
        if match is not None:
            return match
        if other_x is None:
            return None
        min_gap = self.MIN_LANE_GAP_RATIO * frame_w
        best = None
        best_gap = None
        for mask, cx in candidates:
            gap = (cx - other_x) if side == 'right' else (other_x - cx)
            if gap < min_gap:
                continue
            if best is None or gap < best_gap:
                best = (mask, cx)
                best_gap = gap
        return best

    def _init_track_pair(self, candidates, frame_w):
        """추적 정보가 없을 때(콜드 스타트) 후보들 중 좌/우 차선 쌍을 새로 추정.
        후보가 너무 많거나(3개 초과), 가장 멀리 떨어진 두 개의 간격이 차로 폭보다
        좁으면 신뢰할 수 없다고 보고 (None, None) 반환.

        후보가 딱 1개뿐이면(점선 특성상 흔한 상황 - 한쪽만 마침 보이는 순간),
        화면 중앙 기준으로 좌/우 중 어느 쪽인지 추정해서 그쪽만 초기화함.
        (반대쪽은 다음 프레임에 _acquire_or_track이 "이쪽 기준으로 재탐색"해서 자동으로 마저 찾음)"""
        if len(candidates) == 1:
            mask, cx = candidates[0]
            center = frame_w / 2.0
            if cx < center:
                return candidates[0], None
            else:
                return None, candidates[0]
        if len(candidates) < 2 or len(candidates) > self.MAX_DASH_CANDIDATES:
            return None, None
        candidates_sorted = sorted(candidates, key=lambda c: c[1])
        left = candidates_sorted[0]
        right = candidates_sorted[-1]
        gap = abs(left[1] - right[1])
        if gap < self.MIN_LANE_GAP_RATIO * frame_w:
            return None, None
        return left, right

    def _evaluate_dash_shape(self, component_mask, x, y, w, h, area):
        """차선 dash 모양인지 판단. (keep여부, extent, angle, elongation, reason) 반환."""
        contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return False, 0.0, 0.0, 0.0, "no_contour"
        largest = max(contours, key=cv2.contourArea)
        (_, _), (rw, rh), _ = cv2.minAreaRect(largest)
        rect_area = rw * rh
        rotated_extent = area / float(rect_area) if rect_area > 0 else 0.0
        if rotated_extent < self.MIN_ROTATED_EXTENT:
            return False, rotated_extent, 0.0, 0.0, "extent"

        line_params = cv2.fitLine(largest, cv2.DIST_L2, 0, 0.01, 0.01)
        vx, vy = float(line_params[0]), float(line_params[1])
        angle_from_vertical = np.degrees(np.arctan2(abs(vx), abs(vy)))
        if angle_from_vertical < self.MAX_VERTICAL_ANGLE_DEG:
            return False, rotated_extent, angle_from_vertical, 0.0, "vertical"
        if angle_from_vertical > (90 - self.MAX_VERTICAL_ANGLE_DEG):
            return False, rotated_extent, angle_from_vertical, 0.0, "horizontal"

        long_side = max(rw, rh)
        short_side = min(rw, rh)
        elongation = long_side / short_side if short_side > 0 else 0.0
        if elongation < self.MIN_ELONGATION_RATIO:
            return False, rotated_extent, angle_from_vertical, elongation, "chunky"

        return True, rotated_extent, angle_from_vertical, elongation, "ok"

    def _determine_color(self, component_mask, yellow_mask):
        """해당 덩어리가 흰색/노란색 중 뭔지, 노란 마스크와의 겹침 비율로 판단."""
        total = int(np.count_nonzero(component_mask))
        if total == 0:
            return 1  # WHITE 기본값 (LanePixels.COLOR_WHITE)
        yellow_overlap = int(np.count_nonzero(cv2.bitwise_and(component_mask, yellow_mask)))
        if yellow_overlap / float(total) > 0.5:
            return 2  # YELLOW
        return 1  # WHITE

    def remove_stoplines(self, mask, yellow_mask, frame_w):
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        cleaned = np.zeros_like(mask)
        surviving_masks = []
        surviving_centers_x = []

        stopline_kernel_w = max(31, int(self.STOPLINE_WIDTH_RATIO * frame_w))
        stopline_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (stopline_kernel_w, 3))

        for label_id in range(1, num_labels):
            x, y, w, h, area = stats[label_id]
            if h == 0:
                continue
            if area < self.MIN_LANE_AREA:
                continue

            component_mask = (labels == label_id).astype(np.uint8) * 255

            aspect_ratio = w / float(h)
            is_stopline = (
                aspect_ratio >= self.STOPLINE_ASPECT_RATIO
                and w >= self.STOPLINE_WIDTH_RATIO * frame_w
            )

            if is_stopline:
                # 정지선 모양(가로로 넓은 부분)만 국소적으로 도려내고, 거기 맞닿아 있던
                # 차선 조각이 남아있으면 그건 별도 덩어리로 다시 판단함
                stopline_core = cv2.morphologyEx(component_mask, cv2.MORPH_OPEN, stopline_kernel)
                remainder = cv2.subtract(component_mask, stopline_core)
                if np.count_nonzero(remainder) < self.MIN_LANE_AREA:
                    rospy.loginfo("[lane_binarize] REJECT(stopline) area=%d pos=(%d,%d) size=%dx%d", area, x, y, w, h)
                    continue
                r_num, r_labels, r_stats, _ = cv2.connectedComponentsWithStats(remainder, connectivity=8)
                for r_id in range(1, r_num):
                    rx, ry, rw_, rh_, rarea = r_stats[r_id]
                    if rarea < self.MIN_LANE_AREA:
                        continue
                    sub_mask = (r_labels == r_id).astype(np.uint8) * 255
                    keep, ext, ang, elong, reason = self._evaluate_dash_shape(sub_mask, rx, ry, rw_, rh_, rarea)
                    if not keep:
                        rospy.loginfo("[lane_binarize] REJECT(stopline_remainder:%s) area=%d pos=(%d,%d)", reason, rarea, rx, ry)
                        continue
                    rospy.loginfo("[lane_binarize] KEEP(from_stopline) area=%d extent=%.2f angle=%.1f pos=(%d,%d)", rarea, ext, ang, rx, ry)
                    surviving_masks.append(sub_mask)
                    surviving_centers_x.append(rx + rw_ / 2.0)
                continue

            keep, ext, ang, elong, reason = self._evaluate_dash_shape(component_mask, x, y, w, h, area)
            if not keep:
                rospy.loginfo("[lane_binarize] REJECT(%s) area=%d pos=(%d,%d) size=%dx%d", reason, area, x, y, w, h)
                continue
            rospy.loginfo("[lane_binarize] KEEP area=%d extent=%.2f angle=%.1f pos=(%d,%d) size=%dx%d", area, ext, ang, x, y, w, h)
            surviving_masks.append(component_mask)
            surviving_centers_x.append(x + w / 2.0)

        candidates = list(zip(surviving_masks, surviving_centers_x))

        left_match = self._acquire_or_track(candidates, self.prev_left_x, self.prev_right_x, 'left', frame_w)
        right_match = self._acquire_or_track(candidates, self.prev_right_x, self.prev_left_x, 'right', frame_w)

        if left_match is None and right_match is None:
            # 추적 정보가 없음(콜드 스타트) 또는 둘 다 놓침 -> 새로 초기화 시도
            left_match, right_match = self._init_track_pair(candidates, frame_w)

        left_color = 0
        if left_match is not None:
            cleaned = cv2.bitwise_or(cleaned, left_match[0])
            self.prev_left_x = left_match[1]
            self.left_lost_count = 0
            left_color = self._determine_color(left_match[0], yellow_mask)
        else:
            self.left_lost_count += 1
            if self.left_lost_count > self.TRACK_LOST_FRAMES:
                self.prev_left_x = None

        right_color = 0
        if right_match is not None:
            cleaned = cv2.bitwise_or(cleaned, right_match[0])
            self.prev_right_x = right_match[1]
            self.right_lost_count = 0
            right_color = self._determine_color(right_match[0], yellow_mask)
        else:
            self.right_lost_count += 1
            if self.right_lost_count > self.TRACK_LOST_FRAMES:
                self.prev_right_x = None

        rospy.loginfo_throttle(
            1.0, "[lane_binarize] TRACK left=%s right=%s candidates=%d",
            "%.0f" % self.prev_left_x if self.prev_left_x is not None else "lost",
            "%.0f" % self.prev_right_x if self.prev_right_x is not None else "lost",
            len(candidates)
        )
        return cleaned, left_match, left_color, right_match, right_color

    def callback(self, msg):
        np_arr = np.frombuffer(msg.data, np.uint8)
        img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return

        h, w = img_bgr.shape[:2]
        img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

        roi_poly = self.get_roi_polygon(w, h)
        roi_mask = self.get_roi_mask(roi_poly, w, h)

        white_mask = self.make_white_mask(img_hsv, roi_mask)
        yellow_mask = self.make_yellow_mask(img_hsv)
        lane_mask = cv2.bitwise_or(white_mask, yellow_mask)

        lane_mask_roi = cv2.bitwise_and(lane_mask, roi_mask)

        roi_area = int(np.count_nonzero(roi_mask))
        white_area = int(np.count_nonzero(lane_mask_roi))
        if roi_area > 0 and (white_area / float(roi_area)) > self.MAX_WHITE_RATIO_IN_ROI:
            rospy.logwarn_throttle(2.0, "[lane_binarize] white ratio %.2f too high, discarding frame (Otsu misfire)",
                                    white_area / float(roi_area))
            lane_mask_roi = np.zeros_like(lane_mask_roi)
        lane_mask_clean, left_match, left_color, right_match, right_color = self.remove_stoplines(
            lane_mask_roi, yellow_mask, w
        )

        debug_img = img_bgr.copy()
        cv2.polylines(debug_img, roi_poly, isClosed=True, color=(0, 255, 255), thickness=2)
        mask_bgr = cv2.cvtColor(lane_mask_clean, cv2.COLOR_GRAY2BGR)
        img_concat = np.concatenate([debug_img, mask_bgr], axis=1)

        out_msg = CompressedImage()
        out_msg.header.stamp = msg.header.stamp  # 카메라 원본 촬영 시각을 그대로 전파 (rospy.Time.now() 아님)
        out_msg.format = "jpeg"
        out_msg.data = np.array(cv2.imencode('.jpg', img_concat)[1]).tobytes()
        self.debug_pub.publish(out_msg)

        mask_msg = CompressedImage()
        mask_msg.header.stamp = msg.header.stamp
        mask_msg.format = "jpeg"
        mask_msg.data = np.array(cv2.imencode('.jpg', lane_mask_clean)[1]).tobytes()
        self.mask_pub.publish(mask_msg)

        pixels_msg = LanePixels()
        pixels_msg.header.stamp = msg.header.stamp
        pixels_msg.header.frame_id = "camera4"

        if left_match is not None:
            ys, xs = np.where(left_match[0] == 255)
            pixels_msg.left_present = True
            pixels_msg.left_points = [Point32(x=float(u), y=float(v), z=0.0) for u, v in zip(xs, ys)]
            pixels_msg.left_color = left_color
        else:
            pixels_msg.left_present = False

        if right_match is not None:
            ys, xs = np.where(right_match[0] == 255)
            pixels_msg.right_present = True
            pixels_msg.right_points = [Point32(x=float(u), y=float(v), z=0.0) for u, v in zip(xs, ys)]
            pixels_msg.right_color = right_color
        else:
            pixels_msg.right_present = False

        self.pixels_pub.publish(pixels_msg)


if __name__ == '__main__':
    try:
        LaneBinarizer()
    except rospy.ROSInterruptException:
        pass
