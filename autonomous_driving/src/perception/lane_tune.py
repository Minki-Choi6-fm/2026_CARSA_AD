#!/usr/bin/env python3
import rospy
import numpy as np
import cv2
from sensor_msgs.msg import CompressedImage

WINDOW = "lane_tune"


class LaneTuner:
    def __init__(self):
        rospy.init_node('lane_tune', anonymous=True)
        self.img_bgr = None

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1500, 500)

        nop = lambda v: None
        cv2.createTrackbar('roi_bl_x', WINDOW, 2, 100, nop)
        cv2.createTrackbar('roi_bl_y', WINDOW, 98, 100, nop)
        cv2.createTrackbar('roi_tl_x', WINDOW, 5, 100, nop)
        cv2.createTrackbar('roi_tl_y', WINDOW, 40, 100, nop)
        cv2.createTrackbar('roi_tr_x', WINDOW, 95, 100, nop)
        cv2.createTrackbar('roi_tr_y', WINDOW, 40, 100, nop)
        cv2.createTrackbar('roi_br_x', WINDOW, 98, 100, nop)
        cv2.createTrackbar('roi_br_y', WINDOW, 98, 100, nop)

        cv2.createTrackbar('white_v_ratio_pct', WINDOW, 90, 100, nop)
        cv2.createTrackbar('white_s_max', WINDOW, 60, 255, nop)

        cv2.createTrackbar('yellow_h_low', WINDOW, 15, 179, nop)
        cv2.createTrackbar('yellow_h_high', WINDOW, 35, 179, nop)
        cv2.createTrackbar('yellow_s_min', WINDOW, 60, 255, nop)
        cv2.createTrackbar('yellow_v_min', WINDOW, 100, 255, nop)

        rospy.Subscriber("/camera4/image_jpeg/compressed", CompressedImage, self.callback, queue_size=1)

        rate = rospy.Rate(15)
        while not rospy.is_shutdown():
            self.render()
            key = cv2.waitKey(1) & 0xFF
            if key == ord('p'):
                self.print_params()
            elif key == ord('q'):
                break
            rate.sleep()

    def callback(self, msg):
        np_arr = np.frombuffer(msg.data, np.uint8)
        self.img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    def get_trackbar_params(self):
        g = lambda name: cv2.getTrackbarPos(name, WINDOW)
        roi_ratio = np.array([
            [g('roi_bl_x') / 100.0, g('roi_bl_y') / 100.0],
            [g('roi_tl_x') / 100.0, g('roi_tl_y') / 100.0],
            [g('roi_tr_x') / 100.0, g('roi_tr_y') / 100.0],
            [g('roi_br_x') / 100.0, g('roi_br_y') / 100.0],
        ], dtype=np.float32)
        white_v_ratio = g('white_v_ratio_pct') / 100.0
        white_s_max = g('white_s_max')
        yellow_lower = np.array([g('yellow_h_low'), g('yellow_s_min'), g('yellow_v_min')])
        yellow_upper = np.array([g('yellow_h_high'), 255, 255])
        return roi_ratio, white_v_ratio, white_s_max, yellow_lower, yellow_upper

    def render(self):
        if self.img_bgr is None:
            return
        img = self.img_bgr
        h, w = img.shape[:2]
        roi_ratio, white_v_ratio, white_s_max, yellow_lower, yellow_upper = self.get_trackbar_params()

        roi_poly = (roi_ratio * np.array([[w, h]] * 4, dtype=np.float32)).astype(np.int32).reshape((1, -1, 2))
        roi_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(roi_mask, roi_poly, 255)

        img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        v_channel = img_hsv[:, :, 2]
        roi_values = v_channel[roi_mask == 255]
        frame_max_v = int(np.max(roi_values)) if roi_values.size > 0 else 255
        v_thresh = max(1, int(frame_max_v * white_v_ratio))

        white_mask = cv2.inRange(img_hsv, np.array([0, 0, v_thresh]), np.array([179, white_s_max, 255]))
        yellow_mask = cv2.inRange(img_hsv, yellow_lower, yellow_upper)
        lane_mask = cv2.bitwise_or(white_mask, yellow_mask)
        lane_mask_roi = cv2.bitwise_and(lane_mask, roi_mask)

        debug_img = img.copy()
        cv2.polylines(debug_img, roi_poly, isClosed=True, color=(0, 255, 255), thickness=2)
        cv2.putText(debug_img, "roi_max_v=%d v_thresh=%d" % (frame_max_v, v_thresh), (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        raw_mask_bgr = cv2.cvtColor(lane_mask, cv2.COLOR_GRAY2BGR)
        roi_mask_bgr = cv2.cvtColor(lane_mask_roi, cv2.COLOR_GRAY2BGR)

        cv2.putText(debug_img, "1 ORIGINAL+ROI", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(raw_mask_bgr, "2 RAW MASK (pre-ROI)", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(roi_mask_bgr, "3 FINAL MASK (post-ROI)", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.line(debug_img, (w - 1, 0), (w - 1, h - 1), (0, 0, 255), 3)
        cv2.line(raw_mask_bgr, (w - 1, 0), (w - 1, h - 1), (0, 0, 255), 3)

        concat = np.concatenate([debug_img, raw_mask_bgr, roi_mask_bgr], axis=1)
        cv2.imshow(WINDOW, concat)

    def print_params(self):
        roi_ratio, white_v_ratio, white_s_max, yellow_lower, yellow_upper = self.get_trackbar_params()
        print("---- copy into lane_binarize.py ----")
        print("self.roi_ratio = np.array(%s, dtype=np.float32)" % np.round(roi_ratio, 2).tolist())
        print("self.WHITE_V_REL_RATIO = %.2f" % white_v_ratio)
        print("self.WHITE_S_MAX = %d" % white_s_max)
        print("self.YELLOW_LOWER = np.array(%s)" % yellow_lower.tolist())
        print("self.YELLOW_UPPER = np.array(%s)" % yellow_upper.tolist())
        print("-------------------------------------")


if __name__ == '__main__':
    try:
        LaneTuner()
    except rospy.ROSInterruptException:
        pass
