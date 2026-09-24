#!/usr/bin/env python3
import rospy
import numpy as np
import cv2
from sensor_msgs.msg import CompressedImage


def warp_image(img, source_prop):
    h, w = img.shape[:2]
    image_size = (w, h)
    destination_points = np.float32([
        [0, h],
        [0, 0],
        [w, 0],
        [w, h],
    ])
    source_points = source_prop * np.float32([[w, h]] * 4)
    perspective_transform = cv2.getPerspectiveTransform(source_points, destination_points)
    warped_img = cv2.warpPerspective(img, perspective_transform, image_size, flags=cv2.INTER_LINEAR)
    return warped_img


class LaneBirdview:
    def __init__(self):
        rospy.init_node('lane_bev', anonymous=True)

        # lane_binarize.py의 RoI와 동일 - 원근보정 정확도보다 차선 픽셀을
        # 안정적으로 포함하는 것을 우선시함 (curve fitting은 완벽한 평행이 아니어도 동작함)
        self.source_prop = np.float32([
            [0.02, 0.98],
            [0.05, 0.40],
            [0.95, 0.40],
            [0.98, 0.98],
        ])

        self.img_bgr = None
        self.mask_gray = None

        self.image_sub = rospy.Subscriber(
            "/camera4/image_jpeg/compressed", CompressedImage, self.image_callback, queue_size=1
        )
        self.mask_sub = rospy.Subscriber(
            "/lane_mask/compressed", CompressedImage, self.mask_callback, queue_size=1
        )
        self.debug_pub = rospy.Publisher(
            "/lane_bev_debug/compressed", CompressedImage, queue_size=1
        )
        self.bev_mask_pub = rospy.Publisher(
            "/lane_bev_mask/compressed", CompressedImage, queue_size=1
        )

        rospy.spin()

    def image_callback(self, msg):
        np_arr = np.frombuffer(msg.data, np.uint8)
        self.img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        self.try_publish()

    def mask_callback(self, msg):
        np_arr = np.frombuffer(msg.data, np.uint8)
        mask = cv2.imdecode(np_arr, cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        self.mask_gray = mask
        self.try_publish()

    def try_publish(self):
        if self.img_bgr is None or self.mask_gray is None:
            return
        if self.img_bgr.shape[:2] != self.mask_gray.shape[:2]:
            return

        mask_bgr = cv2.cvtColor(self.mask_gray, cv2.COLOR_GRAY2BGR)
        warped_mask = warp_image(mask_bgr, self.source_prop)

        debug_img = self.img_bgr.copy()
        h, w = debug_img.shape[:2]
        roi_poly = (self.source_prop * np.float32([[w, h]] * 4)).astype(np.int32).reshape((1, -1, 2))
        cv2.polylines(debug_img, roi_poly, isClosed=True, color=(0, 255, 255), thickness=2)

        img_concat = np.concatenate([debug_img, warped_mask], axis=1)

        stamp = rospy.Time.now()

        out_msg = CompressedImage()
        out_msg.header.stamp = stamp
        out_msg.format = "jpeg"
        out_msg.data = np.array(cv2.imencode('.jpg', img_concat)[1]).tobytes()
        self.debug_pub.publish(out_msg)

        warped_mask_gray = cv2.cvtColor(warped_mask, cv2.COLOR_BGR2GRAY)
        mask_msg = CompressedImage()
        mask_msg.header.stamp = stamp
        mask_msg.format = "jpeg"
        mask_msg.data = np.array(cv2.imencode('.jpg', warped_mask_gray)[1]).tobytes()
        self.bev_mask_pub.publish(mask_msg)


if __name__ == '__main__':
    try:
        LaneBirdview()
    except rospy.ROSInterruptException:
        pass
