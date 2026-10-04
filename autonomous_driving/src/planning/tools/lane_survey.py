#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lane_survey : 차로별 /odom 좌표를 눌러서(r) 순서대로 자동 분류 기록하는 진단 도구.

왜 필요한가 (2026-09-24)
  K-City 콘 구간(4차로->1차로) 선제 합류 기능을 LANE_WIDTH(3.51m) 상수만
  믿고 만들었더니, 실제로는 옆차선에 차가 있는데 밀고 들어가거나 버스전용
  차로까지 넘어가는 문제가 계속 났다. 계산값 대신 실제로 차를 몰아서 각
  차로 중앙과 버스전용차로 경계선 좌표를 직접 찍는 게 맞다 - 이 코드베이스의
  다른 상수들(MISSION_OBS_X/Y, stopline_table.csv 등)도 전부 이렇게 실측으로
  정해졌다.

동작
  r 을 누를 때마다(Enter 불필요) 기록 시작/저장이 번갈아 일어난다 - 저장과
  동시에 다음 기록이 시작되진 않는다(차로 이동할 시간을 벌기 위함):
    대기 -[r]-> "다음 라벨" 기록 시작 -[r]-> 저장하고 다시 대기 -[r]-> ...
  기본 라벨 순서는 4차로 -> 3차로 -> 2차로 -> 1차로 -> 버스전용차로 경계
  이고, 그 다음부터는 extra_1, extra_2... 로 계속된다.
  q 를 누르면 지금 기록 중인 것까지 저장하고 종료한다.

  기록 중에는 /odom 이 올 때마다(보통 20~30Hz) (t, x, y) 한 줄씩 쌓인다.

사용법
  rosrun autonomous_driving lane_survey.py
  rosrun autonomous_driving lane_survey.py _out_dir:=/tmp/lane_survey
  rosrun autonomous_driving lane_survey.py _labels:="4차로,3차로,2차로,1차로,버스전용차로경계"

  _out_dir : CSV 저장 폴더 (기본 /tmp/lane_survey)
  _labels  : 쉼표로 구분한 라벨 순서 (기본 위 설명대로)
"""
import os
import sys
import csv
import time
import select
import termios
import tty

import rospy
from nav_msgs.msg import Odometry

DEFAULT_LABELS = ['lane4', 'lane3', 'lane2', 'lane1', 'bus_lane_boundary']


class RawKeyReader(object):
    """터미널을 raw 모드로 바꿔서 Enter 없이 한 글자씩 읽는다.

    스크립트 종료(정상/예외 둘 다) 시 반드시 원래 터미널 설정으로 복원해야
    한다 - 안 그러면 터미널이 이상해진 채로 남는다. 그래서 컨텍스트 매니저로
    감싼다.
    """
    def __init__(self):
        self.fd = sys.stdin.fileno()
        self.old = None

    def __enter__(self):
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc):
        if self.old is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def poll(self, timeout=0.0):
        """timeout 초 안에 입력이 있으면 그 문자 하나, 없으면 None."""
        r, _, _ = select.select([sys.stdin], [], [], timeout)
        if r:
            return sys.stdin.read(1)
        return None


class LaneSurvey(object):
    def __init__(self, out_dir, labels):
        self.out_dir = out_dir
        self.labels = labels
        self.extra_count = 0

        self.recording = False
        self.current_label = None
        self.rows = []  # (t, x, y)
        self.label_idx = 0

        self.last_odom = None
        rospy.Subscriber('/odom', Odometry, self._on_odom, queue_size=1)

        if not os.path.isdir(self.out_dir):
            os.makedirs(self.out_dir)

    def _on_odom(self, msg):
        self.last_odom = msg
        if self.recording:
            p = msg.pose.pose.position
            self.rows.append((time.time(), p.x, p.y))

    def _next_label(self):
        if self.label_idx < len(self.labels):
            label = self.labels[self.label_idx]
            self.label_idx += 1
            return label
        self.extra_count += 1
        return 'extra_%d' % self.extra_count

    def _start(self, label):
        self.current_label = label
        self.rows = []
        self.recording = True
        print('[lane_survey] 기록 시작: %s (r=이 라벨 끝내고 저장, q=종료)' % label)

    def _stop_and_save(self):
        self.recording = False
        if not self.rows:
            print('[lane_survey] %s: 기록된 점이 없어서 저장 안 함' % self.current_label)
            return
        path = os.path.join(self.out_dir, '%s.csv' % self.current_label)
        with open(path, 'w') as f:
            w = csv.writer(f)
            w.writerow(['t', 'x', 'y'])
            w.writerows(self.rows)
        print('[lane_survey] %s: %d점 저장 -> %s' % (self.current_label, len(self.rows), path))

    def on_r(self):
        # 저장과 동시에 다음 기록이 시작되지 않게, 저장 후엔 대기(idle) 상태로
        # 멈춘다 - 다음 차로로 이동할 시간을 벌기 위함(2026-09-24 사용자 요청).
        # 그 상태에서 r 을 한 번 더 눌러야 다음 라벨 기록이 시작된다.
        if self.recording:
            self._stop_and_save()
            print('[lane_survey] 대기 중 - 다음 차로로 이동 후 r 을 누르면 다음 라벨(%s) 기록 시작' %
                  (self.labels[self.label_idx] if self.label_idx < len(self.labels)
                   else 'extra_%d' % (self.extra_count + 1)))
        else:
            self._start(self._next_label())

    def on_quit(self):
        if self.recording:
            self._stop_and_save()
        print('[lane_survey] 종료')

    def spin(self):
        print('[lane_survey] /odom 대기 중... r 을 누르면 첫 라벨(%s) 기록 시작' %
              (self.labels[0] if self.labels else 'extra_1'))
        with RawKeyReader() as keys:
            rate = rospy.Rate(30)
            while not rospy.is_shutdown():
                ch = keys.poll(0.0)
                if ch:
                    if ch in ('r', 'R'):
                        self.on_r()
                    elif ch in ('q', 'Q'):
                        self.on_quit()
                        return
                rate.sleep()


def main():
    rospy.init_node('lane_survey', anonymous=True)
    out_dir = rospy.get_param('~out_dir', '/tmp/lane_survey')
    labels_param = rospy.get_param('~labels', ','.join(DEFAULT_LABELS))
    labels = [s.strip() for s in labels_param.split(',') if s.strip()]

    survey = LaneSurvey(out_dir, labels)
    survey.spin()


if __name__ == '__main__':
    main()
