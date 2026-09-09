#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
diag_localization_error : /odom(추정) vs /ego_status(GT) 위치오차를 실시간으로
재고, Ctrl+C로 끄면 평균/중앙값/최대/RMS를 요약해서 찍는다.

왜 필요한가
  지금까지는 rosbag record로 녹화 -> analyze_tunnel_blackout.py로 사후분석,
  이 두 단계를 매번 거쳤다. 급제동 튜닝처럼 "값 하나 바꾸고 바로 결과 보고
  싶다"는 반복이 많을 땐 bag 파일 왔다갔다 하는 게 느림 - 그래서 라이브로
  구독하면서 바로 오차를 재는 버전.

원리 (analyze_tunnel_blackout.py와 동일 - 단 라이브라서 한 가지 다름)
  /odom과 /ego_status는 파이프라인상 서로 다른 지연(실측 약 0.28초)을 갖고
  있어서, 그냥 같은 시각끼리 비교하면 속도에 비례해 가짜 오차가 낀다(정지시
  0m, 60km/h면 4m대로 부풀려짐). analyze_tunnel_blackout.py는 사후분석이라
  "odom 시각 + shift"의 GT를 그냥 배열에서 찾으면 됐는데(shift가 양수라 미래
  시점이라도 bag에 이미 다 들어있음), 라이브는 그게 안 됨 - odom이 막 도착한
  시점엔 그 shift만큼 미래의 GT가 아직 존재하질 않는다(실측: 이렇게 짜니
  샘플 100% "시간범위 밖"으로 버려짐). 그래서 odom을 도착 즉시 처리하지 않고
  대기열에 넣어뒀다가, GT가 그 미래시각을 덮을 만큼 쌓인 뒤에(약 shift초
  후) 그제서야 꺼내서 비교한다 - 결과가 shift초만큼 늦게 나올 뿐, 오차 계산
  자체는 사후분석과 동일하다.

사용법
  python3 diag_localization_error.py
  python3 diag_localization_error.py _shift:=0.284
  python3 diag_localization_error.py _live_interval:=5.0   # 5초마다 중간집계 출력(0이면 끔)

Ctrl+C로 끝내면 전체 구간 평균/중앙값/최대/RMS오차와 스파이크(중앙값의 3배 또는
0.5m 중 큰 값 초과) 구간 수를 요약해서 찍는다.
"""
import bisect
import collections
import math

import rospy
from nav_msgs.msg import Odometry
from morai_msgs.msg import EgoVehicleStatus


class LocalizationErrorMonitor:
    def __init__(self):
        self.shift = rospy.get_param('~shift', 0.284)
        self.live_interval = rospy.get_param('~live_interval', 5.0)
        # GT 버퍼 - 보간에 쓸 앞뒤 샘플을 찾을 수 있을 만큼만 들고 있으면 되니까
        # 넉넉히 몇 초치만 쌓고 오래된 건 버린다(무한정 쌓으면 메모리/탐색시간 낭비).
        self.gt_buf_sec = 5.0
        self.gt_t = []   # 오름차순 유지(구독 순서가 곧 시간 순서라 append만 하면 됨)
        self.gt_x = []
        self.gt_y = []

        # odom은 도착 즉시 처리하지 않고 여기 쌓아둔다 - cb_gt가 새 GT를 받을 때마다
        # "그 GT 시각 - shift"보다 오래된(=이제 GT로 덮이는) 것부터 꺼내 처리한다.
        self.pending_odom = collections.deque()  # (t_arrival, ox, oy)

        self.errs = []          # 처리된 매 /odom마다의 오차 - 종료시 평균/중앙값/최대/RMS 계산용
        self.err_t = []         # 오차가 난 시각(스파이크 구간 찾을 때 씀)
        self.n_skipped_gt_zero = 0
        self.n_skipped_no_bracket = 0

        self.last_live_print = None
        self.t_start = None

        rospy.Subscriber('/ego_status', EgoVehicleStatus, self.cb_gt,
                          queue_size=50, tcp_nodelay=True)
        rospy.Subscriber('/odom', Odometry, self.cb_odom,
                          queue_size=50, tcp_nodelay=True)

        rospy.on_shutdown(self.finish)
        rospy.loginfo('[diag_localization_error] 시작 - shift=%.3fs, %.0f초마다 중간집계'
                       ' (live_interval=0이면 끔). 결과는 %.2f초 지연되어 나옵니다. '
                       'Ctrl+C로 끝내면 요약이 나옵니다.',
                       self.shift, self.live_interval, self.shift)

    # ── 콜백 ──────────────────────────────────────────────────────────
    # 둘 다 header.stamp 대신 "메시지가 실제로 도착한 시각"(rospy.Time.now())을
    # 씀 - analyze_tunnel_blackout.py(bag 기록 시각)/diag_latency.py(t_arr) 둘 다
    # 이 시스템에서 header.stamp를 안 믿고 이렇게 하고 있어서 그대로 따름.

    def cb_gt(self, msg):
        # 9109(대회 제한 채널)로 띄우면 position이 전부 (0,0)으로 와서 못 씀 -
        # analyze_tunnel_blackout.py와 동일하게 걸러낸다.
        if msg.position.x == 0.0 and msg.position.y == 0.0:
            self.n_skipped_gt_zero += 1
            return
        t = rospy.Time.now().to_sec()
        self.gt_t.append(t)
        self.gt_x.append(msg.position.x)
        self.gt_y.append(msg.position.y)

        # 오래된 것부터 정리 - 앞에서부터 지우면 되니까 리스트 그대로 pop(0) 반복
        cutoff = t - self.gt_buf_sec
        i = 0
        while i < len(self.gt_t) and self.gt_t[i] < cutoff:
            i += 1
        if i > 0:
            del self.gt_t[:i]
            del self.gt_x[:i]
            del self.gt_y[:i]

        # 이제 GT가 "odom도착시각 + shift"까지 덮은 대기중인 odom들을 꺼내 처리한다.
        while self.pending_odom and self.pending_odom[0][0] + self.shift <= t:
            t_odom, ox, oy = self.pending_odom.popleft()
            self._process_odom(t_odom, ox, oy)

    def cb_odom(self, msg):
        if self.t_start is None:
            self.t_start = rospy.Time.now().to_sec()
        t = rospy.Time.now().to_sec()
        self.pending_odom.append((t, msg.pose.pose.position.x, msg.pose.pose.position.y))

    def _process_odom(self, t_odom, ox, oy):
        t_query = t_odom + self.shift
        if len(self.gt_t) < 2 or t_query < self.gt_t[0] or t_query > self.gt_t[-1]:
            # GT가 잠깐 끊겼거나 막 시작한 참이라 아직 그 시각을 못 덮음 - 억지로
            # 외삽하지 않고 이번 샘플만 건너뜀.
            self.n_skipped_no_bracket += 1
            return

        # 선형보간 - bisect로 앞뒤 두 점 찾기
        i = bisect.bisect_left(self.gt_t, t_query)
        if i == 0:
            gx, gy = self.gt_x[0], self.gt_y[0]
        else:
            t0, t1 = self.gt_t[i - 1], self.gt_t[i]
            if t1 <= t0:
                gx, gy = self.gt_x[i], self.gt_y[i]
            else:
                a = (t_query - t0) / (t1 - t0)
                gx = self.gt_x[i - 1] + a * (self.gt_x[i] - self.gt_x[i - 1])
                gy = self.gt_y[i - 1] + a * (self.gt_y[i] - self.gt_y[i - 1])

        err = math.hypot(ox - gx, oy - gy)

        now = rospy.Time.now().to_sec()
        self.errs.append(err)
        self.err_t.append(now)

        if self.live_interval > 0:
            if self.last_live_print is None or (now - self.last_live_print) >= self.live_interval:
                self.last_live_print = now
                n = len(self.errs)
                recent = self.errs[-200:]  # 최근 구간 위주로(전체 평균은 종료시 따로)
                rospy.loginfo('[diag_localization_error] n=%d  현재오차=%.3fm  '
                               '최근평균=%.3fm  최근최대=%.3fm',
                               n, err, sum(recent) / len(recent), max(recent))

    # ── 종료 요약 ─────────────────────────────────────────────────────
    def finish(self):
        print('')
        print('[diag_localization_error] 종료 - 요약')
        n = len(self.errs)
        if n == 0:
            print('  샘플이 0개입니다. /odom, /ego_status 둘 다 들어왔는지, '
                  '/ego_status가 9109(GT 없는 채널)는 아닌지 확인하세요.')
            print('  (gt_zero로 버려진 것 %d개, 시간범위 밖이라 버려진 것 %d개)'
                  % (self.n_skipped_gt_zero, self.n_skipped_no_bracket))
            return

        errs_sorted = sorted(self.errs)
        mean = sum(self.errs) / n
        median = errs_sorted[n // 2] if n % 2 == 1 else \
            0.5 * (errs_sorted[n // 2 - 1] + errs_sorted[n // 2])
        rms = math.sqrt(sum(e * e for e in self.errs) / n)
        emax = max(self.errs)
        imax = self.errs.index(emax)
        dur = (self.err_t[-1] - self.err_t[0]) if n > 1 else 0.0

        print('  샘플 %d개, 구간 %.1f초' % (n, dur))
        print('  평균 %.3fm  중앙값 %.3fm  RMS %.3fm  최대 %.3fm' % (mean, median, rms, emax))
        print('  최대오차 시각(노드 시작 후) %.1fs' % (self.err_t[imax] - self.err_t[0]
                                                    if n > 1 else 0.0))

        # 스파이크 구간 수 - analyze_tunnel_blackout.py와 동일한 문턱값 규칙
        thresh = max(median * 3, 0.5)
        n_spike = sum(1 for e in self.errs if e > thresh)
        print('  스파이크 문턱값 %.3fm(중앙값의 3배 또는 0.5m 중 큰 값) 초과 샘플 %d개'
              % (thresh, n_spike))

        if self.n_skipped_gt_zero or self.n_skipped_no_bracket:
            print('  참고: gt_zero로 버려진 것 %d개, 시간범위 밖이라 버려진 것 %d개'
                  % (self.n_skipped_gt_zero, self.n_skipped_no_bracket))
        print('')


if __name__ == '__main__':
    rospy.init_node('diag_localization_error', anonymous=True)
    LocalizationErrorMonitor()
    rospy.spin()
