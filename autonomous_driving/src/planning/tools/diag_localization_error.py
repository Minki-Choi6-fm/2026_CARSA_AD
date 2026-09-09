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

원리 (analyze_tunnel_blackout.py와 동일 - 단 라이브라서 두 가지 다름)
  /odom과 /ego_status는 파이프라인상 서로 다른 지연을 갖고 있어서, 그냥 같은
  시각끼리 비교하면 속도에 비례해 가짜 오차가 낀다(정지시 0m, 빠를수록
  커짐). analyze_tunnel_blackout.py는 사후분석이라 "odom 시각 + shift"의
  GT를 그냥 배열에서 찾으면 됐는데(shift가 양수라 미래 시점이라도 bag에
  이미 다 들어있음), 라이브는 그게 안 됨 - odom이 막 도착한 시점엔 그
  shift만큼 미래의 GT가 아직 존재하질 않는다(실측: 이렇게 짜니 샘플 100%
  "시간범위 밖"으로 버려짐). 그래서 odom을 도착 즉시 처리하지 않고 대기열에
  넣어뒀다가, GT가 그 미래시각을 덮을 만큼 쌓인 뒤에(약 shift초 후) 그제서야
  꺼내서 비교한다 - 결과가 shift초만큼 늦게 나올 뿐, 오차 계산 자체는
  사후분석과 동일하다.

  !!! 2026-09-09 추가: shift 자동보정 !!! shift 고정값(처음엔 0.284로 시작)을
  쓰면, 파이프라인 구조가 바뀔 때마다(예: OdomBlender 도입으로 GPS-직접-반영
  구간의 지연이 예전 EKF 경로랑 달라짐) 값이 안 맞게 됨 - 실측으로 확인:
  속도 비례로 커지고 정지하면 사라지는 오차가 나타나면 백이면 백 shift가
  틀린 것. 그래서 최근 recalib_window_sec초 데이터로 analyze_tunnel_blackout.py
  와 똑같은 방식(coarse+fine grid search)의 재탐색을 recalib_interval초마다
  자동으로 돌려서 shift를 계속 갱신한다. 시작값(_shift)은 첫 재보정 전까지만
  쓰이는 fallback이다.

  !!! 2026-09-09 추가: 음영구간 전환 구간 제외 !!! 실측 확인: GPS 음영구간
  진입/복귀 순간(OdomBlender가 GPS-직접반영 <-> 추측항법 <-> blend를 오가는
  바로 그 시점)에 118m급 가짜 스파이크가 남 - 실제 위치점프(로그로 직접 대조
  확인함, 8~9m)보다 훨씬 큰 값이라 실제 위치추정 문제가 아니라 "위치가 원래
  의도적으로 불연속인 순간을 억지로 하나의 시간축으로 비교"하다 diag 도구
  계산이 깨진 것으로 판단됨. 그래서 /localization/gps_shadow를 같이 구독해서
  전환 전후 shadow_suppress_sec초(기본 3초, blend_duration 1.5s보다 넉넉히)는
  오차 통계/재보정 둘 다에서 제외한다.

사용법
  python3 diag_localization_error.py
  python3 diag_localization_error.py _shift:=0.284            # 첫 재보정 전까지 쓸 초기값
  python3 diag_localization_error.py _auto_shift:=false        # 자동보정 끄고 고정값만 쓰기
  python3 diag_localization_error.py _live_interval:=5.0   # 5초마다 중간집계 출력(0이면 끔)

Ctrl+C로 끝내면 전체 구간 평균/중앙값/최대/RMS오차와 스파이크(중앙값의 3배 또는
0.5m 중 큰 값 초과) 구간 수를 요약해서 찍는다.
"""
import bisect
import collections
import math

import numpy as np
import rospy
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool
from morai_msgs.msg import EgoVehicleStatus


class LocalizationErrorMonitor:
    def __init__(self):
        # !!! 2026-09-09 재설정 !!! OdomBlender 도입 후 실측: 최적 shift가 -0.038s로
        # 거의 0 - 예전 EKF 경로의 0.284s는 이제 안 맞음(파이프라인이 짧아져서
        # 지연도 줄어든 것으로 보임). 자동보정이 있어도 시작 직후 재탐색 전
        # (recalib_interval초 동안)엔 이 초기값을 쓰니, 실제에 가까운 값으로
        # 맞춰서 그 구간 헛값도 줄임.
        self.shift = rospy.get_param('~shift', 0.0)
        self.live_interval = rospy.get_param('~live_interval', 5.0)
        self.auto_shift = rospy.get_param('~auto_shift', True)
        self.recalib_interval = rospy.get_param('~recalib_interval', 8.0)
        self.recalib_window_sec = rospy.get_param('~recalib_window_sec', 20.0)
        self.recalib_min_samples = rospy.get_param('~recalib_min_samples', 100)
        self.shadow_suppress_sec = rospy.get_param('~shadow_suppress_sec', 3.0)

        # 음영구간 전환 감지용 - 위 docstring 참고.
        self.in_shadow = False
        self.last_shadow_transition = None  # rospy.Time.now() 기준, None=아직 전환 없음
        self.n_suppressed = 0

        # GT 버퍼 - 보간(오차 계산)과 shift 재탐색(자동보정) 둘 다에 씀. 재탐색이
        # recalib_window_sec초 분량을 봐야 하니 버퍼 보관기간도 그만큼 잡는다.
        self.gt_buf_sec = max(5.0, self.recalib_window_sec)
        self.gt_t = []   # 오름차순 유지(구독 순서가 곧 시간 순서라 append만 하면 됨)
        self.gt_x = []
        self.gt_y = []

        # odom은 도착 즉시 처리하지 않고 여기 쌓아둔다 - cb_gt가 새 GT를 받을 때마다
        # "그 GT 시각 - shift"보다 오래된(=이제 GT로 덮이는) 것부터 꺼내 처리한다.
        self.pending_odom = collections.deque()  # (t_arrival, ox, oy)

        # !!! 2026-09-09 추가 !!! shift 자동보정용 raw 버퍼. pending_odom은 처리되면
        # 바로 없어지는 소모성 큐라 재탐색에 못 씀 - 따로 안 지워지는 누적 버퍼를 둠.
        self.raw_odom_t = []
        self.raw_odom_x = []
        self.raw_odom_y = []
        self.last_recalib_time = None

        self.errs = []          # 처리된 매 /odom마다의 오차 - 종료시 평균/중앙값/최대/RMS 계산용
        self.err_t = []         # 오차가 난 시각(스파이크 구간 찾을 때 씀)
        self.n_skipped_gt_zero = 0
        self.n_skipped_no_bracket = 0

        self.last_live_print = None
        self.t_start = None

        # !!! 2026-09-09 추가 !!! 기본은 /odom(최종 출력)이지만, _odom_topic으로 다른
        # nav_msgs/Odometry 토픽도 같은 방식으로 잴 수 있게 함 - 예: /odometry/gps를
        # 지정하면 "GPS 원본 정확도"(스무딩/추측항법 전) 자체를 잴 수 있음. 지금 GPS를
        # 얼마나 더 다듬을 수 있는지(스무딩 필터를 만들 가치가 있는지) 판단할 때 씀.
        odom_topic = rospy.get_param('~odom_topic', '/odom')
        rospy.Subscriber('/ego_status', EgoVehicleStatus, self.cb_gt,
                          queue_size=50, tcp_nodelay=True)
        rospy.Subscriber(odom_topic, Odometry, self.cb_odom,
                          queue_size=50, tcp_nodelay=True)
        rospy.Subscriber('/localization/gps_shadow', Bool, self.cb_shadow,
                          queue_size=5, tcp_nodelay=True)

        rospy.on_shutdown(self.finish)
        rospy.loginfo('[diag_localization_error] 시작 - %s vs /ego_status, shift 초기값=%.3fs'
                       '(자동보정=%s, %.0f초마다 최근 %.0f초로 재탐색), %.0f초마다 중간집계'
                       ' (live_interval=0이면 끔). Ctrl+C로 끝내면 요약이 나옵니다.',
                       odom_topic, self.shift, self.auto_shift, self.recalib_interval,
                       self.recalib_window_sec, self.live_interval)

    # ── 콜백 ──────────────────────────────────────────────────────────
    # 둘 다 header.stamp 대신 "메시지가 실제로 도착한 시각"(rospy.Time.now())을
    # 씀 - analyze_tunnel_blackout.py(bag 기록 시각)/diag_latency.py(t_arr) 둘 다
    # 이 시스템에서 header.stamp를 안 믿고 이렇게 하고 있어서 그대로 따름.

    def cb_shadow(self, msg):
        if msg.data != self.in_shadow:
            self.in_shadow = msg.data
            self.last_shadow_transition = rospy.Time.now().to_sec()

    def _in_suppress_window(self, t):
        """t가 최근 음영구간 전환 시점 근처(±shadow_suppress_sec)인지."""
        if self.last_shadow_transition is None:
            return False
        return abs(t - self.last_shadow_transition) <= self.shadow_suppress_sec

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

        if self.auto_shift:
            if self.last_recalib_time is None:
                self.last_recalib_time = t  # 시작 직후엔 그냥 기준시각만 잡고 넘어감
            elif (t - self.last_recalib_time) >= self.recalib_interval:
                self.last_recalib_time = t
                self._recalibrate_shift()

    def cb_odom(self, msg):
        if self.t_start is None:
            self.t_start = rospy.Time.now().to_sec()
        t = rospy.Time.now().to_sec()
        ox, oy = msg.pose.pose.position.x, msg.pose.pose.position.y
        self.pending_odom.append((t, ox, oy))

        # 자동보정용 raw 버퍼(소모 안 되고 계속 쌓였다 오래된 것만 버려짐).
        self.raw_odom_t.append(t)
        self.raw_odom_x.append(ox)
        self.raw_odom_y.append(oy)
        cutoff = t - self.gt_buf_sec
        i = 0
        while i < len(self.raw_odom_t) and self.raw_odom_t[i] < cutoff:
            i += 1
        if i > 0:
            del self.raw_odom_t[:i]
            del self.raw_odom_x[:i]
            del self.raw_odom_y[:i]

    def _recalibrate_shift(self):
        """analyze_tunnel_blackout.py의 find_best_time_shift와 동일한 방식(coarse+fine
        grid search)을 최근 recalib_window_sec초 데이터에 돌려서 self.shift를 갱신한다."""
        if len(self.raw_odom_t) < self.recalib_min_samples or len(self.gt_t) < self.recalib_min_samples:
            return  # 아직 데이터가 모자람 - 다음 주기에 다시 시도

        now = rospy.Time.now().to_sec()
        if self.last_shadow_transition is not None and \
                (now - self.last_shadow_transition) < self.recalib_window_sec:
            # 이번 탐색 창(최근 recalib_window_sec초) 안에 음영구간 전환이 껴있음 -
            # "하나의 고정 shift로 전체를 설명한다"는 탐색 전제가 그 구간에서 깨지므로
            # 이번 주기는 건너뛰고 다음에 다시 시도(전환 시점이 창 밖으로 밀려날 때까지).
            return

        odom_t = np.array(self.raw_odom_t)
        odom_x = np.array(self.raw_odom_x)
        odom_y = np.array(self.raw_odom_y)
        gt_t = np.array(self.gt_t)
        gt_x = np.array(self.gt_x)
        gt_y = np.array(self.gt_y)

        # 겹치는 구간만, 탐색범위(±1초)만큼 여유를 두고 자른다 - 안 그러면 shift
        # 적용시 gt_t 범위를 벗어나는 지점에서 외삽값이 섞여 들어감.
        t0 = max(odom_t[0], gt_t[0]) + 1.0
        t1 = min(odom_t[-1], gt_t[-1]) - 1.0
        mask = (odom_t >= t0) & (odom_t <= t1)
        if mask.sum() < self.recalib_min_samples:
            return
        tt, ox, oy = odom_t[mask], odom_x[mask], odom_y[mask]

        def rms_at(shift):
            gx = np.interp(tt + shift, gt_t, gt_x)
            gy = np.interp(tt + shift, gt_t, gt_y)
            return np.sqrt(np.mean((ox - gx) ** 2 + (oy - gy) ** 2))

        coarse = np.arange(-1.0, 1.0001, 0.02)
        coarse_rms = [rms_at(s) for s in coarse]
        best_coarse = coarse[int(np.argmin(coarse_rms))]
        fine = np.arange(best_coarse - 0.03, best_coarse + 0.0301, 0.002)
        fine_rms = [rms_at(s) for s in fine]
        new_shift = float(fine[int(np.argmin(fine_rms))])
        new_rms = float(min(fine_rms))

        if abs(new_shift - self.shift) > 0.01:
            rospy.loginfo('[diag_localization_error] shift 재보정: %.3fs -> %.3fs '
                           '(최근 %.0f초, RMS %.3fm)',
                           self.shift, new_shift, self.recalib_window_sec, new_rms)
        self.shift = new_shift

    def _process_odom(self, t_odom, ox, oy):
        if self._in_suppress_window(t_odom):
            # 음영구간 전환 근처 - 위치가 원래 불연속적으로 바뀌는 구간이라
            # "오차"로 재는 게 의미 없음(118m 가짜 스파이크의 원인이었음). 통계/
            # 재보정 둘 다에서 뺀다.
            self.n_suppressed += 1
            return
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

        if self.n_skipped_gt_zero or self.n_skipped_no_bracket or self.n_suppressed:
            print('  참고: gt_zero로 버려진 것 %d개, 시간범위 밖이라 버려진 것 %d개, '
                  '음영구간 전환 근처라 제외한 것 %d개'
                  % (self.n_skipped_gt_zero, self.n_skipped_no_bracket, self.n_suppressed))
        print('')


if __name__ == '__main__':
    rospy.init_node('diag_localization_error', anonymous=True)
    LocalizationErrorMonitor()
    rospy.spin()
