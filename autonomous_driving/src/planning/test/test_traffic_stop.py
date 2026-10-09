# -*- coding: utf-8 -*-
"""신호등 정지 로직 단위 테스트 (ROS 불필요).

실행: python3 -m unittest test.test_traffic_stop   (planning/ 에서)  또는  python3 test/test_traffic_stop.py
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.traffic_light_limit import LimitParams   # noqa: E402
from lib.traffic_stop import TrafficStop, load_stops  # noqa: E402

NO_LIMIT = 1e5
LOOP = 2183.4


def make(index, route_pos=315.9):
    f = tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False)
    f.write('route_pos_m,tl_id,light_index,enforce_stop\n%s,C1,%d,true\n' % (route_pos, index))
    f.close()
    try:
        stops = load_stops(f.name)
    finally:
        os.unlink(f.name)
    return TrafficStop(stops, LOOP, LimitParams(2.0, 5.0, 60.0), timeout=0.5, go_confirm=0.5)


class Drive(object):
    def __init__(self, ts):
        self.ts, self.t, self.limit = ts, 0.0, None

    def step(self, s, colors):
        self.t += 0.05
        self.ts.update_position(s, self.t)
        if colors is not None:
            self.ts.observe(colors, self.t, self.t)
        self.limit = self.ts.tick(self.t)
        return self.limit


class TrafficStopTest(unittest.TestCase):
    def test_position_jump_far_from_stop_line_does_not_stop_and_recovers(self):
        d = Drive(make(2))
        s = 1000.0
        for _ in range(20):
            d.step(s, None)
            s += 0.8
        s += 40.0                                    # /odom 점프
        d.step(s, None)
        self.assertEqual(d.ts.fault, 'POSITION_JUMP')
        self.assertGreaterEqual(d.limit, NO_LIMIT)   # 정지선이 멀면 서지 않는다
        for _ in range(30):                          # 이후 연속으로 이어지는 위치
            s += 0.8
            d.step(s, None)
        self.assertIsNone(d.ts.fault)                # 자동 복구
        self.assertGreaterEqual(d.limit, NO_LIMIT)

    def test_position_jump_near_stop_line_stops_until_recovered(self):
        d = Drive(make(2))
        s = 260.0
        for _ in range(10):
            d.step(s, ['RED'])
            s += 0.8
        d.step(s + 30.0, ['RED'])                    # 정지선(315.9) 18m 앞으로 점프
        self.assertEqual(d.limit, 0.0)
        s += 30.0
        for _ in range(30):
            s += 0.1
            d.step(s, ['RED'])
        self.assertIsNone(d.ts.fault)                # 복구돼도 빨간불이면 정상 로직대로 선다
        self.assertLess(d.limit, NO_LIMIT)

    def approach_and_stop(self, d):
        s = 300.0
        for _ in range(40):
            d.step(s, ['RED'])
            s += 0.3
        for _ in range(20):
            d.step(311.5, ['RED'])
        self.assertEqual(d.ts.state, 'HOLD')
        self.assertEqual(d.limit, 0.0)

    def test_red_holds(self):
        d = Drive(make(2))
        self.approach_and_stop(d)
        for _ in range(100):
            d.step(311.5, ['RED'])
        self.assertEqual(d.limit, 0.0)

    def test_green_then_light_lost_keeps_going(self):
        """2번 신호: 초록 확인 후 출발, 신호등이 시야에서 사라져도 다시 서면 안 된다 (2026-10-04 실주행 버그)."""
        for index in (1, 2, 3, 4):
            go_color = ['GREEN_ARROW_LEFT'] if index == 4 else ['GREEN']    # 4번은 좌회전 화살표만 통행 허용
            d = Drive(make(index))
            self.approach_and_stop(d)
            for _ in range(6):
                d.step(311.5, go_color)
            self.assertGreaterEqual(d.limit, NO_LIMIT, 'index %d 초록 후 풀려야 한다' % index)
            for i in range(10):
                d.step(311.5 + i * 0.2, go_color)
            for _ in range(40):
                d.step(313.5, [])             # 신호등이 안 보임: 빈 관측
            self.assertGreaterEqual(d.limit, NO_LIMIT, 'index %d: 신호등이 사라져도 통과 유지' % index)

    def test_passing_ends_after_pass_margin(self):
        d = Drive(make(2))
        self.approach_and_stop(d)
        for _ in range(6):
            d.step(311.5, ['GREEN'])
        s = 311.5
        for _ in range(200):
            s += 0.2
            d.step(s, [])
        self.assertIsNone(d.ts.target)         # 선을 충분히 지나면 다음 선을 찾는 상태로 돌아간다

    def test_unknown_light_still_brakes_when_never_seen(self):
        d = Drive(make(2))
        s = 300.0
        for _ in range(60):
            d.step(s, None)
            s += 0.15
        self.assertLess(d.limit, NO_LIMIT)


if __name__ == '__main__':
    unittest.main()
