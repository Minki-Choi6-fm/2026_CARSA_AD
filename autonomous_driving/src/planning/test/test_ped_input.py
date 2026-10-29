# -*- coding: utf-8 -*-
"""lib/ped_input 테스트 (roscore 불필요).

실행: python3 test/test_ped_input.py   (planning/ 에서)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.path_conflict import EgoPath  # noqa: E402
from lib.ped_input import camera_hazard_trigger, camera_person_trigger, measurements  # noqa: E402
from lib.ped_model import NO_LIMIT, PedBank, PedParams, ped_speed_limit, stop_speed  # noqa: E402

P = PedParams()
PATH = EgoPath([(float(x), 0.0) for x in range(0, 201, 2)])
POSE = (0.0, 0.0, 0.0, 10.0)   # 원점, +x 방향, 10 m/s


class Ped(object):
    def __init__(self, x, y, source=3, pid=1):
        self.id, self.x, self.y, self.vx, self.vy = pid, x, y, 0.0, 0.0
        self.radius, self.confidence, self.source, self.age = 0.4, 0.9, source, 1.0


def check(name, cond):
    print('  %s  %s' % ('PASS' if cond else 'FAIL', name))
    return bool(cond)


def run(peds, frames=10, v0=10.0):
    bank = PedBank(P)
    for k in range(frames):
        bank.update(k * 0.1, measurements(peds, POSE, P))
    return ped_speed_limit(PATH, v0, bank.estimates(), P)[0]


def main():
    ok = True
    (_, r_lidar, _, _), = measurements([Ped(30.0, 0.0, source=2)], POSE, P)
    (_, r_cam, _, _), = measurements([Ped(30.0, 0.0, source=1)], POSE, P)
    ok &= check('카메라만 본 사람은 라이다보다 전방 오차가 크다', r_cam[0, 0] > r_lidar[0, 0])
    ok &= check('카메라 오차는 전방(깊이)이 옆보다 크다', r_cam[0, 0] > r_cam[1, 1])
    ok &= check('사람이 없으면 제한 없음', run([]) >= NO_LIMIT * 0.5)

    far, mid, near = run([Ped(40.0, 0.0)]), run([Ped(25.0, 0.0)]), run([Ped(10.0, 0.0)])
    ok &= check('경로 위 사람은 가까울수록 느리게 (40m %.1f > 25m %.1f > 10m %.1f m/s)' % (far, mid, near),
                far > mid > near)
    expect = stop_speed(25.0 - P.ego_half_len - P.stop_margin, P)
    ok &= check('경로 위 25m -> 사람 앞 %.0fm 에서 설 수 있는 속도 (%.1f m/s)' % (P.stop_margin, expect),
                abs(mid - expect) < 0.5)
    ok &= check('경로 위 4m -> 정지', run([Ped(4.0, 0.0)]) < 0.5)

    side = run([Ped(30.0, 6.0)])
    ok &= check('옆 6m 에 서 있는 사람 -> 위험 허용 속도 이상 (%.1f m/s)' % side, side >= P.risk_speed - 1e-6)
    ok &= check('뒤에 있는 사람은 무시', run([Ped(-10.0, 0.0)]) >= NO_LIMIT * 0.5)


    # 2026-10-29: 터널 카메라 단독 트리거 (camera_person_trigger)
    class Det(object):
        def __init__(self, cls='person', conf=0.5, x1=100, y1=100, x2=130, y2=190):
            self.class_name, self.confidence = cls, conf
            self.bbox_x1, self.bbox_y1, self.bbox_x2, self.bbox_y2 = x1, y1, x2, y2

    fake = lambda dist, lat: (lambda u, v: (dist, lat))
    ok &= check('카메라 사람(20 m, 옆 2 m) -> 트리거', camera_person_trigger([Det()], project=fake(20.0, -2.0)) == (20.0, -2.0))
    ok &= check('신뢰도 0.3 -> 무시', camera_person_trigger([Det(conf=0.3)], project=fake(20.0, 0.0)) is None)
    ok &= check('사람이 아닌 클래스 -> 무시', camera_person_trigger([Det(cls='car')], project=fake(20.0, 0.0)) is None)
    ok &= check('가로로 넓은 박스(h/w<1.2) -> 무시', camera_person_trigger([Det(x1=0, x2=200, y1=0, y2=100)], project=fake(20.0, 0.0)) is None)
    ok &= check('40 m(범위 밖) -> 무시', camera_person_trigger([Det()], range_m=35.0, project=fake(40.0, 0.0)) is None)
    ok &= check('옆 7 m(범위 밖) -> 무시', camera_person_trigger([Det()], lat_m=5.0, project=fake(20.0, 7.0)) is None)
    ok &= check('지면 투영 실패(None) -> 무시', camera_person_trigger([Det()], project=lambda u, v: None) is None)
    ok &= check('여럿이면 가까운 것', camera_person_trigger([Det(), Det()], project=lambda u, v: (30.0 if u < 0 else 12.0, 0.0)) is not None)


    # 2026-10-29: 바리케이드 (camera_hazard_trigger, 박스 모양 제한 없음)
    wide = Det(cls='barricade', conf=0.5, x1=0, y1=100, x2=300, y2=190)
    ok &= check('바리케이드(가로로 넓은 박스, 18 m) -> 트리거', camera_hazard_trigger([wide], 'barricade', 0.4, 40.0, 5.0, project=fake(18.0, 1.0)) == (18.0, 1.0))
    ok &= check('같은 박스를 사람 트리거는 무시(세로 박스 조건)', camera_person_trigger([Det(cls='person', x1=0, y1=100, x2=300, y2=190)], project=fake(18.0, 1.0)) is None)
    ok &= check('바리케이드 트리거는 사람을 무시', camera_hazard_trigger([Det()], 'barricade', 0.4, 40.0, 5.0, project=fake(18.0, 0.0)) is None)
    ok &= check('바리케이드 38 m(범위 40 m 안) -> 트리거', camera_hazard_trigger([wide], 'barricade', 0.4, 40.0, 5.0, project=fake(38.0, 0.0)) is not None)
    ok &= check('바리케이드 45 m(범위 밖) -> 무시', camera_hazard_trigger([wide], 'barricade', 0.4, 40.0, 5.0, project=fake(45.0, 0.0)) is None)
    ok &= check('바리케이드 신뢰도 0.3 -> 무시', camera_hazard_trigger([Det(cls='barricade', conf=0.3, x1=0, y1=100, x2=300, y2=190)], 'barricade', 0.4, 40.0, 5.0, project=fake(18.0, 0.0)) is None)

    print('PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
