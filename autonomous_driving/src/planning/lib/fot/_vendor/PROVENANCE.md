# `_vendor/` 출처

`frenet_planner_rev0_static.py` 는 연구실 저장소에서 **한 글자도 고치지 않고** 복사했다
(seoyoung 브랜치 `seoyoung/highwayenv/fot_pp_mpc/_vendor/fot_rev0/` 와 같은 파일).

| 항목 | 값 |
|---|---|
| 저장소 | `git@github.com:arasnu/highway-env-research.git` |
| 브랜치 / 커밋 | `feature/01_sampling_based_planner` / `e2f2b55340991102cb39c2809fab8363d0e71449` (2026-08-17) |
| 원래 경로 | `algorithm_scripts/fot_rev0/frenet_planner_rev0_static.py` |
| sha256 | `47d0d3d489293cbecca0fb13b78946dac286d268a76f9a6b867ed0573c8a203d` |

- 이 파일은 맨 위에서 `gymnasium`, `highway_env`, `common/` 의 제어기 모듈(`lateral_controllers`,
  `longitudinal_controllers`, `frenet_geometry`)을 import 하지만, 쓰는 곳은 파일 안의 데모 `main()` 뿐이다.
  계획 함수 `plan_once_lane_ref` 는 하나도 안 쓴다. 그래서 그 파일들은 복사하지 않고
  `lib/fot/fot.py::load_fot()` 가 import 하는 동안만 빈 모듈을 끼운다.
- 원본을 고치지 말고 `lib/fot/fot.py` 처럼 바깥에서 감싼다. `test/test_fot_overtake.py` 가 해시를 검사한다.
- 원 저장소의 라이선스는 상위 highway-env(MIT) 것이고 `algorithm_scripts/` 에는 별도 표기가 없다.
  외부 공유 범위는 연구실에 확인한다.
