# `_vendor/` 출처

이 폴더의 파일 4개는 아래 저장소에서 **한 글자도 고치지 않고** 복사한 것이다.
`fot_pp_mpc` 패키지는 이 파일들을 import해서 호출하기만 하고, 알고리즘 자체는 바꾸지 않는다.

| 항목 | 값 |
|---|---|
| 저장소 | `git@github.com:arasnu/highway-env-research.git` |
| 브랜치 | `feature/01_sampling_based_planner` |
| 커밋 | `e2f2b55340991102cb39c2809fab8363d0e71449` (2026-08-17) |
| 원래 경로 | `algorithm_scripts/fot_rev0/`, `algorithm_scripts/common/` |

| 파일 | 역할 | sha256 |
|---|---|---|
| `fot_rev0/frenet_planner_rev0_static.py` | FOT 플래너 (`plan_once_lane_ref`) | `47d0d3d489293cbecca0fb13b78946dac286d268a76f9a6b867ed0573c8a203d` |
| `common/lateral_controllers.py` | Pure Pursuit (`select_lateral_steer`) | `93aa8bef3c3523ab5c4dc0e5ab2c09d95d74caccac4d5bbac916498973c01675` |
| `common/longitudinal_controllers.py` | 종방향 MPC (`build/solve_longitudinal_mpc`) | `242622d9146f44625ff5e54e650158d9bcec8e4c13fe5605b5eba40093dd2036` |
| `common/frenet_geometry.py` | FOT 내부 좌표 변환 | `aeee541f7b2bd236e22872ec994fa355d7ade6ac755c29ec9e4c70518a584f08` |

`tests/test_vendor_integrity.py`가 위 해시를 검사한다. 원본을 갱신할 때는 파일을 다시 복사하고
이 표와 테스트의 해시를 함께 바꾼다.

## 알아둘 점

- `frenet_planner_rev0_static.py`는 파일 맨 위에서 `gymnasium`과 `highway_env`를 import하지만,
  이 둘은 파일 안의 데모 `main()`에서만 쓴다. `fot_pp_mpc._vendor_loader`가 import하는 동안만
  빈 모듈을 끼워 넣기 때문에, 두 패키지를 설치하지 않아도 된다.
- 위 두 `common/` 파일에는 이 패키지가 쓰지 않는 제어기(Stanley, LQR, 횡방향 MPC 등)도 들어 있다.
  파일을 잘라내지 않고 원본 그대로 둔 것이다.
- 원 저장소의 `LICENSE`와 `CITATION.cff`는 highway-env 상위 프로젝트(Edouard Leurent, MIT)의 것이다.
  `algorithm_scripts/` 아래 코드에는 별도 라이선스가 명시되어 있지 않으므로, 외부 공유 범위는
  원저자(연구실)에게 확인한다.
