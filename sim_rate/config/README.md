

## 팀 원본과 다른 곳

| 항목 | 팀 원본 | 여기 | 왜 |
|---|---|---|---|
| `smooth_lagged_data` | 없음(false) | `true` | 브릿지가 GPS 스탬프를 전송지연(0.30초)만큼 되감는데, 이게 없으면 EKF 가 "너무 오래된 관측" 이라며 GPS 를 통째로 버린다 |
| `history_length` | 없음 | `0.5` | 되감기 폭(0.30)보다 커야 한다 |
| `odom1` | `/odom/wheel_speed` | `/odom/wheel_speed_scaled` | `wheel_speed_scaler` 가 배속만큼 줄인 속도 |
| `imu0_config` 가속도 | `true, true` | `false, false` | 시뮬 단위 가속도를 벽시계 dt 로 적분하는 경로 제거 |
| `odom1_config` vy | `true` | `false` | vy 가 적분 추정치라 편향이 있다. 실측에서 횡 RMS 0.99 → 0.10 m |

각 항목의 근거는 `ekf.yaml` 안 주석에 실측치와 함께 적혀 있다.
