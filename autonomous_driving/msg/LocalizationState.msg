# ============================================================================
# LocalizationState.msg
#   localization_node -> vehicle_control_node 인터페이스.
#   이 필드들만 유지되면 localization_node 내부 구현(GPS+IMU -> 카메라+라이다 등)이
#   통째로 바뀌어도 vehicle_control_node는 절대 수정할 필요 없음.
# ============================================================================

Header header

# ---- 횡방향 (LateralMPC 입력) ----
float64 e_y            # 횡방향 오차 [m], 경로 진행방향 기준 좌+
float64 e_psi          # 헤딩 오차 [rad], normalize(-pi, pi]
float64 yaw_rate       # 차체 요레이트 r [rad/s] (IMU 유래, 그대로 전달)
float64 vy             # 차체기준 횡속도 [m/s] (현재는 GPS 미분 기반 추정치)
float64[] kappa_ref    # MPC 예측구간(Np) 곡률 배열, 길이는 vehicle_control의 mpc/Np와 반드시 일치해야 함

# ---- 종방향 (feedforward 입력) ----
float64 target_v       # 현재 위치의 사전계산된 목표속도 [m/s]
float64 planned_accel  # 현재 위치의 사전계산된 계획 가속도 [m/s^2] (feedforward용)

# ---- 상태 플래그 ----
bool path_ok           # 경로 로딩 + 최소 1회 이상 위치추정 완료 여부. false면 vehicle_control은 이전 조향각 유지해야 함
