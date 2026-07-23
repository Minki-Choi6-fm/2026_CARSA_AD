// ============================================================================
// vehicle_control.cpp
//   LateralMPC(Rajamani 표준형 4상태 Dynamic Bicycle) + 종방향 제어 전담 노드.
//   위치추정/경로추종은 localization_node로 완전히 이전됨 - 이 파일은
//   /localization/state(LocalizationState) 하나만 구독해서 쓰고, GPS/waypoint csv/
//   dead-reckoning 등은 전혀 모름. localization_node가 나중에 카메라+라이다 기반으로
//   통째로 바뀌어도 이 파일은 절대 안 건드려도 됨.
//
//   종방향 제어는 "로컬라이제이션과 완전 독립"이라는 원칙에 따라, vx/ax를 오직
//   /ego_status(경기용 181바이트 UDP -> ROS 변환 토픽)의 속도값 + IMU 실측
//   linear_acceleration.x 로만 추정함 (LongitudinalStateEstimator).
//
// !!! 통합 전 확인 상태 !!!
//   1) /localization/state 의 kappa_ref[0]을 "현재 위치 곡률"의 근사치로 씀
//      (원래는 waypoint의 정확한 nearest_idx 곡률이었는데, 이제 그 정보가 이 노드엔
//      없어서 horizon 첫 스텝으로 근사함 - 오차 미미할 것으로 예상되나 확인 필요)
//   2) IMU linear_acceleration.x 채워짐 확인 완료 (정지시 x≈0/z≈9.81, 가속시 x 증가).
//      축 정렬 양호(x=전진), 중력은 z에만 실림 -> 별도 중력보정 없이 x 그대로 ax로 사용.
//   3) CtrlCmd 필드: front_steer[rad], rear_steer[rad] 확정 완료
//   4) 속도 vx: 경기토픽 velocity.x(차체좌표 종방향) 직접 사용 확정
// ============================================================================

#include <ros/ros.h>
#include <sensor_msgs/Imu.h>
#include <morai_msgs/EgoVehicleStatus.h>
#include <morai_msgs/CtrlCmd.h>
#include <autonomous_driving/LocalizationState.h>

#include <OsqpEigen/OsqpEigen.h>
#include <Eigen/Dense>
#include <unsupported/Eigen/MatrixFunctions>

#include <vector>
#include <algorithm>
#include <cmath>
#include <memory>

// ============================================================================
// 1) 횡방향 MPC - 4상태 Dynamic Bicycle Model (Rajamani 표준형)
//    (localization_node 분리 이전과 완전히 동일 - 손 안 댐)
// ============================================================================

class LateralMPC {
public:
    struct Params {
        int Np = 15;
        double dt = 0.05;
        double Lf = 1.699, Lr = 1.301;
        double m = 1905.0, Izz = 2200.0;
        // Cf: 문서 스펙은 15,000이나 실측 거동상 그 값이면 과조향 진동 발생.
        // 시뮬 실효 그립에 맞춰 50,000 사용(실차 검증으로 확정된 값). Cr은 확정 120,000.
        // Izz: hyundai_ioniq5.vehicle(Unity AssetBundle) inertiaTensor.y 원본값 2,200 확정.
        // (m_Mass=1905.0이 우리 기존값과 정확히 일치해 원본 파일 검증됨. Unity는 Y축이
        //  수직이라 요 관성모멘트 = inertiaTensor.y. 이전 재측정치 3,000보다 신뢰도 높음)
        double Cf = 50000.0, Cr = 120000.0;
        double q_ey = 8.0, q_eydot = 1.0, q_epsi = 4.0, q_epsidot = 1.0;
        double r_delta = 2.0;
        double r_ddelta_straight = 50.0;
        double r_ddelta_corner = 15.0;
        double kappa_low_thresh = 0.005;
        double kappa_high_thresh = 0.025;
        double delta_max = 0.698;
        double ddelta_max = 0.10;
    };

    explicit LateralMPC(const Params& p) : params_(p) {}
    const Params& params() const { return params_; }
    void setParams(const Params& p) { params_ = p; }

    // 연속시간 dynamic bicycle 모델(Rajamani) -> 정확 이산화(A, B, Bd2) 반환.
    // MPC solve와 LateralObserver가 "완전히 동일한 모델"을 써야 관측기 예측이 MPC와
    // 일관되므로, 이산화 로직을 여기 static으로 두고 양쪽이 공유함.
    // Bd2는 곡률 외란항(psi_dot_des = vx*kappa)에 곱해지는 입력.
    static void discretize(const Params& p, double vx,
                            Eigen::Matrix4d& A, Eigen::Vector4d& B, Eigen::Vector4d& Bd2) {
        vx = std::max(vx, 1.0);
        double Cf = p.Cf, Cr = p.Cr, Lf = p.Lf, Lr = p.Lr;
        double m = p.m, Izz = p.Izz;
        double a22 = -(2*Cf+2*Cr)/(m*vx);
        double a23 = (2*Cf+2*Cr)/m;
        double a24 = (-2*Cf*Lf+2*Cr*Lr)/(m*vx);
        double a42 = -(2*Cf*Lf-2*Cr*Lr)/(Izz*vx);
        double a43 = (2*Cf*Lf-2*Cr*Lr)/Izz;
        double a44 = -(2*Cf*Lf*Lf+2*Cr*Lr*Lr)/(Izz*vx);

        Eigen::Matrix4d Ac;
        Ac << 0, 1,   0, 0,
              0, a22, a23, a24,
              0, 0,   0, 1,
              0, a42, a43, a44;
        Eigen::Vector4d Bc(0, 2*Cf/m, 0, 2*Cf*Lf/Izz);
        Eigen::Vector4d b2(0, -(2*Cf*Lf-2*Cr*Lr)/(m*vx) - vx, 0, -(2*Cf*Lf*Lf+2*Cr*Lr*Lr)/(Izz*vx));

        Eigen::MatrixXd Maug = Eigen::MatrixXd::Zero(6, 6);
        Maug.block<4,4>(0,0) = Ac;
        Maug.block<4,1>(0,4) = Bc;
        Maug.block<4,1>(0,5) = b2;
        Eigen::MatrixXd Mexp = (p.dt * Maug).exp();
        A = Mexp.block<4,4>(0,0);
        B = Mexp.block<4,1>(0,4);
        Bd2 = Mexp.block<4,1>(0,5);
    }

    bool solve(const Eigen::Vector4d& e0, double vx,
               const std::vector<double>& kappa_ref,
               double prev_delta, double& delta_out) {
        const int N = params_.Np;
        constexpr int NX = 4, NU = 1;
        if (static_cast<int>(kappa_ref.size()) < N) return false;
        vx = std::max(vx, 1.0);

        // MPC와 관측기가 공유하는 이산 모델 (위 static 헬퍼)
        Eigen::Matrix4d A;
        Eigen::Vector4d B, Bd2;
        discretize(params_, vx, A, B, Bd2);

        const int n_state = N * NX;
        const int n_input = N * NU;
        const int n = n_state + n_input;

        std::vector<Eigen::Triplet<double>> pTriplets;
        double qdiag[NX] = {params_.q_ey, params_.q_eydot, params_.q_epsi, params_.q_epsidot};
        for (int k = 0; k < N; ++k)
            for (int j = 0; j < NX; ++j)
                pTriplets.emplace_back(k*NX+j, k*NX+j, 2.0*qdiag[j]);

        for (int k = 0; k < N; ++k) {
            int idx = n_state + k*NU;
            pTriplets.emplace_back(idx, idx, 2.0*params_.r_delta);
        }
        for (int k = 0; k < N; ++k) {
            int idx_k = n_state + k*NU;
            double t = std::clamp((std::abs(kappa_ref[k]) - params_.kappa_low_thresh) /
                                   (params_.kappa_high_thresh - params_.kappa_low_thresh), 0.0, 1.0);
            double r = params_.r_ddelta_straight * (1.0 - t) + params_.r_ddelta_corner * t;
            pTriplets.emplace_back(idx_k, idx_k, 2.0*r);
            if (k > 0) {
                int idx_km1 = n_state + (k-1)*NU;
                pTriplets.emplace_back(idx_km1, idx_km1, 2.0*r);
                pTriplets.emplace_back(idx_k, idx_km1, -2.0*r);
                pTriplets.emplace_back(idx_km1, idx_k, -2.0*r);
            }
        }
        Eigen::SparseMatrix<double> hessian(n, n);
        hessian.setFromTriplets(pTriplets.begin(), pTriplets.end());

        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(n);
        double t0 = std::clamp((std::abs(kappa_ref[0]) - params_.kappa_low_thresh) /
                                (params_.kappa_high_thresh - params_.kappa_low_thresh), 0.0, 1.0);
        double r0 = params_.r_ddelta_straight * (1.0 - t0) + params_.r_ddelta_corner * t0;
        gradient(n_state) = -2.0 * r0 * prev_delta;

        const int n_eq = n_state;
        const int n_ineq_box = n_input;
        const int n_ineq_rate = n_input;
        const int m_rows = n_eq + n_ineq_box + n_ineq_rate;

        std::vector<Eigen::Triplet<double>> aTriplets;
        Eigen::VectorXd lower(m_rows), upper(m_rows);

        int row = 0;
        for (int k = 0; k < N; ++k) {
            for (int j = 0; j < NX; ++j)
                aTriplets.emplace_back(row+j, k*NX+j, 1.0);
            if (k > 0) {
                int prevb = (k-1)*NX;
                for (int r = 0; r < NX; ++r)
                    for (int c = 0; c < NX; ++c)
                        if (A(r,c) != 0.0)
                            aTriplets.emplace_back(row+r, prevb+c, -A(r,c));
            }
            int uidx = n_state + k*NU;
            for (int r = 0; r < NX; ++r) aTriplets.emplace_back(row+r, uidx, -B(r));

            double psi_dot_des = vx * kappa_ref[k];
            Eigen::Vector4d d_k = Bd2 * psi_dot_des;
            Eigen::Vector4d rhs = d_k;
            if (k == 0) rhs += A * e0;
            for (int r = 0; r < NX; ++r) { lower(row+r) = rhs(r); upper(row+r) = rhs(r); }
            row += NX;
        }

        for (int k = 0; k < N; ++k) {
            int uidx = n_state + k*NU;
            aTriplets.emplace_back(row, uidx, 1.0);
            lower(row) = -params_.delta_max; upper(row) = params_.delta_max;
            ++row;
        }
        for (int k = 0; k < N; ++k) {
            int uidx = n_state + k*NU;
            if (k == 0) {
                aTriplets.emplace_back(row, uidx, 1.0);
                lower(row) = prev_delta - params_.ddelta_max;
                upper(row) = prev_delta + params_.ddelta_max;
            } else {
                int uidx_prev = n_state + (k-1)*NU;
                aTriplets.emplace_back(row, uidx, 1.0);
                aTriplets.emplace_back(row, uidx_prev, -1.0);
                lower(row) = -params_.ddelta_max; upper(row) = params_.ddelta_max;
            }
            ++row;
        }

        Eigen::SparseMatrix<double> linearMatrix(m_rows, n);
        linearMatrix.setFromTriplets(aTriplets.begin(), aTriplets.end());

        OsqpEigen::Solver solver;
        solver.settings()->setWarmStart(false);
        solver.settings()->setVerbosity(false);
        solver.data()->setNumberOfVariables(n);
        solver.data()->setNumberOfConstraints(m_rows);
        if (!solver.data()->setHessianMatrix(hessian)) return false;
        if (!solver.data()->setGradient(gradient)) return false;
        if (!solver.data()->setLinearConstraintsMatrix(linearMatrix)) return false;
        if (!solver.data()->setLowerBound(lower)) return false;
        if (!solver.data()->setUpperBound(upper)) return false;
        if (!solver.initSolver()) return false;
        if (solver.solveProblem() != OsqpEigen::ErrorExitFlag::NoError) return false;

        Eigen::VectorXd sol = solver.getSolution();
        delta_out = sol(n_state);
        return true;
    }

private:
    Params params_;
};

// ============================================================================
// 1-b) 횡방향 상태 관측기 (Luenberger observer)
//   GPS 미분 기반 vy는 노이즈가 커서 e_y_dot에 그대로 넣으면 조향이 진동함.
//   대신 "깨끗하게 측정되는 3개"(e_y=위치, e_psi=헤딩, e_psi_dot=IMU요레이트-곡률)로
//   관측기를 돌려서, 노이즈원인 e_y_dot(vy 항)을 dynamic bicycle 모델로 역추정한다.
//   MPC와 완전히 동일한 이산 모델(LateralMPC::discretize)을 써서 예측하므로 일관성 보장.
//
//   측정행렬 C: y = [e_y, e_psi, e_psi_dot] = C x,  x=[e_y, e_y_dot, e_psi, e_psi_dot]
//     C = [1 0 0 0;
//          0 0 1 0;
//          0 0 0 1]
//   관측기 게인 L(4x3)은 극점배치 대신, "측정 3개는 강하게 신뢰(빠르게 보정),
//   추정만 하는 e_y_dot은 모델을 믿고 천천히"라는 직관으로 대각 위주 게인을 파라미터화.
//   (steady-state Kalman을 매번 풀지 않고, 튜닝 가능한 고정 게인으로 경량화)
// ============================================================================
class LateralObserver {
public:
    struct Params {
        // 측정 채널별 보정 강도 (0~1, 1이면 측정을 거의 그대로 신뢰).
        // e_y, e_psi, e_psi_dot은 깨끗하므로 높게. 이 값들이 관측기 극점 속도를 결정.
        double k_ey = 0.6;       // e_y 측정 신뢰도
        double k_epsi = 0.6;     // e_psi 측정 신뢰도
        double k_epsidot = 0.5;  // e_psi_dot(IMU) 측정 신뢰도
        // 측정에서 e_y_dot으로 흘려주는 교차보정(위치오차 변화로 속도추정 미세보정).
        // 크면 노이즈 유입, 0이면 순수 모델예측만. 작게 시작.
        double k_ey_to_eydot = 0.15;
    };

    explicit LateralObserver(const LateralMPC::Params& model, const Params& obs)
        : model_(model), obs_(obs) {}

    void setModelParams(const LateralMPC::Params& m) { model_ = m; }
    void reset() { initialized_ = false; x_.setZero(); }

    // 매 제어스텝 호출. 깨끗한 측정 3개 + 직전 조향/곡률로 상태 추정.
    // 반환: 정제된 4상태 e0 = [e_y, e_y_dot, e_psi, e_psi_dot]
    Eigen::Vector4d update(double vx, double prev_delta, double kappa_here,
                            double meas_ey, double meas_epsi, double meas_epsidot) {
        if (!initialized_) {
            // 첫 스텝: 측정으로 초기화 (e_y_dot만 0으로 시작 - 곧 모델이 채움)
            x_ << meas_ey, 0.0, meas_epsi, meas_epsidot;
            initialized_ = true;
            return x_;
        }

        Eigen::Matrix4d A;
        Eigen::Vector4d B, Bd2;
        LateralMPC::discretize(model_, vx, A, B, Bd2);

        // ---- 예측 ----
        double psi_dot_des = vx * kappa_here;
        Eigen::Vector4d x_pred = A * x_ + B * prev_delta + Bd2 * psi_dot_des;

        // ---- 보정 (측정 3개: e_y, e_psi, e_psi_dot) ----
        double innov_ey     = meas_ey     - x_pred(0);
        double innov_epsi   = meas_epsi   - x_pred(2);
        double innov_epsidot= meas_epsidot- x_pred(3);

        Eigen::Vector4d x_est = x_pred;
        x_est(0) += obs_.k_ey * innov_ey;                 // e_y 보정
        x_est(1) += obs_.k_ey_to_eydot * innov_ey;        // e_y 오차로 e_y_dot 미세보정
        x_est(2) += obs_.k_epsi * innov_epsi;             // e_psi 보정
        x_est(3) += obs_.k_epsidot * innov_epsidot;       // e_psi_dot 보정
        // x_est(1)=e_y_dot은 직접 측정 없이 모델예측 + 위 교차보정으로만 추정 → vy 노이즈 없음

        x_ = x_est;
        return x_;
    }

private:
    LateralMPC::Params model_;
    Params obs_;
    Eigen::Vector4d x_ = Eigen::Vector4d::Zero();
    bool initialized_ = false;
};

// ============================================================================
// 2) 종방향 상태 추정 - 로컬라이제이션과 완전 독립.
//    /ego_status 속도값 + IMU 실측가속도만 사용.
// ============================================================================

class LongitudinalStateEstimator {
public:
    void updateSpeed(double v_mps) { vx_ = v_mps; has_speed_ = true; }

    void updateImuAccel(double ax_raw) {
        ax_ = accel_filter_alpha_ * ax_raw + (1.0 - accel_filter_alpha_) * ax_;
        has_accel_ = true;
    }

    double vx() const { return vx_; }
    double ax() const { return ax_; }
    bool ready() const { return has_speed_ && has_accel_; }

    void setAccelFilterAlpha(double a) { accel_filter_alpha_ = a; }

private:
    double vx_ = 0.0, ax_ = 0.0;
    double accel_filter_alpha_ = 0.5;
    bool has_speed_ = false, has_accel_ = false;
};

// ============================================================================
// 3) 종방향 제어 - Cascade(외부 속도 PID + feedforward) + IMU 실측 기반 휠락 가드
// ============================================================================

class LongitudinalController {
public:
    struct Params {
        double kp = 0.8, ki = 0.05, kd = 0.05, dt = 0.05;
        double max_accel = 3.5, max_decel = 9.0, integral_limit = 5.0;

        // 휠락 의심 가드 (바퀴속도 없이 IMU 실측 가속도로 근사)
        double lock_ratio_thresh = 0.6;
        double lock_brake_gate = 0.5;
        double cap_decay = 0.15;
        double cap_recover_rate = 0.01;

        double max_pedal_rate = 0.15;  // 스텝당 페달 최대 변화량 (기존 유지)
    };

    explicit LongitudinalController(const Params& p) : params_(p) {}
    const Params& params() const { return params_; }

    double updateSpeedLoop(double target_v, double vx) {
        double error = target_v - vx;
        double derivative = (error - prev_error_) / params_.dt;
        double tentative = params_.kp*error + params_.ki*integral_ + params_.kd*derivative;
        bool sat_high = tentative > params_.max_accel;
        bool sat_low = tentative < -params_.max_decel;
        bool worsening = (sat_high && error > 0) || (sat_low && error < 0);
        if (!worsening) {
            integral_ += error * params_.dt;
            integral_ = std::clamp(integral_, -params_.integral_limit, params_.integral_limit);
        }
        double out = params_.kp*error + params_.ki*integral_ + params_.kd*derivative;
        out = std::clamp(out, -params_.max_decel, params_.max_accel);
        prev_error_ = error;
        return out;
    }

    void computePedal(double desired_accel, double ax_measured,
                       double& accel_out, double& brake_out) {
        if (desired_accel >= 0.0) {
            accel_out = std::clamp(desired_accel / params_.max_accel, 0.0, 1.0);
            brake_out = 0.0;
            brake_cap_ = std::min(1.0, brake_cap_ + params_.cap_recover_rate);
        } else {
            double desired_brake = std::clamp(-desired_accel / params_.max_decel, 0.0, 1.0);
            if (desired_brake > params_.lock_brake_gate) {
                double expected_ax = -desired_brake * params_.max_decel;
                bool underperforming =
                    std::abs(ax_measured) < std::abs(expected_ax) * params_.lock_ratio_thresh;
                if (underperforming) {
                    brake_cap_ = std::max(0.3, brake_cap_ - params_.cap_decay);
                } else {
                    brake_cap_ = std::min(1.0, brake_cap_ + params_.cap_recover_rate);
                }
            } else {
                brake_cap_ = std::min(1.0, brake_cap_ + params_.cap_recover_rate);
            }
            accel_out = 0.0;
            brake_out = std::min(desired_brake, brake_cap_);
        }

        // 페달 변화율 제한 (기존 max_pedal_rate_ 그대로 유지)
        accel_out = std::clamp(accel_out, prev_accel_ - params_.max_pedal_rate, prev_accel_ + params_.max_pedal_rate);
        brake_out = std::clamp(brake_out, prev_brake_ - params_.max_pedal_rate, prev_brake_ + params_.max_pedal_rate);
        accel_out = std::clamp(accel_out, 0.0, 1.0);
        brake_out = std::clamp(brake_out, 0.0, 1.0);
        prev_accel_ = accel_out;
        prev_brake_ = brake_out;
    }

private:
    Params params_;
    double integral_ = 0.0, prev_error_ = 0.0;
    double brake_cap_ = 1.0;
    double prev_accel_ = 0.0, prev_brake_ = 0.0;
};

// ============================================================================
// 4) ROS 노드
// ============================================================================

class VehicleControlNode {
public:
    VehicleControlNode(ros::NodeHandle& nh, ros::NodeHandle& pnh) {
        pnh.param("control_rate_hz", control_rate_hz_, 20.0);

        LateralMPC::Params p;
        pnh.param("mpc/Np", p.Np, p.Np);
        pnh.param("mpc/dt", p.dt, 1.0 / control_rate_hz_);
        pnh.param("mpc/Lf", p.Lf, p.Lf);
        pnh.param("mpc/Lr", p.Lr, p.Lr);
        pnh.param("mpc/m", p.m, p.m);
        pnh.param("mpc/Izz", p.Izz, p.Izz);
        pnh.param("mpc/Cf", p.Cf, p.Cf);
        pnh.param("mpc/Cr", p.Cr, p.Cr);
        pnh.param("mpc/q_ey", p.q_ey, p.q_ey);
        pnh.param("mpc/q_eydot", p.q_eydot, p.q_eydot);
        pnh.param("mpc/q_epsi", p.q_epsi, p.q_epsi);
        pnh.param("mpc/q_epsidot", p.q_epsidot, p.q_epsidot);
        pnh.param("mpc/r_delta", p.r_delta, p.r_delta);
        pnh.param("mpc/r_ddelta_straight", p.r_ddelta_straight, p.r_ddelta_straight);
        pnh.param("mpc/r_ddelta_corner", p.r_ddelta_corner, p.r_ddelta_corner);
        pnh.param("mpc/kappa_low_thresh", p.kappa_low_thresh, p.kappa_low_thresh);
        pnh.param("mpc/kappa_high_thresh", p.kappa_high_thresh, p.kappa_high_thresh);
        pnh.param("mpc/delta_max", p.delta_max, p.delta_max);
        pnh.param("mpc/ddelta_max", p.ddelta_max, p.ddelta_max);
        mpc_ = std::make_unique<LateralMPC>(p);

        // 횡방향 관측기: MPC와 동일한 모델 파라미터 p를 공유(같은 dynamic bicycle).
        LateralObserver::Params op;
        pnh.param("observer/k_ey", op.k_ey, op.k_ey);
        pnh.param("observer/k_epsi", op.k_epsi, op.k_epsi);
        pnh.param("observer/k_epsidot", op.k_epsidot, op.k_epsidot);
        pnh.param("observer/k_ey_to_eydot", op.k_ey_to_eydot, op.k_ey_to_eydot);
        observer_ = std::make_unique<LateralObserver>(p, op);

        LongitudinalController::Params lp;
        pnh.param("long_ctrl/kp", lp.kp, lp.kp);
        pnh.param("long_ctrl/ki", lp.ki, lp.ki);
        pnh.param("long_ctrl/kd", lp.kd, lp.kd);
        lp.dt = 1.0 / control_rate_hz_;
        pnh.param("long_ctrl/max_accel", lp.max_accel, lp.max_accel);
        pnh.param("long_ctrl/max_decel", lp.max_decel, lp.max_decel);
        pnh.param("long_ctrl/integral_limit", lp.integral_limit, lp.integral_limit);
        pnh.param("long_ctrl/lock_ratio_thresh", lp.lock_ratio_thresh, lp.lock_ratio_thresh);
        pnh.param("long_ctrl/lock_brake_gate", lp.lock_brake_gate, lp.lock_brake_gate);
        pnh.param("long_ctrl/cap_decay", lp.cap_decay, lp.cap_decay);
        pnh.param("long_ctrl/cap_recover_rate", lp.cap_recover_rate, lp.cap_recover_rate);
        pnh.param("long_ctrl/max_pedal_rate", lp.max_pedal_rate, lp.max_pedal_rate);
        long_ctrl_ = std::make_unique<LongitudinalController>(lp);

        double accel_filter_alpha = 0.5;
        pnh.param("long_ctrl/accel_filter_alpha", accel_filter_alpha, accel_filter_alpha);
        long_state_.setAccelFilterAlpha(accel_filter_alpha);

        loc_sub_ = nh.subscribe("/localization/state", 1,
                                 &VehicleControlNode::localizationCallback, this);
        ego_status_sub_ = nh.subscribe("/ego_status", 1,
                                        &VehicleControlNode::egoStatusCallback, this);
        imu_sub_ = nh.subscribe("/imu", 1, &VehicleControlNode::imuCallback, this);
        ctrl_pub_ = nh.advertise<morai_msgs::CtrlCmd>("/ctrl_cmd", 1);

        timer_ = nh.createTimer(ros::Duration(1.0 / control_rate_hz_),
                                 &VehicleControlNode::controlLoop, this);
    }

private:
    void localizationCallback(const autonomous_driving::LocalizationState::ConstPtr& msg) {
        loc_state_ = *msg;
        has_loc_ = true;
    }

    void egoStatusCallback(const morai_msgs::EgoVehicleStatus::ConstPtr& msg) {
        // 경기토픽 velocity는 차체좌표계(x=전진, y=0으로 확인됨)이며 단위는 km/h.
        // 내부 제어는 전부 m/s 기준(target_v도 kph/3.6로 만듦)이므로 여기서 /3.6 변환.
        // hypot을 쓰면 항상 양수가 되어 후진(velocity.x<0) 시 부호를 잃으므로 사용 안 함.
        long_state_.updateSpeed(msg->velocity.x / 3.6);  // km/h -> m/s
    }

    void imuCallback(const sensor_msgs::Imu::ConstPtr& msg) {
        // linear_acceleration.x = 차체기준 종방향 가속도. 실측 확인 완료
        // (정지시 x≈0/z≈9.81로 축 정렬 양호, 가속시 x 증가 확인). 중력은 z에만 실려서
        // x엔 안 섞이므로 별도 중력보정 없이 그대로 사용.
        long_state_.updateImuAccel(msg->linear_acceleration.x);
        // 요레이트(r)도 여기서 직접 받음(localization 경유 안 함). 관측기 e_psi_dot 보정용.
        // 정지시 z≈0, 회전시 z가 회전방향대로 변함을 실측 확인 -> z축=요레이트 검증됨.
        imu_yaw_rate_ = msg->angular_velocity.z;
        has_imu_ = true;
    }

    void controlLoop(const ros::TimerEvent&) {
        if (!has_loc_ || !loc_state_.path_ok || !long_state_.ready() || !has_imu_) return;

        double vx = std::max(long_state_.vx(), 1.0);

        // ---- 횡방향: 관측기로 상태 정제 후 MPC ----
        // CONFIRM: kappa_here를 kappa_ref[0](horizon 첫 스텝)으로 근사 (원래는 waypoint의
        // 정확한 현재 인덱스 곡률이었음 - localization_node 분리로 그 값 대신 근사치 사용)
        double kappa_here = loc_state_.kappa_ref.empty() ? 0.0 : loc_state_.kappa_ref[0];

        // 관측기에 넣을 "깨끗한 측정 3개":
        //   e_y, e_psi : localization(위치/헤딩 기반, 미분 안 해서 상대적으로 깨끗)
        //   e_psi_dot  : IMU 요레이트 직접 - 곡률에 의한 목표 요레이트 = 실제 경로대비 헤딩변화율
        // 노이즈 큰 vy(GPS 미분)는 측정에서 완전히 제외 -> 관측기가 e_y_dot을 모델로 추정.
        double meas_epsidot = imu_yaw_rate_ - vx * kappa_here;
        Eigen::Vector4d e0 = observer_->update(vx, prev_delta_, kappa_here,
                                                loc_state_.e_y, loc_state_.e_psi, meas_epsidot);

        std::vector<double> kappa_ref(loc_state_.kappa_ref.begin(), loc_state_.kappa_ref.end());

        double delta_cmd = 0.0;
        bool ok = mpc_->solve(e0, vx, kappa_ref, prev_delta_, delta_cmd);
        if (!ok) {
            ROS_WARN_THROTTLE(1.0, "[vehicle_control] MPC 풀이 실패, 직전 조향각 유지");
            delta_cmd = prev_delta_;
        }
        prev_delta_ = delta_cmd;

        // ---- 종방향: feedforward + PID 외부루프 + IMU 실측기반 휠락 가드 내부루프 ----
        double target_v = loc_state_.target_v;
        double feedforward_accel = loc_state_.planned_accel;
        double pid_trim = long_ctrl_->updateSpeedLoop(target_v, vx);
        double ff = (target_v < vx) ? feedforward_accel : 0.0;
        double desired_accel = ff + pid_trim;

        double accel = 0.0, brake = 0.0;
        long_ctrl_->computePedal(desired_accel, long_state_.ax(), accel, brake);

        ROS_INFO_THROTTLE(0.5,
            "[vehicle_control] e_y=%.2f e_psi=%.2f vx=%.2f eydot_est=%.2f r=%.2f delta=%.2f "
            "target_v=%.2f ax_meas=%.2f ff_accel=%.2f accel=%.2f brake=%.2f",
            loc_state_.e_y, loc_state_.e_psi, vx, e0(1), imu_yaw_rate_, delta_cmd, target_v,
            long_state_.ax(), ff, accel, brake);

        morai_msgs::CtrlCmd cmd;
        cmd.longlCmdType = 1;
        cmd.accel = accel;
        cmd.brake = brake;
        cmd.front_steer = delta_cmd;
        cmd.rear_steer = 0.0;
        ctrl_pub_.publish(cmd);
    }

    std::unique_ptr<LateralMPC> mpc_;
    std::unique_ptr<LateralObserver> observer_;
    std::unique_ptr<LongitudinalController> long_ctrl_;
    LongitudinalStateEstimator long_state_;

    autonomous_driving::LocalizationState loc_state_;
    bool has_loc_ = false;
    bool has_imu_ = false;
    double prev_delta_ = 0.0;
    double imu_yaw_rate_ = 0.0;  // IMU angular_velocity.z 직접 (관측기 e_psi_dot 보정용)

    double control_rate_hz_ = 20.0;

    ros::Subscriber loc_sub_;
    ros::Subscriber ego_status_sub_;
    ros::Subscriber imu_sub_;
    ros::Publisher ctrl_pub_;
    ros::Timer timer_;
};

int main(int argc, char** argv) {
    ros::init(argc, argv, "vehicle_control");
    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");
    VehicleControlNode node(nh, pnh);
    ros::spin();
    return 0;
}
