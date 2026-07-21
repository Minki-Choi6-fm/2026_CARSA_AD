// ============================================================================
// vehicle_control.cpp
//   경로 로딩(원피팅 곡률+이중window 속도프로파일+감속역산) + 4상태 Dynamic Bicycle
//   Model MPC(Rajamani 표준형) + 종방향 PID + ROS1 노드 로직, 전부 한 파일에.
//   MATLAB tune_lateral_mpc.m과 완전히 동일한 수식으로 맞춰서 포팅했습니다.
//
// !!! 통합 전 확인 상태 !!!
//   1) 위치: /gps(morai_msgs/GPSMessage) 위경도 -> waypoint_recorder_node와 동일한
//      origin_file 기준 로컬좌표 변환
//   2) 헤딩: /imu(sensor_msgs/Imu) orientation 쿼터니언 -> yaw
//   3) CONFIRM (새로 추가된 신호): 요레이트(r)는 /imu의 angular_velocity.z를 그대로 씀.
//      IMU가 차량 좌표계와 정렬되어 z축이 곧 요레이트라는 가정 - 실제로 그런지 확인 필요.
//   4) CONFIRM (새로 추가된 신호): 차체기준 횡속도(vy)는 GPS 연속 두 샘플의 이동벡터를
//      헤딩으로 좌표변환해서 추정 (미분 기반이라 노이즈 있음, EKF로 교체 예정)
//   5) CtrlCmd 필드: front_steer[rad], rear_steer[rad] 확정 완료
// ============================================================================

#include <ros/ros.h>
#include <morai_msgs/GPSMessage.h>
#include <sensor_msgs/Imu.h>
#include <morai_msgs/CtrlCmd.h>

#include <OsqpEigen/OsqpEigen.h>
#include <Eigen/Dense>
#include <unsupported/Eigen/MatrixFunctions>  // matrix exponential (.exp()) - 정확한 이산화용

#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <cmath>
#include <limits>
#include <algorithm>
#include <memory>

// ============================================================================
// 0) GPS 원점 로드 + 위경도->로컬좌표 변환 (waypoint_recorder_node.cpp와 동일 로직)
// ============================================================================

struct GpsOrigin {
    double lat0 = 0.0, lon0 = 0.0, alt0 = 0.0;
    bool valid = false;
};

bool loadOrigin(const std::string& path, GpsOrigin& origin) {
    std::ifstream f(path);
    if (!f.is_open()) return false;
    f >> origin.lat0 >> origin.lon0 >> origin.alt0;
    origin.valid = !f.fail();
    return origin.valid;
}

void latlonToLocal(double lat, double lon, double alt, const GpsOrigin& origin,
                    double& x, double& y, double& z) {
    constexpr double kEarthRadius = 6378137.0;
    double lat0_rad = origin.lat0 * M_PI / 180.0;
    double lat_rad = lat * M_PI / 180.0;
    double lon_rad = lon * M_PI / 180.0;
    double lon0_rad = origin.lon0 * M_PI / 180.0;
    x = (lon_rad - lon0_rad) * std::cos(lat0_rad) * kEarthRadius;
    y = (lat_rad - lat0_rad) * kEarthRadius;
    z = alt - origin.alt0;
}

// ============================================================================
// 1) 경로(waypoint) 로딩 - 원피팅 곡률, 이중window+역산 속도프로파일
// ============================================================================

struct PathPoint {
    double x = 0.0;
    double y = 0.0;
    double s = 0.0;      // 누적 arc length [m]
    double yaw = 0.0;    // 경로 접선 방향 [rad]
    double kappa = 0.0;  // 곡률 [1/m] (좌회전 +), 원피팅으로 계산
};

class WaypointPath {
public:
    bool load(const std::string& csv_path, int kappa_fit_window = 15) {
        std::ifstream file(csv_path);
        if (!file.is_open()) return false;

        std::vector<Eigen::Vector2d> raw;
        std::string line;
        bool first_line = true;
        while (std::getline(file, line)) {
            if (first_line) { first_line = false; continue; }
            if (line.empty()) continue;
            std::stringstream ss(line);
            std::string xs, ys, zs;
            std::getline(ss, xs, ',');
            std::getline(ss, ys, ',');
            std::getline(ss, zs, ',');
            if (xs.empty() || ys.empty()) continue;
            try {
                raw.emplace_back(std::stod(xs), std::stod(ys));
            } catch (const std::exception&) {
                continue;
            }
        }
        if (raw.size() < 3) return false;
        build(raw, kappa_fit_window);
        return true;
    }

    size_t size() const { return points_.size(); }
    const PathPoint& at(size_t i) const { return points_[i]; }
    bool empty() const { return points_.empty(); }

    void setLoop(bool loop) { loop_ = loop; }
    bool loop() const { return loop_; }

    int findNearestIndex(double ego_x, double ego_y, int hint_index = -1) const {
        int n = static_cast<int>(points_.size());
        if (hint_index < 0 || n == 0) {
            // 최초 1회: 전체 탐색
            int best = 0;
            double best_d2 = std::numeric_limits<double>::max();
            for (int i = 0; i < n; ++i) {
                double dx = points_[i].x - ego_x, dy = points_[i].y - ego_y;
                double d2 = dx*dx + dy*dy;
                if (d2 < best_d2) { best_d2 = d2; best = i; }
            }
            return best;
        }

        int best = hint_index;
        double best_d2 = std::numeric_limits<double>::max();
        if (loop_) {
            // 루프 모드: hint 주변을 모듈로 연산으로 감아서 탐색 (배열 끝->처음 자연스럽게 연결)
            for (int off = -50; off <= 200; ++off) {
                int i = ((hint_index + off) % n + n) % n;
                double dx = points_[i].x - ego_x, dy = points_[i].y - ego_y;
                double d2 = dx*dx + dy*dy;
                if (d2 < best_d2) { best_d2 = d2; best = i; }
            }
        } else {
            int start = std::max(0, hint_index - 50);
            int end = std::min(n - 1, hint_index + 200);
            for (int i = start; i <= end; ++i) {
                double dx = points_[i].x - ego_x, dy = points_[i].y - ego_y;
                double d2 = dx*dx + dy*dy;
                if (d2 < best_d2) { best_d2 = d2; best = i; }
            }
        }
        return best;
    }

    void computeErrors(double ego_x, double ego_y, double ego_yaw,
                        int nearest_idx, double& e_y, double& e_psi) const {
        const PathPoint& p = points_[nearest_idx];
        double dx = ego_x - p.x;
        double dy = ego_y - p.y;
        e_y = -std::sin(p.yaw) * dx + std::cos(p.yaw) * dy;
        e_psi = normalizeAngle(ego_yaw - p.yaw);
    }

    std::vector<double> curvatureHorizon(int nearest_idx, double v, double dt, int Np) const {
        std::vector<double> kappa(Np, 0.0);
        int n = static_cast<int>(points_.size());
        double ds_step = std::max(v, 0.5) * dt;

        if (!loop_) {
            double s0 = points_[nearest_idx].s;
            int idx = nearest_idx;
            for (int k = 0; k < Np; ++k) {
                double target_s = s0 + ds_step * (k + 1);
                while (idx < n - 1 && points_[idx].s < target_s) ++idx;
                kappa[k] = points_[idx].kappa;
            }
            return kappa;
        }

        // 루프 모드: 전역 s(누적거리)가 아니라, 배열 끝->처음을 감안한 "인접점 간 거리"를
        // 직접 누적하며 진행 (전역 s는 배열 끝에서 끊겨있어서 그대로 못 씀)
        int idx = nearest_idx;
        double accumulated = 0.0;
        for (int k = 0; k < Np; ++k) {
            double target_extra = ds_step * (k + 1);
            int guard = 0;
            while (accumulated < target_extra && guard < n) {
                int next = (idx + 1) % n;
                accumulated += std::hypot(points_[next].x - points_[idx].x,
                                           points_[next].y - points_[idx].y);
                idx = next;
                ++guard;
            }
            kappa[k] = points_[idx].kappa;
        }
        return kappa;
    }

    // 속도 프로파일 사전계산: 큰window+작은window 이중 원피팅(변곡점 안전) +
    // 감속역산(backward pass) + 가속순산(forward pass)
    // (MATLAB tune_lateral_mpc.m과 완전히 동일한 로직)
    void computeVelocityProfile(double max_velocity, double road_friction,
                                 int window_big, int window_small,
                                 double max_accel, double max_decel) {
        int n = static_cast<int>(points_.size());
        velocity_profile_.assign(n, max_velocity);
        if (n <= 2 * window_big) return;

        constexpr double kGravity = 9.8;
        for (int i = window_big; i < n - window_big; ++i) {
            double v_big = circleFitSpeed(i, window_big, max_velocity, road_friction, kGravity);

            int small = std::min(window_small, i);
            small = std::min(small, n - 1 - i);
            double v_small = (small > 0)
                ? circleFitSpeed(i, small, max_velocity, road_friction, kGravity)
                : max_velocity;

            velocity_profile_[i] = std::min(v_big, v_small);
        }

        // 감속 가능성 역산 (Backward Pass): 경로 끝에서부터 거꾸로
        for (int i = n - 2; i >= 0; --i) {
            double ds_i = points_[i + 1].s - points_[i].s;
            double v_reachable = std::sqrt(velocity_profile_[i + 1] * velocity_profile_[i + 1]
                                            + 2.0 * max_decel * ds_i);
            velocity_profile_[i] = std::min(velocity_profile_[i], v_reachable);
        }
        // 가속 가능성 순산 (Forward Pass)
        for (int i = 1; i < n; ++i) {
            double ds_i = points_[i].s - points_[i - 1].s;
            double v_reachable = std::sqrt(velocity_profile_[i - 1] * velocity_profile_[i - 1]
                                            + 2.0 * max_accel * ds_i);
            velocity_profile_[i] = std::min(velocity_profile_[i], v_reachable);
        }

        // 지점별 "계획된 가속도" 미리 계산 (feedforward용)
        // a = (v[i+1]^2 - v[i-1]^2) / (2*ds) : backward/forward pass가 이미 v^2=v0^2+2ad로
        // 만든 프로파일이라, 이 공식으로 그 지점에서 "원래 계획했던 가속도"를 그대로 복원 가능.
        // PID가 오차를 느끼고 반응하기 전에, 이 값을 먼저 명령에 실어서 감속을 미리 시작하게 함.
        planned_accel_.assign(n, 0.0);
        for (int i = 1; i < n - 1; ++i) {
            double ds = points_[i + 1].s - points_[i - 1].s;
            if (ds > 1e-6) {
                planned_accel_[i] = (velocity_profile_[i + 1] * velocity_profile_[i + 1]
                                      - velocity_profile_[i - 1] * velocity_profile_[i - 1])
                                     / (2.0 * ds);
            }
        }
        if (n > 1) { planned_accel_[0] = planned_accel_[1]; planned_accel_[n-1] = planned_accel_[n-2]; }
    }

    double getPlannedAccel(int idx) const {
        if (planned_accel_.empty()) return 0.0;
        idx = std::clamp(idx, 0, static_cast<int>(planned_accel_.size()) - 1);
        return planned_accel_[idx];
    }

    double getTargetVelocity(int idx) const {
        if (velocity_profile_.empty()) return 0.0;
        idx = std::clamp(idx, 0, static_cast<int>(velocity_profile_.size()) - 1);
        return velocity_profile_[idx];
    }

private:
    std::vector<PathPoint> points_;
    std::vector<double> velocity_profile_;
    std::vector<double> planned_accel_;
    bool loop_ = false;  // true면 마지막 웨이포인트 도달 후 자동으로 첫 웨이포인트부터 다시 추종

    static double normalizeAngle(double a) {
        while (a > M_PI) a -= 2.0 * M_PI;
        while (a < -M_PI) a += 2.0 * M_PI;
        return a;
    }

    // window만큼 떨어진 3점(시작-중간-끝) 원피팅으로 반경(R) 추정 후 목표속도 계산
    double circleFitSpeed(int i, int window, double max_v, double mu, double g) const {
        const PathPoint& st = points_[i - window];
        const PathPoint& mid = points_[i];
        const PathPoint& ed = points_[i + window - 1 < static_cast<int>(points_.size())
                                       ? i + window - 1 : static_cast<int>(points_.size()) - 1];
        double dSt_x = st.x - mid.x, dSt_y = st.y - mid.y;
        double dEd_x = ed.x - mid.x, dEd_y = ed.y - mid.y;
        double Dcom = 2.0 * (dSt_x * dEd_y - dSt_y * dEd_x);
        double dSt2 = dSt_x * dSt_x + dSt_y * dSt_y;
        double dEd2 = dEd_x * dEd_x + dEd_y * dEd_y;
        double R;
        if (std::abs(Dcom) < 1e-9) {
            R = std::numeric_limits<double>::infinity();
        } else {
            double U1 = (dEd_y * dSt2 - dSt_y * dEd2) / Dcom;
            double U2 = (dSt_x * dEd2 - dEd_x * dSt2) / Dcom;
            R = std::sqrt(U1 * U1 + U2 * U2);
        }
        return std::min(std::sqrt(R * g * mu), max_v);
    }

    void build(const std::vector<Eigen::Vector2d>& raw, int kappa_fit_window) {
        size_t n = raw.size();
        points_.resize(n);

        double s = 0.0;
        for (size_t i = 0; i < n; ++i) {
            points_[i].x = raw[i].x();
            points_[i].y = raw[i].y();
            if (i > 0) s += (raw[i] - raw[i - 1]).norm();
            points_[i].s = s;
        }
        for (size_t i = 0; i < n; ++i) {
            size_t i0 = (i == 0) ? 0 : i - 1;
            size_t i1 = (i + 1 >= n) ? n - 1 : i + 1;
            double dx = raw[i1].x() - raw[i0].x();
            double dy = raw[i1].y() - raw[i0].y();
            points_[i].yaw = std::atan2(dy, dx);
        }

        // 곡률: 원피팅 방식 (3점 유한차분은 잡음에 너무 민감해서 폐기)
        int w = kappa_fit_window;
        int ni = static_cast<int>(n);
        if (ni > 2 * w) {
            for (int i = w; i < ni - w; ++i) {
                const auto& st = raw[i - w];
                const auto& mid = raw[i];
                const auto& ed = raw[i + w - 1];
                double dSt_x = st.x() - mid.x(), dSt_y = st.y() - mid.y();
                double dEd_x = ed.x() - mid.x(), dEd_y = ed.y() - mid.y();
                double Dcom = 2.0 * (dSt_x * dEd_y - dSt_y * dEd_x);
                double dSt2 = dSt_x * dSt_x + dSt_y * dSt_y;
                double dEd2 = dEd_x * dEd_x + dEd_y * dEd_y;
                double R;
                if (std::abs(Dcom) < 1e-9) {
                    R = std::numeric_limits<double>::infinity();
                } else {
                    double U1 = (dEd_y * dSt2 - dSt_y * dEd2) / Dcom;
                    double U2 = (dSt_x * dEd2 - dEd_x * dSt2) / Dcom;
                    R = std::sqrt(U1 * U1 + U2 * U2);
                }
                points_[i].kappa = (std::abs(Dcom) < 1e-9) ? 0.0
                                    : (Dcom > 0 ? 1.0 : -1.0) / std::max(R, 1e-6);
            }
            for (int i = 0; i < w; ++i) points_[i].kappa = points_[w].kappa;
            for (int i = ni - w; i < ni; ++i) points_[i].kappa = points_[ni - w - 1].kappa;
        }
    }
};

// ============================================================================
// 2) 횡방향 MPC - 4상태 Dynamic Bicycle Model (Rajamani 표준형)
//    상태 e = [e_y, e_y_dot, e_psi, e_psi_dot], 입력 u = delta
// ============================================================================

class LateralMPC {
public:
    struct Params {
        int Np = 15;
        double dt = 0.05;
        // 차량 물리 파라미터 (확정/실측 스펙)
        double Lf = 1.699, Lr = 1.301;
        double m = 1905.0, Izz = 10000.0;
        double Cf = 50000.0, Cr = 120000.0;
        // 가중치
        double q_ey = 8.0, q_eydot = 1.0, q_epsi = 4.0, q_epsidot = 1.0;
        double r_delta = 2.0;
        // r_ddelta를 horizon 전체에 고정값 하나로 주는 대신, 예측구간의 "각 스텝별" 곡률에
        // 맞춰 그 스텝만 다르게 적용 (직선 스텝은 부드럽게, 코너 스텝은 민첩하게).
        // 한 horizon 안에 직선/코너가 같이 걸쳐있어도 QP 하나로 정확히 반영됨.
        double r_ddelta_straight = 50.0;
        double r_ddelta_corner = 15.0;
        double kappa_low_thresh = 0.005;   // 이 이하 곡률 스텝은 완전히 "직선" 취급 (R≈200m)
        double kappa_high_thresh = 0.025;  // 이 이상 곡률 스텝은 완전히 "코너" 취급 (R≈40m)
        // 제약
        double delta_max = 0.698;
        double ddelta_max = 0.10;
    };

    explicit LateralMPC(const Params& p) : params_(p) {}
    const Params& params() const { return params_; }
    void setParams(const Params& p) { params_ = p; }  // gain scheduling용 - 매 스텝 r_ddelta 등 조정 가능

    bool solve(const Eigen::Vector4d& e0, double vx,
               const std::vector<double>& kappa_ref,
               double prev_delta, double& delta_out) {
        const int N = params_.Np;
        constexpr int NX = 4, NU = 1;
        if (static_cast<int>(kappa_ref.size()) < N) return false;
        vx = std::max(vx, 1.0);  // 1/vx 항 발산 방지 하한

        // ---- 연속시간 Dynamic Bicycle Model (Rajamani 표준형, 2*Cf/2*Cr) ----
        double Cf = params_.Cf, Cr = params_.Cr, Lf = params_.Lf, Lr = params_.Lr;
        double m = params_.m, Izz = params_.Izz;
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

        // ---- 정확한 이산화 (matrix exponential, augmented [Ac Bc b2] 6x6) ----
        Eigen::MatrixXd Maug = Eigen::MatrixXd::Zero(6, 6);
        Maug.block<4,4>(0,0) = Ac;
        Maug.block<4,1>(0,4) = Bc;
        Maug.block<4,1>(0,5) = b2;
        Eigen::MatrixXd Mexp = (params_.dt * Maug).exp();
        Eigen::Matrix4d A = Mexp.block<4,4>(0,0);
        Eigen::Vector4d B = Mexp.block<4,1>(0,4);
        Eigen::Vector4d Bd2 = Mexp.block<4,1>(0,5);

        const int n_state = N * NX;
        const int n_input = N * NU;
        const int n = n_state + n_input;

        // ---- Hessian ----
        std::vector<Eigen::Triplet<double>> pTriplets;
        double qdiag[NX] = {params_.q_ey, params_.q_eydot, params_.q_epsi, params_.q_epsidot};
        for (int k = 0; k < N; ++k) {
            for (int j = 0; j < NX; ++j) {
                pTriplets.emplace_back(k*NX+j, k*NX+j, 2.0*qdiag[j]);
            }
        }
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

        // ---- 등호 제약 (동역학) ----
        const int n_eq = n_state;
        const int n_ineq_box = n_input;
        const int n_ineq_rate = n_input;
        const int m_rows = n_eq + n_ineq_box + n_ineq_rate;

        std::vector<Eigen::Triplet<double>> aTriplets;
        Eigen::VectorXd lower(m_rows), upper(m_rows);

        int row = 0;
        for (int k = 0; k < N; ++k) {
            for (int j = 0; j < NX; ++j) {
                aTriplets.emplace_back(row+j, k*NX+j, 1.0);
            }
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
// 3) 종방향 PID
// ============================================================================

class LongitudinalPID {
public:
    struct Params {
        double kp = 0.8, ki = 0.05, kd = 0.05;
        double dt = 0.05;
        double max_accel = 3.5, max_decel = 9.0;
        double integral_limit = 5.0;
    };

    explicit LongitudinalPID(const Params& p) : params_(p) {}
    const Params& params() const { return params_; }

    double update(double target_v, double current_v) {
        double error = target_v - current_v;
        double derivative = (error - prev_error_) / params_.dt;

        // 적분 반영 전 잠정 출력으로 포화(saturation) 여부 먼저 확인
        double tentative = params_.kp*error + params_.ki*integral_ + params_.kd*derivative;
        bool saturated_high = tentative > params_.max_accel;
        bool saturated_low = tentative < -params_.max_decel;

        // anti-windup: 이미 포화상태인데 그 방향으로 더 쌓이는 오차면 적분 누적 중단.
        // (이게 없으면 직선에서 쌓인 적분값이 코너 진입 후에도 남아서 감속 반응이 늦어짐)
        bool worsening = (saturated_high && error > 0) || (saturated_low && error < 0);
        if (!worsening) {
            integral_ += error * params_.dt;
            integral_ = std::clamp(integral_, -params_.integral_limit, params_.integral_limit);
        }

        double out = params_.kp*error + params_.ki*integral_ + params_.kd*derivative;
        out = std::clamp(out, -params_.max_decel, params_.max_accel);
        prev_error_ = error;
        return out;
    }

private:
    Params params_;
    double integral_ = 0.0;
    double prev_error_ = 0.0;
};

// ============================================================================
// 4) ROS1 노드
// ============================================================================

class VehicleControlNode {
public:
    VehicleControlNode(ros::NodeHandle& nh, ros::NodeHandle& pnh) {
        std::string csv_path;
        pnh.param<std::string>("waypoint_csv", csv_path, std::string("path_smooth.csv"));
        pnh.param<std::string>("origin_file", origin_file_, std::string("gps_origin.txt"));
        pnh.param("control_rate_hz", control_rate_hz_, 20.0);
        pnh.param("kappa_fit_window", kappa_fit_window_, 15);
        pnh.param("vx_filter_alpha", vx_filter_alpha_, vx_filter_alpha_);
        pnh.param("vy_filter_alpha", vy_filter_alpha_, vy_filter_alpha_);
        pnh.param("vy_clamp", vy_clamp_, vy_clamp_);
        pnh.param("gps_blend_alpha", gps_blend_alpha_, gps_blend_alpha_);

        if (!loadOrigin(origin_file_, gps_origin_)) {
            ROS_FATAL("[vehicle_control] origin 파일 로드 실패: %s", origin_file_.c_str());
            ros::shutdown();
            return;
        }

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

        LongitudinalPID::Params pid_p;
        pnh.param("long_pid/kp", pid_p.kp, pid_p.kp);
        pnh.param("long_pid/ki", pid_p.ki, pid_p.ki);
        pnh.param("long_pid/kd", pid_p.kd, pid_p.kd);
        pid_p.dt = 1.0 / control_rate_hz_;
        pnh.param("long_pid/max_accel", pid_p.max_accel, pid_p.max_accel);
        pnh.param("long_pid/max_decel", pid_p.max_decel, pid_p.max_decel);
        pnh.param("long_pid/integral_limit", pid_p.integral_limit, pid_p.integral_limit);
        long_pid_ = std::make_unique<LongitudinalPID>(pid_p);

        if (!path_.load(csv_path, kappa_fit_window_)) {
            ROS_FATAL("[vehicle_control] waypoint csv 로드 실패: %s", csv_path.c_str());
            ros::shutdown();
            return;
        }
        bool loop_path = false;
        pnh.param("loop_path", loop_path, loop_path);
        path_.setLoop(loop_path);
        ROS_INFO("[vehicle_control] waypoint %zu개 로드 완료: %s (loop=%s)",
                 path_.size(), csv_path.c_str(), loop_path ? "true" : "false");

        double max_velocity_kph = 50.0, road_friction = 0.3;
        int velocity_window = 15, velocity_window_small = 5;
        double max_accel = 3.5, max_decel = 9.0;
        pnh.param("velocity_profile/max_velocity_kph", max_velocity_kph, max_velocity_kph);
        pnh.param("velocity_profile/road_friction", road_friction, road_friction);
        pnh.param("velocity_profile/window_size", velocity_window, velocity_window);
        pnh.param("velocity_profile/window_size_small", velocity_window_small, velocity_window_small);
        pnh.param("velocity_profile/max_accel", max_accel, max_accel);
        pnh.param("velocity_profile/max_decel", max_decel, max_decel);
        path_.computeVelocityProfile(max_velocity_kph/3.6, road_friction,
                                      velocity_window, velocity_window_small,
                                      max_accel, max_decel);
        ROS_INFO("[vehicle_control] 속도 프로파일 계산 완료 (max=%.1fkph, friction=%.2f)",
                 max_velocity_kph, road_friction);

        gps_sub_ = nh.subscribe("/gps", 1, &VehicleControlNode::gpsCallback, this);
        imu_sub_ = nh.subscribe("/imu", 1, &VehicleControlNode::imuCallback, this);
        ctrl_pub_ = nh.advertise<morai_msgs::CtrlCmd>("/ctrl_cmd", 1);

        timer_ = nh.createTimer(ros::Duration(1.0 / control_rate_hz_),
                                 &VehicleControlNode::controlLoop, this);
    }

private:
    void gpsCallback(const morai_msgs::GPSMessage::ConstPtr& msg) {
        double x, y, z;
        latlonToLocal(msg->latitude, msg->longitude, msg->altitude, gps_origin_, x, y, z);

        ros::Time t = msg->header.stamp;
        if (t.isZero()) t = ros::Time::now();

        if (has_gps_) {
            double dt = (t - prev_gps_time_).toSec();
            if (dt > 1e-3) {
                double dx = x - prev_gps_x_, dy = y - prev_gps_y_;
                double vx_world = dx / dt, vy_world = dy / dt;
                // 현재 헤딩 기준 차체좌표로 변환 -> 전진속도/횡슬립속도 raw 추정
                double c = std::cos(ego_yaw_), s = std::sin(ego_yaw_);
                double raw_vx = vx_world * c + vy_world * s;
                double raw_vy = -vx_world * s + vy_world * c;

                // GPS가 5Hz라 짧은 dt로 미분하면 위치오차가 증폭되어 vy가 특히 잡음이 큼.
                // 저역통과필터(지수이동평균) + 물리적으로 말이 안 되는 값은 클램프.
                ego_speed_ = vx_filter_alpha_ * raw_vx + (1.0 - vx_filter_alpha_) * ego_speed_;
                ego_vy_    = vy_filter_alpha_ * raw_vy + (1.0 - vy_filter_alpha_) * ego_vy_;
                ego_vy_ = std::clamp(ego_vy_, -vy_clamp_, vy_clamp_);
            }
        }
        prev_gps_x_ = x; prev_gps_y_ = y; prev_gps_time_ = t;
        // GPS를 100% 정답으로 스냅하지 않고, dead-reckoning 예측값과 블렌딩.
        // GPS 자체에 노이즈가 있으면(대회 규정상 인가될 수 있음) 매번 100% 신뢰하는 게
        // 오히려 그 노이즈를 그대로 조향에 반영하는 원인이 됨.
        // 단, 첫 GPS 수신 시엔 블렌딩할 이전 추정치가 없으니 그대로 스냅.
        if (has_gps_) {
            ego_x_ = gps_blend_alpha_ * x + (1.0 - gps_blend_alpha_) * ego_x_;
            ego_y_ = gps_blend_alpha_ * y + (1.0 - gps_blend_alpha_) * ego_y_;
        } else {
            ego_x_ = x; ego_y_ = y;
        }
        last_control_time_ = ros::Time::now();  // 다음 controlLoop의 dead-reckoning 기준시각 리셋
        has_gps_ = true;
    }

    void imuCallback(const sensor_msgs::Imu::ConstPtr& msg) {
        const auto& q = msg->orientation;
        double siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
        double cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
        ego_yaw_ = std::atan2(siny_cosp, cosy_cosp);
        ego_yaw_rate_ = msg->angular_velocity.z;  // CONFIRM: IMU z축이 차량 요레이트와 정렬되어있는지
        has_imu_ = true;
    }

    void controlLoop(const ros::TimerEvent&) {
        if (!has_gps_ || !has_imu_) return;

        // ---- Dead-reckoning: GPS(5Hz)가 안 들어오는 사이(제어는 20Hz)에도 마지막으로
        // 알던 속도/헤딩으로 위치를 계속 앞으로 밀어줌. GPS 새 값 오면 gpsCallback에서
        // 다시 정답으로 스냅. 이게 없으면 위치가 계단식으로 얼어있다가 툭 튀어서
        // MPC가 가짜 급격한 위치변화에 과잉반응하게 됨.
        ros::Time now = ros::Time::now();
        double dr_dt = (now - last_control_time_).toSec();
        if (dr_dt > 0.0 && dr_dt < 0.5) {  // 너무 큰 간격(첫 호출 등)은 전진 안 시킴
            double c = std::cos(ego_yaw_), s = std::sin(ego_yaw_);
            ego_x_ += dr_dt * (ego_speed_ * c - ego_vy_ * s);
            ego_y_ += dr_dt * (ego_speed_ * s + ego_vy_ * c);
        }
        last_control_time_ = now;

        int nearest_idx = path_.findNearestIndex(ego_x_, ego_y_, last_nearest_idx_);
        last_nearest_idx_ = nearest_idx;

        double e_y = 0.0, e_psi = 0.0;
        path_.computeErrors(ego_x_, ego_y_, ego_yaw_, nearest_idx, e_y, e_psi);

        double vx = std::max(ego_speed_, 1.0);
        double kappa_here = path_.at(nearest_idx).kappa;
        double e_psi_dot = ego_yaw_rate_ - vx * kappa_here;
        double e_y_dot = ego_vy_ + vx * e_psi;
        Eigen::Vector4d e0(e_y, e_y_dot, e_psi, e_psi_dot);

        const auto& params = mpc_->params();
        std::vector<double> kappa_ref =
            path_.curvatureHorizon(nearest_idx, vx, params.dt, params.Np);
        double max_kappa = 0.0;
        for (double k : kappa_ref) max_kappa = std::max(max_kappa, std::abs(k));

        double delta_cmd = 0.0;
        bool ok = mpc_->solve(e0, vx, kappa_ref, prev_delta_, delta_cmd);
        if (!ok) {
            ROS_WARN_THROTTLE(1.0, "[vehicle_control] MPC 풀이 실패, 직전 조향각 유지");
            delta_cmd = prev_delta_;
        }
        prev_delta_ = delta_cmd;

        // ---- 종방향: Feedforward(사전계산된 감속계획) + PID(미세보정) ----
        // PID만 쓰면 "목표속도가 이미 낮아진 뒤에야 오차를 느끼고 반응"하니 코너 진입이
        // 항상 한 박자 늦음. 프로파일 자체에 이미 들어있는 계획된 가속도를 먼저 명령에
        // 싣고, PID는 그 위에 남는 오차만 미세보정하게 함.
        double target_v = path_.getTargetVelocity(nearest_idx);
        double feedforward_accel = path_.getPlannedAccel(nearest_idx);
        double pid_trim = long_pid_->update(target_v, ego_speed_);
        // feedforward는 "아직 감속이 필요한 상황"(현재속도가 목표보다 빠름)에서만 적용.
        // 안 그러면 이미 목표속도 이하/정지 상태인데도 그 지점의 "예정된 감속값"을 계속
        // 더해서, PID가 가속하려는 걸 계속 상쇄시켜 차가 못 움직이는 데드락이 생김
        // (실제로 코너에서 차가 완전히 서버리는 버그의 원인이었음).
        double ff = (target_v < ego_speed_) ? feedforward_accel : 0.0;
        double accel_cmd = ff + pid_trim;
        const auto& pid_params_ref = long_pid_->params();
        double accel = 0.0, brake = 0.0;
        if (accel_cmd >= 0.0) {
            accel = std::clamp(accel_cmd / pid_params_ref.max_accel, 0.0, 1.0);
        } else {
            brake = std::clamp(-accel_cmd / pid_params_ref.max_decel, 0.0, 1.0);
        }

        ROS_INFO_THROTTLE(0.5,
            "[vehicle_control] idx=%d e_y=%.2f e_psi=%.2f vx=%.2f vy=%.2f delta=%.2f target_v=%.2f "
            "max_kappa=%.3f ff_accel=%.2f",
            nearest_idx, e_y, e_psi, ego_speed_, ego_vy_, delta_cmd, target_v,
            max_kappa, ff);

        morai_msgs::CtrlCmd cmd;
        cmd.longlCmdType = 1;
        cmd.accel = accel;
        cmd.brake = brake;
        cmd.front_steer = delta_cmd;
        cmd.rear_steer = 0.0;
        ctrl_pub_.publish(cmd);
    }

    // 경로/제어기
    WaypointPath path_;
    std::unique_ptr<LateralMPC> mpc_;
    std::unique_ptr<LongitudinalPID> long_pid_;
    int last_nearest_idx_ = -1;
    double prev_delta_ = 0.0;
    int kappa_fit_window_ = 15;

    // ego 상태
    bool has_gps_ = false, has_imu_ = false;
    double ego_x_ = 0.0, ego_y_ = 0.0, ego_yaw_ = 0.0;
    double ego_speed_ = 0.0;      // 차체기준 전진속도 (vx)
    double ego_vy_ = 0.0;         // 차체기준 횡속도 (vy) - GPS 미분 기반 추정
    double ego_yaw_rate_ = 0.0;   // IMU에서 직접 (r)
    double prev_gps_x_ = 0.0, prev_gps_y_ = 0.0;
    ros::Time prev_gps_time_;
    ros::Time last_control_time_;  // dead-reckoning 전진용 기준시각
    double vx_filter_alpha_ = 0.3;  // 저역통과필터 계수 (작을수록 더 부드럽지만 반응 느림)
    double vy_filter_alpha_ = 0.3;
    double vy_clamp_ = 2.0;         // vy 물리적 상한 [m/s] (이 이상은 GPS 노이즈로 간주)
    double gps_blend_alpha_ = 1.0;  // 1.0=완전신뢰(기본, 실차 테스트로 확인됨). GPS 노이즈 켜지는
                                     // 환경으로 바뀌면 이 값을 낮춰서 재실험 필요

    // gain scheduling(r_ddelta 스텝별 조절) 파라미터는 LateralMPC::Params 안으로 이동함
    // (QP 내부에서 예측구간 각 스텝의 곡률에 맞춰 자동 처리)

    // GPS 원점
    std::string origin_file_;
    GpsOrigin gps_origin_;

    // 파라미터
    double control_rate_hz_ = 20.0;

    // ROS
    ros::Subscriber gps_sub_;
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
