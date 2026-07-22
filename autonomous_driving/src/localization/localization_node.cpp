// ============================================================================
// localization_node.cpp
//   GPS+IMU 기반 위치/헤딩 추정 + 경로(waypoint) 로딩/추종 계산 전담 노드.
//   vehicle_control_node와는 LocalizationState.msg 하나로만 통신함.
//   나중에 GPS를 배제하고 카메라+라이다(SLAM 등)로 위치추정을 바꿀 경우,
//   이 파일만 새로 작성하면 되고 vehicle_control_node는 절대 안 건드려도 됨.
//
// !!! 통합 전 확인 상태 !!!
//   1) 위치: /gps(morai_msgs/GPSMessage) 위경도 -> 로컬좌표 변환 (origin_file 기준)
//   2) 헤딩: /imu(sensor_msgs/Imu) orientation 쿼터니언 -> yaw
//   3) 요레이트(r): /imu의 angular_velocity.z 그대로 사용 - IMU가 차량 좌표계와
//      정렬되어 z축이 곧 요레이트라는 가정. 실제로 그런지 확인 필요.
//   4) 차체기준 횡속도(vy): GPS 연속 두 샘플의 이동벡터를 헤딩으로 좌표변환해서 추정
//      (미분 기반이라 노이즈 있음, 나중에 EKF로 교체 예정)
//   5) 곡률 예측구간(kappa_ref) 산출용 vx: /ego_status(morai_msgs/EgoVehicleStatus)의
//      velocity 필드를 그대로 읽어옴. 이건 종방향 제어권과 무관하게 "지금 이 위치에서
//      horizon을 얼마나 멀리 볼지"를 정하기 위한 참고값으로만 쓰임 (종방향 제어 로직은
//      전혀 여기 없음 - vehicle_control_node의 LongitudinalStateEstimator가 별도로 관리).
// ============================================================================

#include <ros/ros.h>
#include <morai_msgs/GPSMessage.h>
#include <morai_msgs/EgoVehicleStatus.h>
#include <sensor_msgs/Imu.h>
#include <autonomous_driving/LocalizationState.h>

#include <Eigen/Dense>

#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <cmath>
#include <limits>
#include <algorithm>

// ============================================================================
// 0) GPS 원점 로드 + 위경도->로컬좌표 변환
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
//    (vehicle_control.cpp에서 그대로 이동 - 로직 변경 없음)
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

        for (int i = n - 2; i >= 0; --i) {
            double ds_i = points_[i + 1].s - points_[i].s;
            double v_reachable = std::sqrt(velocity_profile_[i + 1] * velocity_profile_[i + 1]
                                            + 2.0 * max_decel * ds_i);
            velocity_profile_[i] = std::min(velocity_profile_[i], v_reachable);
        }
        for (int i = 1; i < n; ++i) {
            double ds_i = points_[i].s - points_[i - 1].s;
            double v_reachable = std::sqrt(velocity_profile_[i - 1] * velocity_profile_[i - 1]
                                            + 2.0 * max_accel * ds_i);
            velocity_profile_[i] = std::min(velocity_profile_[i], v_reachable);
        }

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
    bool loop_ = false;

    static double normalizeAngle(double a) {
        while (a > M_PI) a -= 2.0 * M_PI;
        while (a < -M_PI) a += 2.0 * M_PI;
        return a;
    }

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
// 2) 노드
// ============================================================================

class LocalizationNode {
public:
    LocalizationNode(ros::NodeHandle& nh, ros::NodeHandle& pnh) {
        std::string csv_path;
        pnh.param<std::string>("waypoint_csv", csv_path, std::string("path_smooth.csv"));
        pnh.param<std::string>("origin_file", origin_file_, std::string("gps_origin.txt"));
        pnh.param("publish_rate_hz", publish_rate_hz_, 20.0);
        pnh.param("kappa_fit_window", kappa_fit_window_, 15);
        pnh.param("vx_filter_alpha", vx_filter_alpha_, vx_filter_alpha_);
        pnh.param("vy_filter_alpha", vy_filter_alpha_, vy_filter_alpha_);
        pnh.param("vy_clamp", vy_clamp_, vy_clamp_);
        pnh.param("gps_blend_alpha", gps_blend_alpha_, gps_blend_alpha_);

        // MPC horizon과 반드시 맞춰야 하는 값 - vehicle_control_node와 launch 파일에서
        // 같은 값으로 세팅해줘야 함 (mpc/Np, mpc/dt 네임스페이스를 그대로 공유)
        pnh.param("mpc/Np", horizon_Np_, 15);
        pnh.param("mpc/dt", horizon_dt_, 0.05);

        if (!loadOrigin(origin_file_, gps_origin_)) {
            ROS_FATAL("[localization] origin 파일 로드 실패: %s", origin_file_.c_str());
            ros::shutdown();
            return;
        }

        if (!path_.load(csv_path, kappa_fit_window_)) {
            ROS_FATAL("[localization] waypoint csv 로드 실패: %s", csv_path.c_str());
            ros::shutdown();
            return;
        }
        bool loop_path = false;
        pnh.param("loop_path", loop_path, loop_path);
        path_.setLoop(loop_path);
        ROS_INFO("[localization] waypoint %zu개 로드 완료: %s (loop=%s)",
                 path_.size(), csv_path.c_str(), loop_path ? "true" : "false");

        double max_velocity_kph = 50.0, road_friction = 0.3;
        int velocity_window = 15, velocity_window_small = 5;
        double max_accel = 3.5, max_decel = 6.0;
        pnh.param("velocity_profile/max_velocity_kph", max_velocity_kph, max_velocity_kph);
        pnh.param("velocity_profile/road_friction", road_friction, road_friction);
        pnh.param("velocity_profile/window_size", velocity_window, velocity_window);
        pnh.param("velocity_profile/window_size_small", velocity_window_small, velocity_window_small);
        pnh.param("velocity_profile/max_accel", max_accel, max_accel);
        pnh.param("velocity_profile/max_decel", max_decel, max_decel);
        path_.computeVelocityProfile(max_velocity_kph/3.6, road_friction,
                                      velocity_window, velocity_window_small,
                                      max_accel, max_decel);
        ROS_INFO("[localization] 속도 프로파일 계산 완료 (max=%.1fkph, friction=%.2f)",
                 max_velocity_kph, road_friction);

        gps_sub_ = nh.subscribe("/gps", 1, &LocalizationNode::gpsCallback, this);
        imu_sub_ = nh.subscribe("/imu", 1, &LocalizationNode::imuCallback, this);
        // horizon 간격(ds_step) 계산에만 쓰는 참고 속도값. 종방향 제어권과 무관함 -
        // vehicle_control_node가 이 값의 "주인"이 아니라 여기서는 그냥 읽기만 함.
        ego_status_sub_ = nh.subscribe("/ego_status", 1, &LocalizationNode::egoStatusCallback, this);
        state_pub_ = nh.advertise<autonomous_driving::LocalizationState>("/localization/state", 1);

        timer_ = nh.createTimer(ros::Duration(1.0 / publish_rate_hz_),
                                 &LocalizationNode::publishLoop, this);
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
                double c = std::cos(ego_yaw_), s = std::sin(ego_yaw_);
                double raw_vx = vx_world * c + vy_world * s;
                double raw_vy = -vx_world * s + vy_world * c;

                // vy만 필요 (vx는 이제 여기서 안 씀 - /ego_status 속도로 대체됨)
                ego_vy_ = vy_filter_alpha_ * raw_vy + (1.0 - vy_filter_alpha_) * ego_vy_;
                ego_vy_ = std::clamp(ego_vy_, -vy_clamp_, vy_clamp_);
                (void)raw_vx; (void)vx_filter_alpha_;
            }
        }
        prev_gps_x_ = x; prev_gps_y_ = y; prev_gps_time_ = t;
        if (has_gps_) {
            ego_x_ = gps_blend_alpha_ * x + (1.0 - gps_blend_alpha_) * ego_x_;
            ego_y_ = gps_blend_alpha_ * y + (1.0 - gps_blend_alpha_) * ego_y_;
        } else {
            ego_x_ = x; ego_y_ = y;
        }
        last_gps_time_ = ros::Time::now();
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

    void egoStatusCallback(const morai_msgs::EgoVehicleStatus::ConstPtr& msg) {
        // horizon 간격 계산 + dead-reckoning용 참고 속도. 종방향 제어의 vx와는 별개 구독
        // (중복 구독이지만 서로 다른 목적이라 의도적으로 분리 - vehicle_control_node 쪽
        // 코드를 안 건드리기 위함).
        // 경기토픽 velocity는 km/h 단위, 여기 계산은 전부 m/s 기준이므로 /3.6 변환 필수.
        // (안 하면 dead-reckoning이 위치를 3.6배 빠르게 밀고, horizon도 3.6배 멀리 봄)
        ref_vx_ = msg->velocity.x / 3.6;  // km/h -> m/s
        has_ref_vx_ = true;
    }

    void publishLoop(const ros::TimerEvent&) {
        autonomous_driving::LocalizationState state;
        state.header.stamp = ros::Time::now();

        if (!has_gps_ || !has_imu_) {
            state.path_ok = false;
            state_pub_.publish(state);
            return;
        }

        // Dead-reckoning: GPS(5Hz)가 안 들어오는 사이에도 마지막 속도/헤딩으로 위치 전진.
        // vx는 이제 ego_status에서 오므로, 그게 아직 없으면 dead-reckoning은 건너뜀.
        ros::Time now = ros::Time::now();
        if (has_ref_vx_) {
            double dr_dt = (now - last_gps_time_).toSec();
            if (dr_dt > 0.0 && dr_dt < 0.5) {
                double c = std::cos(ego_yaw_), s = std::sin(ego_yaw_);
                ego_x_ += dr_dt * (ref_vx_ * c - ego_vy_ * s);
                ego_y_ += dr_dt * (ref_vx_ * s + ego_vy_ * c);
            }
        }

        int nearest_idx = path_.findNearestIndex(ego_x_, ego_y_, last_nearest_idx_);
        last_nearest_idx_ = nearest_idx;

        double e_y = 0.0, e_psi = 0.0;
        path_.computeErrors(ego_x_, ego_y_, ego_yaw_, nearest_idx, e_y, e_psi);

        double vx_for_horizon = has_ref_vx_ ? std::max(ref_vx_, 1.0) : 1.0;
        std::vector<double> kappa_ref =
            path_.curvatureHorizon(nearest_idx, vx_for_horizon, horizon_dt_, horizon_Np_);

        state.e_y = e_y;
        state.e_psi = e_psi;
        state.yaw_rate = ego_yaw_rate_;
        state.vy = ego_vy_;
        state.kappa_ref = kappa_ref;
        state.target_v = path_.getTargetVelocity(nearest_idx);
        state.planned_accel = path_.getPlannedAccel(nearest_idx);
        state.path_ok = true;

        state_pub_.publish(state);
    }

    // 경로
    WaypointPath path_;
    int last_nearest_idx_ = -1;
    int kappa_fit_window_ = 15;
    int horizon_Np_ = 15;
    double horizon_dt_ = 0.05;

    // ego 상태
    bool has_gps_ = false, has_imu_ = false, has_ref_vx_ = false;
    double ego_x_ = 0.0, ego_y_ = 0.0, ego_yaw_ = 0.0;
    double ego_vy_ = 0.0;
    double ego_yaw_rate_ = 0.0;
    double ref_vx_ = 0.0;  // /ego_status 유래, horizon 간격 계산 참고용
    double prev_gps_x_ = 0.0, prev_gps_y_ = 0.0;
    ros::Time prev_gps_time_;
    ros::Time last_gps_time_;
    double vx_filter_alpha_ = 0.3;  // 더 이상 안 씀 (호환 위해 파라미터만 유지)
    double vy_filter_alpha_ = 0.3;
    double vy_clamp_ = 2.0;
    double gps_blend_alpha_ = 1.0;

    // GPS 원점
    std::string origin_file_;
    GpsOrigin gps_origin_;

    double publish_rate_hz_ = 20.0;

    // ROS
    ros::Subscriber gps_sub_;
    ros::Subscriber imu_sub_;
    ros::Subscriber ego_status_sub_;
    ros::Publisher state_pub_;
    ros::Timer timer_;
};

int main(int argc, char** argv) {
    ros::init(argc, argv, "localization_node");
    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");
    LocalizationNode node(nh, pnh);
    ros::spin();
    return 0;
}
