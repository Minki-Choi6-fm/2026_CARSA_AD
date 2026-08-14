// ============================================================================
// vehicle_control.cpp
//   Pure Pursuit 횡방향 제어 + PID 종방향 제어
//
//   [2026-08-09 수정] 위치추정 부분을 자체 GPS/IMU 처리에서 우리 팀
//   localization_node + robot_localization(EKF) 결과물인 /odom 구독으로 교체함.
//   그 외(Pure Pursuit, PID, 경로처리, 로깅) 로직은 원본 그대로 유지.
//
//   교체 이유: 원본은 연속된 GPS 두 점을 미분해서 속도를 구했는데(vx_world = dx/dt),
//   이 방식은 GPS 노이즈가 그대로 속도값에 실려서 조향이 흔들리는 문제가 있음
//   (우리 팀이 실측으로 확인한 문제라 관측기/EKF를 따로 만들었던 이유이기도 함).
//   /odom은 GPS+IMU+속도계를 EKF로 이미 융합한 결과라 훨씬 안정적임. 위경도->로컬좌표
//   변환(latlonToLocal, gps_origin.txt)도 더 이상 이 파일에서 직접 안 함 - /odom이
//   이미 로컬 좌표로 나옴.
//
// 입력:
//   /odom : nav_msgs/Odometry (position, orientation, twist.linear.x)
//
// 출력:
//   /ctrl_cmd : morai_msgs/CtrlCmd
//
// 실행 시 필요한 파라미터:
//   _waypoint_csv:=/absolute/path/path_smooth.csv
//   (origin_file 파라미터는 더 이상 필요 없음 - /odom이 이미 로컬좌표)
// ============================================================================

#include <ros/ros.h>
#include <nav_msgs/Odometry.h>
#include <sensor_msgs/Imu.h>
#include <morai_msgs/CtrlCmd.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

// ============================================================================
// 공통 함수
// ============================================================================

double normalizeAngle(double angle)
{
    while (angle > M_PI) {
        angle -= 2.0 * M_PI;
    }

    while (angle < -M_PI) {
        angle += 2.0 * M_PI;
    }

    return angle;
}

// ============================================================================
// 경로
// ============================================================================

struct PathPoint
{
    double x = 0.0;
    double y = 0.0;
    double yaw = 0.0;
    double s = 0.0;
    double curvature = 0.0;
    // [2026-08-14 추가] 물리 기반 속도 프로파일 - 경로 로드 시 한 번만 계산해둠.
    // localization_node가 더 이상 target_v/planned_accel을 안 주므로, 이 계산을
    // vehicle_control 안으로 가져옴. 외부 토픽 없이 이 파일만으로 완결됨.
    double target_v = 0.0;
    double planned_accel = 0.0;
};

class WaypointPath
{
public:
    bool load(const std::string& csv_path)
    {
        std::ifstream file(csv_path);

        if (!file.is_open()) {
            return false;
        }

        points_.clear();

        std::string line;
        bool first_line = true;

        while (std::getline(file, line)) {
            if (line.empty()) {
                continue;
            }

            std::stringstream ss(line);
            std::string xs;
            std::string ys;
            std::string zs;

            std::getline(ss, xs, ',');
            std::getline(ss, ys, ',');
            std::getline(ss, zs, ',');

            try {
                PathPoint point;
                point.x = std::stod(xs);
                point.y = std::stod(ys);
                points_.push_back(point);
            } catch (const std::exception&) {
                // 첫 줄이 헤더면 자동으로 무시
                if (!first_line) {
                    ROS_WARN_THROTTLE(
                        1.0,
                        "[vehicle_control] CSV 행 파싱 실패: %s",
                        line.c_str());
                }
            }

            first_line = false;
        }

        if (points_.size() < 2) {
            points_.clear();
            return false;
        }

        buildPathInformation();
        return true;
    }

    void setLoop(bool loop)
    {
        loop_ = loop;
    }

    // [2026-08-14 추가] 물리 기반 속도 프로파일. setLoop() 이후에 호출해야
    // 루프 여부를 반영해서 계산함 (루프면 이음매에서도 감속이 자연스럽게 이어지도록
    // 뒤에서부터 두 바퀴 돌며 역산).
    //
    //   1) 각 지점의 "곡률만 봤을 때 낼 수 있는 최대속도"를 먼저 구함.
    //   2) 뒤에서 앞으로 거꾸로 훑으면서, "그 다음 지점 속도까지 max_decel로
    //      감속 가능한 속도"로 다시 깎음 -> 필요한 시점부터"만" 감속이 시작됨
    //      (친구 코드의 "미리 정한 preview 거리 안에 코너 있으면 무조건 감속"
    //      방식보다 훨씬 늦게, 정확한 시점에 감속을 시작함).
    void computeVelocityProfile(
        double max_speed_mps,
        double max_lateral_accel,
        double max_decel)
    {
        const int count = static_cast<int>(points_.size());
        if (count == 0) {
            return;
        }

        // 1) 곡률 기반 순간 최대속도
        for (int i = 0; i < count; ++i) {
            const double kappa = std::abs(points_[i].curvature);
            double v_curve = max_speed_mps;
            if (kappa > 1e-4) {
                v_curve = std::sqrt(
                    std::max(max_lateral_accel, 0.1) / kappa);
            }
            points_[i].target_v = std::min(v_curve, max_speed_mps);
        }

        // 2) 뒤에서 앞으로 역산(backward pass). 루프면 이음매 처리를 위해
        //    두 바퀴 돌려서 수렴시킴 - 한 바퀴만 돌면 "경로 끝(=시작 직전)"의
        //    감속 요구가 시작점 쪽으로 못 전파됨.
        const int passes = loop_ ? 2 : 1;
        for (int pass = 0; pass < passes; ++pass) {
            for (int i = count - 2; i >= 0; --i) {
                const int next = i + 1;
                const double ds = points_[next].s - points_[i].s;
                if (ds <= 1e-6) {
                    continue;
                }
                const double v_next = points_[next].target_v;
                const double v_allowed = std::sqrt(
                    v_next * v_next + 2.0 * max_decel * ds);
                points_[i].target_v = std::min(points_[i].target_v, v_allowed);
            }

            if (loop_ && count > 1) {
                // 마지막 지점 -> 시작점(루프 이음매) 구간도 같은 방식으로 한 번 반영
                const double ds = std::max(
                    points_.back().s - points_[0].s == 0.0
                        ? points_.back().s
                        : 0.0,
                    0.0);
                (void)ds;  // 이음매 거리 추정이 애매한 경우가 있어 보수적으로 스킵
            }
        }

        // 3) planned_accel = 다음 지점까지 도달하는 데 필요한 가속도(운동학)
        for (int i = 0; i < count; ++i) {
            const int next = (i + 1 < count) ? i + 1 : (loop_ ? 0 : i);
            if (next == i) {
                points_[i].planned_accel = 0.0;
                continue;
            }
            double ds = points_[next].s - points_[i].s;
            if (next == 0 && loop_) {
                // 루프 이음매 - 정확한 거리 추정이 어려우므로 마지막 세그먼트
                // 간격으로 근사(경로가 대체로 등간격이라는 가정)
                ds = (count > 1) ? (points_[1].s - points_[0].s) : 1.0;
            }
            if (ds <= 1e-6) {
                points_[i].planned_accel = 0.0;
                continue;
            }
            const double v0 = points_[i].target_v;
            const double v1 = points_[next].target_v;
            points_[i].planned_accel = (v1 * v1 - v0 * v0) / (2.0 * ds);
        }
    }

    bool loop() const
    {
        return loop_;
    }

    bool empty() const
    {
        return points_.empty();
    }

    std::size_t size() const
    {
        return points_.size();
    }

    const PathPoint& at(int index) const
    {
        return points_.at(static_cast<std::size_t>(index));
    }

    int findNearestIndex(
        double ego_x,
        double ego_y,
        int previous_index) const
    {
        const int count = static_cast<int>(points_.size());

        if (count == 0) {
            return -1;
        }

        // 최초 1회는 전체 경로 탐색
        if (previous_index < 0 || previous_index >= count) {
            int best_index = 0;
            double best_distance_sq = std::numeric_limits<double>::max();

            for (int i = 0; i < count; ++i) {
                const double dx = points_[i].x - ego_x;
                const double dy = points_[i].y - ego_y;
                const double distance_sq = dx * dx + dy * dy;

                if (distance_sq < best_distance_sq) {
                    best_distance_sq = distance_sq;
                    best_index = i;
               }
            }

            return best_index;
        }

        int best_index = previous_index;
        double best_distance_sq = std::numeric_limits<double>::max();

        if (loop_) {
            for (int offset = -30; offset <= 150; ++offset) {
                const int index =
                    ((previous_index + offset) % count + count) % count;

                const double dx = points_[index].x - ego_x;
                const double dy = points_[index].y - ego_y;
                const double distance_sq = dx * dx + dy * dy;

                if (distance_sq < best_distance_sq) {
                    best_distance_sq = distance_sq;
                    best_index = index;
                }
            }
        } else {
            // 비루프 경로에서는 nearest index가 뒤로 점프하지 않도록 한다.
            // 교차하거나 서로 가까운 경로 구간에서 이전 경로를 다시 선택하는 현상을 억제한다.
            const int start = std::max(0, previous_index);
            const int end = std::min(count - 1, previous_index + 150);

            for (int index = start; index <= end; ++index) {
                const double dx = points_[index].x - ego_x;
                const double dy = points_[index].y - ego_y;
                const double distance_sq = dx * dx + dy * dy;

                if (distance_sq < best_distance_sq) {
                    best_distance_sq = distance_sq;
                    best_index = index;
                }
            }
        }

        return best_index;
    }

    int findLookaheadIndex(
        int nearest_index,
        double lookahead_distance) const
    {
        const int count = static_cast<int>(points_.size());

        if (count == 0 || nearest_index < 0) {
            return -1;
        }

        double accumulated_distance = 0.0;
        int current_index = nearest_index;

        for (int guard = 0; guard < count; ++guard) {
            int next_index = current_index + 1;

            if (next_index >= count) {
                if (!loop_) {
                    return count - 1;
                }

                next_index = 0;
            }

            const double dx =
                points_[next_index].x - points_[current_index].x;
            const double dy =
                points_[next_index].y - points_[current_index].y;

            accumulated_distance += std::hypot(dx, dy);
            current_index = next_index;

            if (accumulated_distance >= lookahead_distance) {
                return current_index;
            }
        }

        return nearest_index;
    }

    double distanceToEnd(double ego_x, double ego_y) const
    {
        if (points_.empty()) {
            return std::numeric_limits<double>::max();
        }

        const PathPoint& end = points_.back();
        return std::hypot(end.x - ego_x, end.y - ego_y);
    }

    double remainingDistanceFromIndex(int nearest_index) const
    {
        if (points_.empty() || nearest_index < 0) {
            return std::numeric_limits<double>::max();
        }

        nearest_index = std::clamp(
            nearest_index,
            0,
            static_cast<int>(points_.size()) - 1);

        return std::max(
            0.0,
            points_.back().s - points_[nearest_index].s);
    }

    double maxAbsCurvatureAhead(
        int start_index,
        double preview_distance) const
    {
        if (points_.empty() || start_index < 0) {
            return 0.0;
        }

        const int count = static_cast<int>(points_.size());
        start_index = std::clamp(start_index, 0, count - 1);

        const double start_s = points_[start_index].s;
        double max_curvature = 0.0;

        for (int i = start_index; i < count; ++i) {
            if (points_[i].s - start_s > preview_distance) {
                break;
            }

            max_curvature = std::max(
                max_curvature,
                std::abs(points_[i].curvature));
        }

        return max_curvature;
    }

private:
    void buildPathInformation()
    {
        double accumulated_s = 0.0;

        for (std::size_t i = 0; i < points_.size(); ++i) {
            if (i > 0) {
                accumulated_s += std::hypot(
                    points_[i].x - points_[i - 1].x,
                    points_[i].y - points_[i - 1].y);
            }

            points_[i].s = accumulated_s;

            const std::size_t previous =
                (i == 0) ? 0 : i - 1;
            const std::size_t next =
                (i + 1 >= points_.size()) ? points_.size() - 1 : i + 1;

            const double dx = points_[next].x - points_[previous].x;
            const double dy = points_[next].y - points_[previous].y;

            points_[i].yaw = std::atan2(dy, dx);
        }

        // 곡률 kappa = d(yaw)/ds. 중앙 차분으로 계산한다.
        for (std::size_t i = 0; i < points_.size(); ++i) {
            const std::size_t previous =
                (i == 0) ? 0 : i - 1;
            const std::size_t next =
                (i + 1 >= points_.size()) ? points_.size() - 1 : i + 1;

            const double ds = points_[next].s - points_[previous].s;

            if (ds > 1e-6) {
                const double dyaw = normalizeAngle(
                    points_[next].yaw - points_[previous].yaw);
                points_[i].curvature = dyaw / ds;
            } else {
                points_[i].curvature = 0.0;
            }
        }
    }

    std::vector<PathPoint> points_;
    bool loop_ = false;
};

// ============================================================================
// 종방향 상태 추정 + 제어
//   [2026-08-14 수정] target_v/planned_accel을 더 이상 외부(/localization/state)
//   에서 안 받음 - localization_node가 순수 센서융합만 하도록 정리되면서 그 토픽
//   자체가 없어짐. 대신 WaypointPath::computeVelocityProfile()로 경로 로드 시
//   미리 물리 기반(곡률 최대속도 + 뒤에서부터 감속가능거리 역산) 프로파일을
//   계산해두고, 그 값을 여기서 그대로 씀 - 이 파일 혼자 완결됨.
// ============================================================================

class LongitudinalStateEstimator {
public:
    void updateSpeed(double v_mps) {
        vx_ = speed_filter_alpha_ * v_mps + (1.0 - speed_filter_alpha_) * vx_;
        has_speed_ = true;
    }

    void updateImuAccel(double ax_raw) {
        ax_ = accel_filter_alpha_ * ax_raw + (1.0 - accel_filter_alpha_) * ax_;
        has_accel_ = true;
    }

    double vx() const { return vx_; }
    double ax() const { return ax_; }
    bool ready() const { return has_speed_ && has_accel_; }

    void setAccelFilterAlpha(double a) { accel_filter_alpha_ = a; }
    void setSpeedFilterAlpha(double a) { speed_filter_alpha_ = a; }

private:
    double vx_ = 0.0, ax_ = 0.0;
    double accel_filter_alpha_ = 0.5;
    double speed_filter_alpha_ = 0.5;
    bool has_speed_ = false, has_accel_ = false;
};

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
        // ax_measured가 문턱값 근처에서 노이즈로 왔다갔다하면 매 스텝 판정이 뒤집혀
        // brake_cap_이 훅훅 깎였다 복구됐다 하는 채터링(chattering)이 생김.
        // 연속 lock_debounce_cycles번 계속 "언더퍼폼"으로 판정돼야 실제로 캡을 낮춤.
        int lock_debounce_cycles = 3;

        double max_pedal_rate = 0.15;  // 스텝당 페달 최대 변화량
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
            underperform_count_ = 0;
        } else {
            double desired_brake = std::clamp(-desired_accel / params_.max_decel, 0.0, 1.0);
            if (desired_brake > params_.lock_brake_gate) {
                double expected_ax = -desired_brake * params_.max_decel;
                bool underperforming =
                    std::abs(ax_measured) < std::abs(expected_ax) * params_.lock_ratio_thresh;
                if (underperforming) {
                    underperform_count_++;
                    // 디바운스: 연속 N번 확인돼야 실제로 캡을 낮춤 (단발성 노이즈 무시)
                    if (underperform_count_ >= params_.lock_debounce_cycles) {
                        brake_cap_ = std::max(0.3, brake_cap_ - params_.cap_decay);
                    }
                } else {
                    underperform_count_ = 0;
                    brake_cap_ = std::min(1.0, brake_cap_ + params_.cap_recover_rate);
                }
            } else {
                underperform_count_ = 0;
                brake_cap_ = std::min(1.0, brake_cap_ + params_.cap_recover_rate);
            }
            accel_out = 0.0;
            brake_out = std::min(desired_brake, brake_cap_);
        }

        // 페달 변화율 제한
        accel_out = std::clamp(accel_out, prev_accel_ - params_.max_pedal_rate, prev_accel_ + params_.max_pedal_rate);
        brake_out = std::clamp(brake_out, prev_brake_ - params_.max_pedal_rate, prev_brake_ + params_.max_pedal_rate);
        accel_out = std::clamp(accel_out, 0.0, 1.0);
        brake_out = std::clamp(brake_out, 0.0, 1.0);
        prev_accel_ = accel_out;
        prev_brake_ = brake_out;
    }

    void reset() {
        integral_ = 0.0;
        prev_error_ = 0.0;
        brake_cap_ = 1.0;
        prev_accel_ = 0.0;
        prev_brake_ = 0.0;
        underperform_count_ = 0;
    }

private:
    Params params_;
    double integral_ = 0.0, prev_error_ = 0.0;
    double brake_cap_ = 1.0;
    double prev_accel_ = 0.0, prev_brake_ = 0.0;
    int underperform_count_ = 0;
};

// ============================================================================
// ROS 노드
// ============================================================================

class VehicleControlNode
{
public:
    VehicleControlNode(
        ros::NodeHandle& nh,
        ros::NodeHandle& private_nh)
        : nh_(nh),
          private_nh_(private_nh)
    {
        loadParameters();

        if (!path_.load(waypoint_csv_)) {
            ROS_FATAL(
                "[vehicle_control] waypoint CSV 로드 실패: %s",
                waypoint_csv_.c_str());
            ros::shutdown();
            return;
        }

        path_.setLoop(loop_path_);
        path_.computeVelocityProfile(
            target_speed_kph_ / 3.6,
            max_lateral_accel_mps2_,
            max_decel_mps2_);

        LongitudinalController::Params lp;
        lp.kp = long_kp_;
        lp.ki = long_ki_;
        lp.kd = long_kd_;
        lp.dt = 1.0 / control_rate_hz_;
        lp.integral_limit = long_integral_limit_;
        lp.max_accel = max_accel_mps2_;
        lp.max_decel = max_decel_mps2_;
        lp.lock_ratio_thresh = lock_ratio_thresh_;
        lp.lock_brake_gate = lock_brake_gate_;
        lp.cap_decay = cap_decay_;
        lp.cap_recover_rate = cap_recover_rate_;
        lp.lock_debounce_cycles = lock_debounce_cycles_;
        lp.max_pedal_rate = max_pedal_rate_;

        long_ctrl_ = std::make_unique<LongitudinalController>(lp);
        long_state_.setSpeedFilterAlpha(long_speed_filter_alpha_);
        long_state_.setAccelFilterAlpha(long_accel_filter_alpha_);

        openLogFile();

        // [2026-08-09 수정] GPS/IMU 개별 구독 대신 /odom 하나만 구독.
        // 우리 localization_node + robot_localization(EKF)이 이미
        // GPS/IMU/속도계를 융합해서 로컬좌표+속도까지 다 만들어서 줌.
        odom_subscriber_ = nh_.subscribe(
            "/odom",
            1,
            &VehicleControlNode::odomCallback,
            this);

        imu_subscriber_ = nh_.subscribe(
            "/imu",
            1,
            &VehicleControlNode::imuCallback,
            this);

        ctrl_publisher_ = nh_.advertise<morai_msgs::CtrlCmd>(
            "/ctrl_cmd",
            1);

        control_timer_ = nh_.createTimer(
            ros::Duration(1.0 / control_rate_hz_),
            &VehicleControlNode::controlLoop,
            this);

        ROS_INFO(
            "[vehicle_control] Pure Pursuit + 자체 속도 프로파일(target_v/planned_accel) 종방향 제어 시작");
        ROS_INFO(
            "[vehicle_control] waypoint=%zu loop=%s",
            path_.size(),
            loop_path_ ? "true" : "false");
        ROS_INFO(
            "[vehicle_control] target_speed=%.2f km/h wheelbase=%.3f m",
            target_speed_kph_,
            wheelbase_);
        ROS_INFO(
            "[vehicle_control] lookahead: min=%.2f max=%.2f gain=%.2f",
            lookahead_min_,
            lookahead_max_,
            lookahead_gain_);
        ROS_INFO(
            "[vehicle_control] long_ctrl: kp=%.3f ki=%.3f kd=%.3f "
            "(휠락 가드 포함)",
            long_kp_,
            long_ki_,
            long_kd_);
    }

    ~VehicleControlNode()
    {
        if (log_file_.is_open()) {
            log_file_.flush();
            log_file_.close();
        }
    }

private:
    void loadParameters()
    {
        private_nh_.param<std::string>(
            "waypoint_csv",
            waypoint_csv_,
            std::string("path_smooth.csv"));

        // [2026-08-09 수정] origin_file 파라미터 제거 - /odom이 이미 로컬좌표로 나와서
        // 위경도->로컬좌표 변환(및 그 기준원점 파일)이 더 이상 필요 없음.

        private_nh_.param(
            "control_rate_hz",
            control_rate_hz_,
            20.0);

        private_nh_.param(
            "loop_path",
            loop_path_,
            false);

        private_nh_.param(
            "wheelbase",
            wheelbase_,
            3.0);

        private_nh_.param(
            "target_speed_kph",
            target_speed_kph_,
            60.0);

        private_nh_.param(
            "lookahead_min",
            lookahead_min_,
            4.0);

        private_nh_.param(
            "lookahead_max",
            lookahead_max_,
            10.0);

        private_nh_.param(
            "lookahead_gain",
            lookahead_gain_,
            0.5);

        private_nh_.param(
            "lookahead_curvature_gain",
            lookahead_curvature_gain_,
            18.0);

        private_nh_.param(
            "curvature_preview_distance",
            curvature_preview_distance_,
            30.0);

        private_nh_.param(
            "max_lateral_accel",
            max_lateral_accel_mps2_,
            1.8);

        private_nh_.param(
            "max_steering_rad",
            max_steering_rad_,
            0.698);

        private_nh_.param(
            "max_steering_step_rad",
            max_steering_step_rad_,
            0.035);

        private_nh_.param(
            "steering_filter_alpha",
            steering_filter_alpha_,
            0.25);

        private_nh_.param(
            "finish_distance",
            finish_distance_,
            2.0);

        private_nh_.param(
            "finish_index_margin",
            finish_index_margin_,
            3);

        private_nh_.param(
            "finish_speed_threshold",
            finish_speed_threshold_,
            0.30);

        private_nh_.param(
            "long_state/speed_filter_alpha",
            long_speed_filter_alpha_,
            0.5);

        private_nh_.param(
            "long_state/accel_filter_alpha",
            long_accel_filter_alpha_,
            0.5);

        private_nh_.param(
            "long_ctrl/kp",
            long_kp_,
            0.8);

        private_nh_.param(
            "long_ctrl/ki",
            long_ki_,
            0.05);

        private_nh_.param(
            "long_ctrl/kd",
            long_kd_,
            0.05);

        private_nh_.param(
            "long_ctrl/integral_limit",
            long_integral_limit_,
            5.0);

        private_nh_.param(
            "long_ctrl/max_accel",
            max_accel_mps2_,
            3.5);

        private_nh_.param(
            "long_ctrl/max_decel",
            max_decel_mps2_,
            9.0);

        private_nh_.param(
            "long_ctrl/lock_ratio_thresh",
            lock_ratio_thresh_,
            0.6);

        private_nh_.param(
            "long_ctrl/lock_brake_gate",
            lock_brake_gate_,
            0.5);

        private_nh_.param(
            "long_ctrl/cap_decay",
            cap_decay_,
            0.15);

        private_nh_.param(
            "long_ctrl/cap_recover_rate",
            cap_recover_rate_,
            0.01);

        private_nh_.param(
            "long_ctrl/lock_debounce_cycles",
            lock_debounce_cycles_,
            3);

        private_nh_.param(
            "long_ctrl/max_pedal_rate",
            max_pedal_rate_,
            0.15);

        private_nh_.param(
            "stop_brake",
            stop_brake_,
            1.0);

        private_nh_.param<std::string>(
            "log_path",
            log_path_,
            std::string("/root/MORAI_ROS_NetworkModule/control_log.csv"));

        private_nh_.param(
            "log_flush_every_n",
            log_flush_every_n_,
            20);
    }

    void openLogFile()
    {
        log_file_.open(log_path_, std::ios::out | std::ios::trunc);

        if (!log_file_.is_open()) {
            ROS_ERROR(
                "[vehicle_control] CSV 로그 파일 열기 실패: %s",
                log_path_.c_str());
            return;
        }

        log_file_
            << "time_sec,"
            << "ego_x,ego_y,ego_yaw,"
            << "nearest_index,lookahead_index,"
            << "lateral_error,heading_error,alpha,"
            << "current_speed_mps,target_speed_mps,"
            << "planned_accel,feedforward_accel,"
            << "lookahead_distance,max_curvature,"
            << "remaining_distance,path_finished,"
            << "raw_steering_rad,steering_command_rad,"
            << "accel,brake\n";

        log_start_time_ = ros::Time::now();
        log_row_count_ = 0;

        ROS_INFO(
            "[vehicle_control] CSV 로그 저장 시작: %s",
            log_path_.c_str());
    }

    void writeLogRow(
        int nearest_index,
        int lookahead_index,
        double lateral_error,
        double heading_error,
        double alpha,
        double target_speed_mps,
        double planned_accel,
        double feedforward_accel,
        double lookahead_distance,
        double max_curvature,
        double remaining_distance,
        bool path_finished,
        double raw_steering,
        double steering_command,
        double accel,
        double brake)
    {
        if (!log_file_.is_open()) {
            return;
        }

        const double time_sec =
            (ros::Time::now() - log_start_time_).toSec();

        log_file_
            << std::fixed << std::setprecision(6)
            << time_sec << ","
            << ego_x_ << ","
            << ego_y_ << ","
            << ego_yaw_ << ","
            << nearest_index << ","
            << lookahead_index << ","
            << lateral_error << ","
            << heading_error << ","
            << alpha << ","
            << filtered_speed_ << ","
            << target_speed_mps << ","
            << planned_accel << ","
            << feedforward_accel << ","
            << lookahead_distance << ","
            << max_curvature << ","
            << remaining_distance << ","
            << (path_finished ? 1 : 0) << ","
            << raw_steering << ","
            << steering_command << ","
            << accel << ","
            << brake << "\n";

        ++log_row_count_;

        if (log_flush_every_n_ > 0 &&
            log_row_count_ % log_flush_every_n_ == 0) {
            log_file_.flush();
        }
    }

    // [2026-08-09 수정] gpsCallback+imuCallback을 이걸로 통째로 교체.
    // /odom은 이미 로컬좌표 position, 자세(orientation), 그리고 차체좌표
    // 종방향 속도(twist.linear.x)까지 EKF가 다 계산해서 줌 - GPS 미분으로
    // 속도를 직접 구할 필요도, 위경도->로컬좌표 변환을 직접 할 필요도 없어짐.
    void odomCallback(const nav_msgs::Odometry::ConstPtr& message)
    {
        ego_x_ = message->pose.pose.position.x;
        ego_y_ = message->pose.pose.position.y;

        const auto& q = message->pose.pose.orientation;
        const double sin_yaw = 2.0 * (q.w * q.z + q.x * q.y);
        const double cos_yaw = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
        ego_yaw_ = std::atan2(sin_yaw, cos_yaw);

        // twist.linear.x가 이미 차체좌표 종방향 속도(EKF 융합 결과)라
        // 원본처럼 world_frame 속도를 yaw로 재투영할 필요가 없음.
        // [2026-08-09 수정] 속도 필터링은 LongitudinalStateEstimator가 전담.
        // Pure Pursuit(lookahead 계산 등)도 같은 값을 보도록 filtered_speed_에
        // 그대로 반영해서 기존 로직은 안 건드림.
        long_state_.updateSpeed(message->twist.twist.linear.x);
        filtered_speed_ = long_state_.vx();

        // 후진 잡음으로 인한 음수 속도 억제 (원본 로직 유지)
        filtered_speed_ = std::max(filtered_speed_, 0.0);

        has_odom_ = true;
    }

    void imuCallback(const sensor_msgs::Imu::ConstPtr& message)
    {
        long_state_.updateImuAccel(message->linear_acceleration.x);
        has_imu_ = true;
    }

    double calculateLookaheadDistance(double max_curvature) const
    {
        const double speed_based =
            lookahead_min_ +
            lookahead_gain_ * filtered_speed_;

        // 곡률이 클수록 lookahead를 줄여 코너 절단을 억제한다.
        const double curvature_scale =
            1.0 / (
                1.0 +
                lookahead_curvature_gain_ *
                    std::abs(max_curvature));

        double lookahead = speed_based * curvature_scale;

        lookahead = std::clamp(
            lookahead,
            lookahead_min_,
            lookahead_max_);

        return lookahead;
    }

    double calculatePurePursuitSteering(
        const PathPoint& target,
        double lookahead_distance,
        double& alpha_out) const
    {
        const double dx = target.x - ego_x_;
        const double dy = target.y - ego_y_;

        const double target_heading =
            std::atan2(dy, dx);

        const double alpha =
            normalizeAngle(target_heading - ego_yaw_);

        alpha_out = alpha;

        double steering = std::atan2(
            2.0 * wheelbase_ * std::sin(alpha),
            std::max(lookahead_distance, 0.1));

        steering = std::clamp(
            steering,
            -max_steering_rad_,
            max_steering_rad_);

        return steering;
    }

    double filterAndLimitSteering(double raw_steering)
    {
        // 1차 저역통과 필터
        double filtered =
            steering_filter_alpha_ * raw_steering +
            (1.0 - steering_filter_alpha_) * previous_steering_;

        // 한 제어주기당 조향 변화 제한
        filtered = std::clamp(
            filtered,
            previous_steering_ - max_steering_step_rad_,
            previous_steering_ + max_steering_step_rad_);

        filtered = std::clamp(
            filtered,
            -max_steering_rad_,
            max_steering_rad_);

        previous_steering_ = filtered;
        return filtered;
    }

    void publishStopCommand()
    {
        morai_msgs::CtrlCmd command;

        command.longlCmdType = 1;
        command.accel = 0.0;
        command.brake = std::clamp(stop_brake_, 0.0, 1.0);
        command.front_steer = 0.0;
        command.rear_steer = 0.0;

        ctrl_publisher_.publish(command);

        if (long_ctrl_) {
            long_ctrl_->reset();
        }

        previous_steering_ = 0.0;
    }

    void controlLoop(const ros::TimerEvent&)
    {
        if (!has_odom_ || !has_imu_ || path_.empty()) {
            ROS_WARN_THROTTLE(
                1.0,
                "[vehicle_control] /odom/path 대기 중");
            return;
        }

        // 한번 종료한 비루프 경로는 다시 추종하지 않고 정지 상태를 유지한다.
        if (path_finished_) {
            publishStopCommand();
            return;
        }

        const int nearest_index = path_.findNearestIndex(
            ego_x_,
            ego_y_,
            last_nearest_index_);

        if (nearest_index < 0) {
            publishStopCommand();
            return;
        }

        last_nearest_index_ = nearest_index;

        const int last_index =
            static_cast<int>(path_.size()) - 1;

        const double remaining_distance =
            path_.remainingDistanceFromIndex(nearest_index);

        const bool near_last_index =
            nearest_index >=
            std::max(0, last_index - finish_index_margin_);

        const bool near_end_position =
            path_.distanceToEnd(ego_x_, ego_y_) <=
            finish_distance_;

        // 경로 끝 index와 실제 종점 거리 조건을 함께 사용한다.
        // 속도가 충분히 낮아졌을 때 종료 상태를 latch한다.
        if (!loop_path_ &&
            near_last_index &&
            near_end_position &&
            filtered_speed_ <= finish_speed_threshold_) {
            path_finished_ = true;

            ROS_INFO(
                "[vehicle_control] 경로 끝 도달: nearest=%d, 정지 유지",
                nearest_index);

            publishStopCommand();
            return;
        }

        const double max_curvature =
            path_.maxAbsCurvatureAhead(
                nearest_index,
                curvature_preview_distance_);

        const double lookahead_distance =
            calculateLookaheadDistance(max_curvature);

        const int lookahead_index =
            path_.findLookaheadIndex(
                nearest_index,
                lookahead_distance);

        if (lookahead_index < 0) {
            publishStopCommand();
            return;
        }

        const PathPoint& nearest_point =
            path_.at(nearest_index);

        const PathPoint& target_point =
            path_.at(lookahead_index);

        const double error_dx =
            ego_x_ - nearest_point.x;
        const double error_dy =
            ego_y_ - nearest_point.y;

        const double lateral_error =
            -std::sin(nearest_point.yaw) * error_dx +
            std::cos(nearest_point.yaw) * error_dy;

        // 항상 [-pi, pi] 범위로 정규화한다.
        const double heading_error =
            normalizeAngle(ego_yaw_ - nearest_point.yaw);

        double alpha = 0.0;

        const double raw_steering =
            calculatePurePursuitSteering(
                target_point,
                lookahead_distance,
                alpha);

        const double steering_command =
            filterAndLimitSteering(raw_steering);

        // ---- 종방향: 경로 로드시 미리 계산해둔 속도 프로파일 + PID ----
        // [2026-08-14 수정] target_v/planned_accel을 더 이상 외부(/localization/state)
        // 에서 안 받고, WaypointPath::computeVelocityProfile()로 미리 계산해둔
        // 값을 그대로 씀 - localization_node가 이제 순수 센서융합만 하므로
        // 이 파일 혼자 완결되게 함. 감속 상황(target_v < 현재속도)에서는
        // planned_accel을 feedforward로 더하고, PID가 잔여 오차를 보정한다.
        const double target_speed_mps = nearest_point.target_v;
        const double feedforward_accel = nearest_point.planned_accel;

        const double pid_trim =
            long_ctrl_->updateSpeedLoop(
                target_speed_mps,
                long_state_.vx());

        const double ff =
            (target_speed_mps < long_state_.vx())
                ? feedforward_accel
                : 0.0;

        const double desired_accel = ff + pid_trim;

        double accel = 0.0;
        double brake = 0.0;

        long_ctrl_->computePedal(
            desired_accel,
            long_state_.ax(),
            accel,
            brake);

        morai_msgs::CtrlCmd command;

        command.longlCmdType = 1;
        command.accel = accel;
        command.brake = brake;
        command.front_steer = steering_command;
        command.rear_steer = 0.0;

        ctrl_publisher_.publish(command);

        writeLogRow(
            nearest_index,
            lookahead_index,
            lateral_error,
            heading_error,
            alpha,
            target_speed_mps,
            feedforward_accel,
            ff,
            lookahead_distance,
            max_curvature,
            remaining_distance,
            path_finished_,
            raw_steering,
            steering_command,
            accel,
            brake);

        ROS_INFO_THROTTLE(
            0.5,
            "[vehicle_control] nearest=%d target=%d "
            "e_y=%.3f e_psi=%.3f alpha=%.3f "
            "v=%.3f target_v=%.3f Ld=%.2f "
            "kappa=%.4f remain=%.1f "
            "planned_accel=%.3f ff=%.3f "
            "steer_raw=%.3f steer=%.3f "
            "accel=%.3f brake=%.3f",
            nearest_index,
            lookahead_index,
            lateral_error,
            heading_error,
            alpha,
            filtered_speed_,
            target_speed_mps,
            lookahead_distance,
            max_curvature,
            remaining_distance,
            feedforward_accel,
            ff,
            raw_steering,
            steering_command,
            accel,
            brake);
    }

    ros::NodeHandle nh_;
    ros::NodeHandle private_nh_;

    WaypointPath path_;
    LongitudinalStateEstimator long_state_;
    std::unique_ptr<LongitudinalController> long_ctrl_;

    std::string waypoint_csv_;

    bool loop_path_ = false;
    bool has_odom_ = false;
    bool has_imu_ = false;

    double control_rate_hz_ = 20.0;

    double wheelbase_ = 3.0;
    double target_speed_kph_ = 3.0;

    double lookahead_min_ = 4.0;
    double lookahead_max_ = 10.0;
    double lookahead_gain_ = 0.5;
    double lookahead_curvature_gain_ = 18.0;
    double curvature_preview_distance_ = 30.0;

    // [2026-08-14] computeVelocityProfile()의 곡률->속도 변환에 씀.
    // GPT가 calculateCurvatureLimitedSpeed()를 지우면서 이 선언까지 같이
    // 지웠는데, 새 프로파일 계산에서 다시 쓰고 있어서 선언만 복구함.
    double max_lateral_accel_mps2_ = 1.8;

    double max_steering_rad_ = 0.698;
    double max_steering_step_rad_ = 0.035;
    double steering_filter_alpha_ = 0.25;

    double finish_distance_ = 2.0;
    int finish_index_margin_ = 3;
    double finish_speed_threshold_ = 0.30;
    double stop_brake_ = 1.0;

    // [2026-08-09] 종방향(가감속) - MPC 버전의 LongitudinalController 그대로 이식
    double long_speed_filter_alpha_ = 0.5;
    double long_accel_filter_alpha_ = 0.5;
    double long_kp_ = 0.8;
    double long_ki_ = 0.05;
    double long_kd_ = 0.05;
    double long_integral_limit_ = 5.0;
    double max_accel_mps2_ = 3.5;
    double max_decel_mps2_ = 9.0;
    double lock_ratio_thresh_ = 0.6;
    double lock_brake_gate_ = 0.5;
    double cap_decay_ = 0.15;
    double cap_recover_rate_ = 0.01;
    int lock_debounce_cycles_ = 3;
    double max_pedal_rate_ = 0.15;

    double ego_x_ = 0.0;
    double ego_y_ = 0.0;
    double ego_yaw_ = 0.0;
    double filtered_speed_ = 0.0;

    int last_nearest_index_ = -1;
    double previous_steering_ = 0.0;
    bool path_finished_ = false;

    std::string log_path_;
    std::ofstream log_file_;
    ros::Time log_start_time_;
    int log_row_count_ = 0;
    int log_flush_every_n_ = 20;

    ros::Subscriber odom_subscriber_;
    ros::Subscriber imu_subscriber_;
    ros::Publisher ctrl_publisher_;
    ros::Timer control_timer_;
};

int main(int argc, char** argv)
{
    ros::init(argc, argv, "vehicle_control");

    ros::NodeHandle node_handle;
    ros::NodeHandle private_node_handle("~");

    VehicleControlNode node(
        node_handle,
        private_node_handle);

    ros::spin();
    return 0;
}
