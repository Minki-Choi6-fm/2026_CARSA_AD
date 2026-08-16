#include <ros/ros.h>
#include <nav_msgs/Odometry.h>
#include <sensor_msgs/Imu.h>
#include <morai_msgs/CtrlCmd.h>
#include <tf/tf.h>

#include <vector>
#include <cmath>
#include <string>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <limits>

struct PathPoint {
    double x;
    double y;
    double z;
};

class VehicleControllerROS1 {
public:
    VehicleControllerROS1(ros::NodeHandle& nh, ros::NodeHandle& pnh) 
        : nh_(nh), pnh_(pnh), is_odom_received_(false), current_path_idx_(0) 
    {
        // 1. 차량 물리 파라미터 로드
        pnh_.param<double>("wheelbase", wheelbase_, 3.000);              // 축거 (m)[cite: 1]
        pnh_.param<double>("max_steering_rad", max_steer_, 0.698);       // 최대 조향각 한계 (rad)[cite: 1]
        
        double control_rate_hz = 20.0;
        pnh_.param<double>("control_rate_hz", control_rate_hz, 20.0);    // 제어 주기 (Hz)[cite: 1]
        control_period_ = 1.0 / std::max(1.0, control_rate_hz);

        // 2. 횡방향 (Pure Pursuit) 파라미터
        pnh_.param<double>("lookahead_gain", k_ld_, 0.50);               // 속도 비례 주시거리 게인
        pnh_.param<double>("lookahead_min", min_ld_, 4.0);               // 최소 주시거리 (m)
        pnh_.param<double>("lookahead_max", max_ld_, 25.0);              // 고속 주시거리 상한 (m)

        // 3. 종방향 PID 게인
        pnh_.param<double>("long_ctrl/kp", kp_v_, 0.80);
        pnh_.param<double>("long_ctrl/ki", ki_v_, 0.05);
        pnh_.param<double>("long_ctrl/kd", kd_v_, 0.05);
        pnh_.param<double>("long_ctrl/integral_limit", integral_limit_, 5.0);

        // 4. 실시간 로컬 속도 계획 파라미터 (Online Local Horizon Planner)
        pnh_.param<double>("target_speed_kph", v_max_kmh_, 80.0);        // 최고 목표 속도 (km/h)
        pnh_.param<double>("v_min_kmh", v_min_kmh_, 15.0);               // 코너 최저 속도 (km/h)[cite: 1]
        pnh_.param<double>("max_lateral_accel", a_lat_max_, 3.0);        // 허용 횡가속도 (m/s^2)
        pnh_.param<double>("a_dec_max", a_dec_max_, 2.2);                // 감속도 한계 (m/s^2)
        pnh_.param<double>("horizon_distance", horizon_dist_, 120.0);    // 전방 실시간 감속 탐색 거리 (m)
        pnh_.param<double>("curvature_deadband", curvature_deadband_, 0.008); // R > 125m 감속 배제
        pnh_.param<int>("curvature_window_step", curv_step_, 10);        // 10m 매크로 곡률 스텝

        // 상태 변수 초기화
        error_integral_ = 0.0;
        prev_error_ = 0.0;
        current_x_ = 0.0;
        current_y_ = 0.0;
        current_yaw_ = 0.0;
        current_speed_ = 0.0;

        // 5. 경로 CSV 파일 로드 (좌표만 로드)
        std::string csv_path;
        if (!pnh_.getParam("waypoint_csv", csv_path)) {
            pnh_.param<std::string>("csv_path", csv_path, "path_smooth_closed.csv");
        }

        if (!loadPath(csv_path)) {
            ROS_ERROR("[VehicleController] Failed to load waypoint CSV: %s", csv_path.c_str());
        }

        // 6. ROS 통신 인터페이스 설정[cite: 1]
        sub_odom_ = nh_.subscribe("/odom", 1, &VehicleControllerROS1::odomCallback, this);
        sub_imu_  = nh_.subscribe("/imu", 1, &VehicleControllerROS1::imuCallback, this);
        pub_ctrl_ = nh_.advertise<morai_msgs::CtrlCmd>("/ctrl_cmd", 1);

        // 20Hz 타이머 루프[cite: 1]
        timer_ = nh_.createTimer(ros::Duration(control_period_), &VehicleControllerROS1::controlLoop, this);

        ROS_INFO("[VehicleController] Online Local Planner Initialized. Horizon: %.1fm, Max Speed: %.1f km/h",
                 horizon_dist_, v_max_kmh_);
    }

private:
    ros::NodeHandle nh_;
    ros::NodeHandle pnh_;

    ros::Subscriber sub_odom_;
    ros::Subscriber sub_imu_;
    ros::Publisher pub_ctrl_;
    ros::Timer timer_;

    double wheelbase_, max_steer_, control_period_;
    double k_ld_, min_ld_, max_ld_;
    double kp_v_, ki_v_, kd_v_, integral_limit_;
    double a_lat_max_, v_min_kmh_, v_max_kmh_, a_dec_max_;
    double horizon_dist_, curvature_deadband_;
    int curv_step_;
    double error_integral_, prev_error_;

    double current_x_, current_y_, current_yaw_, current_speed_;
    bool is_odom_received_;
    size_t current_path_idx_;

    std::vector<PathPoint> path_;

    static double normalizeAngle(double angle) {
        while (angle > M_PI) angle -= 2.0 * M_PI;
        while (angle < -M_PI) angle += 2.0 * M_PI;
        return angle;
    }

    bool loadPath(const std::string& filepath) {
        std::ifstream file(filepath);
        if (!file.is_open()) return false;

        path_.clear();
        std::string line;
        bool is_first_line = true;

        while (std::getline(file, line)) {
            if (line.empty()) continue;
            std::stringstream ss(line);
            std::string sx, sy, sz;
            if (std::getline(ss, sx, ',') && std::getline(ss, sy, ',') && std::getline(ss, sz, ',')) {
                if (is_first_line) {
                    is_first_line = false;
                    try {
                        std::stod(sx);
                    } catch (...) {
                        continue;
                    }
                }
                try {
                    PathPoint pt;
                    pt.x = std::stod(sx);
                    pt.y = std::stod(sy);
                    pt.z = std::stod(sz);
                    path_.push_back(pt);
                } catch (...) {
                    continue;
                }
            }
        }
        file.close();

        int n = static_cast<int>(path_.size());
        if (n < 3) {
            ROS_ERROR("[VehicleController] Insufficient waypoints (< 3).");
            return false;
        }

        ROS_INFO("[VehicleController] Successfully loaded %d waypoints into memory.", n);
        return true;
    }

    void odomCallback(const nav_msgs::Odometry::ConstPtr& msg) {
        current_x_ = msg->pose.pose.position.x;
        current_y_ = msg->pose.pose.position.y;

        tf::Quaternion q(
            msg->pose.pose.orientation.x,
            msg->pose.pose.orientation.y,
            msg->pose.pose.orientation.z,
            msg->pose.pose.orientation.w
        );
        tf::Matrix3x3 m(q);
        double roll, pitch;
        m.getRPY(roll, pitch, current_yaw_);

        // 종방향 속도(vx) 단독 피드백
        double vx = msg->twist.twist.linear.x;
        current_speed_ = std::max(0.0, vx);
        is_odom_received_ = true;
    }

    void imuCallback(const sensor_msgs::Imu::ConstPtr& msg) {
        (void)msg;
    }

    size_t findNearestIndex() {
        int n = static_cast<int>(path_.size());
        if (n == 0) return 0;

        const int search_window = 80;
        size_t best_idx = current_path_idx_;
        double min_dist_sq = std::numeric_limits<double>::max();

        for (int i = -search_window; i <= search_window; ++i) {
            int idx = ((static_cast<int>(current_path_idx_) + i) % n + n) % n;
            double dx = path_[idx].x - current_x_;
            double dy = path_[idx].y - current_y_;
            double dist_sq = dx * dx + dy * dy;

            if (dist_sq < min_dist_sq) {
                min_dist_sq = dist_sq;
                best_idx = static_cast<size_t>(idx);
            }
        }

        current_path_idx_ = best_idx;
        return best_idx;
    }

    // -------------------------------------------------------------
    // [실시간 전방 탐색 속도 계획 알고리즘 (Online Speed Planner)]
    // 매 제어 주기마다 전방 horizon_dist(120m)를 보고 목표 속도 즉시 역산
    // -------------------------------------------------------------
    double computeOnlineTargetSpeed(size_t nearest_idx) {
        int n = static_cast<int>(path_.size());
        if (n == 0) return v_min_kmh_ / 3.6;

        // 1) 전방 horizon_dist(120m)에 해당하는 경로점 인덱스 리스트 추출
        std::vector<size_t> local_indices;
        double accumulated_dist = 0.0;
        size_t curr = nearest_idx;
        local_indices.push_back(curr);

        while (accumulated_dist < horizon_dist_ && local_indices.size() < static_cast<size_t>(n)) {
            size_t next = (curr + 1) % n;
            double ds = std::hypot(path_[next].x - path_[curr].x, path_[next].y - path_[curr].y);
            accumulated_dist += ds;
            local_indices.push_back(next);
            curr = next;
        }

        int horizon_pts = static_cast<int>(local_indices.size());
        if (horizon_pts < 2) return v_max_kmh_ / 3.6;

        std::vector<double> v_profile(horizon_pts, 0.0);
        double v_min_ms = v_min_kmh_ / 3.6;
        double v_max_ms = v_max_kmh_ / 3.6;
        int step = std::max(1, curv_step_);

        // 2) 로컬 윈도우 포인트들에 대해 실시간 매크로 곡률 및 상한 속도 계산
        for (int k = 0; k < horizon_pts; ++k) {
            size_t global_k = local_indices[k];
            size_t prev_idx = (global_k - step + n) % n;
            size_t next_idx = (global_k + step) % n;

            double x1 = path_[prev_idx].x, y1 = path_[prev_idx].y;
            double x2 = path_[global_k].x,  y2 = path_[global_k].y;
            double x3 = path_[next_idx].x, y3 = path_[next_idx].y;

            double d1 = std::hypot(x2 - x1, y2 - y1);
            double d2 = std::hypot(x3 - x2, y3 - y2);
            double d3 = std::hypot(x3 - x1, y3 - y1);

            double area = 0.5 * std::abs(x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2));
            double denom = d1 * d2 * d3;
            double kappa = (denom > 1e-6) ? (4.0 * area / denom) : 0.0;

            if (kappa <= curvature_deadband_) {
                v_profile[k] = v_max_ms; // 고속도로 및 직선 구간
            } else {
                double v_curve = std::sqrt(a_lat_max_ / kappa);
                v_profile[k] = std::clamp(v_curve, v_min_ms, v_max_ms);
            }
        }

        // 3) 실시간 Backward Pass: 전방 끝점에서부터 현재 위치(k=0)로 감속 전파
        for (int k = horizon_pts - 2; k >= 0; --k) {
            size_t idx_curr = local_indices[k];
            size_t idx_next = local_indices[k + 1];
            double ds = std::hypot(path_[idx_next].x - path_[idx_curr].x, path_[idx_next].y - path_[idx_curr].y);
            
            double v_allow = std::sqrt(v_profile[k + 1] * v_profile[k + 1] + 2.0 * a_dec_max_ * ds);
            if (v_allow < v_profile[k]) {
                v_profile[k] = v_allow;
            }
        }

        // 현재 내 위치(k=0)에서 추종해야 할 실시간 목표 속도 반환
        return v_profile[0];
    }

    double computePurePursuitSteer(size_t nearest_idx) {
        size_t n = path_.size();
        if (n == 0) return 0.0;

        double lookahead_dist = std::clamp(min_ld_ + k_ld_ * current_speed_, min_ld_, max_ld_);

        size_t target_idx = nearest_idx;
        for (size_t i = 0; i < n; ++i) {
            size_t idx = (nearest_idx + i) % n;
            double dx = path_[idx].x - current_x_;
            double dy = path_[idx].y - current_y_;
            if (std::hypot(dx, dy) >= lookahead_dist) {
                target_idx = idx;
                break;
            }
        }

        double target_x = path_[target_idx].x;
        double target_y = path_[target_idx].y;

        double alpha = std::atan2(target_y - current_y_, target_x - current_x_) - current_yaw_;
        alpha = normalizeAngle(alpha);

        double steer = std::atan2(2.0 * wheelbase_ * std::sin(alpha), lookahead_dist);
        return std::clamp(steer, -max_steer_, max_steer_);
    }

    std::pair<double, double> computeLongitudinalControl(double target_speed) {
        double speed_error = target_speed - current_speed_;

        error_integral_ += speed_error * control_period_;
        error_integral_ = std::clamp(error_integral_, -integral_limit_, integral_limit_);

        double error_diff = (speed_error - prev_error_) / control_period_;
        prev_error_ = speed_error;

        double u = (kp_v_ * speed_error) + (ki_v_ * error_integral_) + (kd_v_ * error_diff);

        double accel = 0.0;
        double brake = 0.0;
        const double deadband = 0.03;

        if (u > deadband) {
            accel = std::clamp(u, 0.0, 1.0);
            brake = 0.0;
        } else if (u < -deadband) {
            accel = 0.0;
            brake = std::clamp(-u, 0.0, 1.0);
        }

        return {accel, brake};
    }

    void controlLoop(const ros::TimerEvent&) {
        if (!is_odom_received_ || path_.empty()) {
            return;
        }

        // 1. 현재 위치 최근접 경로점 인덱스 탐색
        size_t nearest_idx = findNearestIndex();

        // 2. 횡방향 조향각 산출
        double front_steer = computePurePursuitSteer(nearest_idx);

        // 3. 전방 120m 실시간 탐색을 통한 목표 속도 즉시 연산
        double target_speed = computeOnlineTargetSpeed(nearest_idx);
        auto [accel, brake] = computeLongitudinalControl(target_speed);

        // 4. /ctrl_cmd 메시지 발행[cite: 1]
        morai_msgs::CtrlCmd cmd;
        cmd.longlCmdType = 1;           // 종방향 제어 모드 고정[cite: 1]
        cmd.front_steer = front_steer;  // 전륜 조향각 (rad, +-0.698 범위)[cite: 1]
        cmd.rear_steer = 0.0;           // 후륜 조향 0 고정[cite: 1]
        cmd.accel = accel;              // 가속 페달 [0.0 ~ 1.0][cite: 1]
        cmd.brake = brake;              // 제동 페달 [0.0 ~ 1.0][cite: 1]

        pub_ctrl_.publish(cmd);
    }
};

int main(int argc, char** argv) {
    ros::init(argc, argv, "vehicle_control");
    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");

    VehicleControllerROS1 controller(nh, pnh);
    ros::spin();
    return 0;
}