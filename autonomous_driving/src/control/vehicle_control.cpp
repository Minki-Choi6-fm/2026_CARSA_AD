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
#include <Eigen/Dense>

struct PathPoint {
    double x;
    double y;
    double z;
    double yaw;             // 매크로 스무딩 경로 접선각 (rad)
    double signed_kappa;    // 부호 있는 곡률 (+: 좌, -: 우)
    double v_target;        // 목표 속도 (m/s)
};

// =============================================================================
// [지연 보상 및 안정화가 적용된 횡방향 MPC]
// =============================================================================
class KinematicMPC {
public:
    KinematicMPC() {
        wheelbase_ = 3.000;         // 축거 (m)
        dt_ = 0.05;                 // 20Hz 주기 (0.05초)
        Np_ = 20;                   // 예측 구간 (1.0초)

        q_ey_ = 2.0;                // 횡방향 오차 가중치
        q_epsi_ = 5.0;              // 헤딩 오차 가중치
        r_steer_ = 1.0;             // 조향각 크기 가중치
        r_slew_ = 40.0;             // 조향 변화율 가중치 (스네이킹 억제)

        max_steer_ = 0.698;         // 최대 조향각 한계 (+-40도)
        max_steer_step_ = 0.035;    // 스텝당 최대 조향 변화 한계 (0.7 rad/s)
        prev_steer_ = 0.0;
    }

    void setParameters(double wheelbase, int Np, double q_ey, double q_epsi,
                       double r_steer, double r_slew, double max_steer, double max_steer_step) {
        wheelbase_ = wheelbase;
        Np_ = Np;
        q_ey_ = q_ey;
        q_epsi_ = q_epsi;
        r_steer_ = r_steer;
        r_slew_ = r_slew;
        max_steer_ = max_steer;
        max_steer_step_ = max_steer_step;
    }

    double solve(double ey, double epsi, double vx, double signed_kappa) {
        vx = std::max(1.0, vx); // 0 나누기 방지 하한

        // 1. 기구학 상태공간 행렬
        Eigen::Matrix2d Ad;
        Ad << 1.0, vx * dt_,
              0.0, 1.0;

        Eigen::Vector2d Bd;
        Bd << 0.5 * (vx * vx / wheelbase_) * dt_ * dt_,
              (vx / wheelbase_) * dt_;

        const int nx = 2;
        const int Np = Np_;

        // 2. 예측 행렬 구성
        Eigen::MatrixXd M(nx * Np, nx);
        Eigen::MatrixXd Gamma(nx * Np, Np);
        Gamma.setZero();

        Eigen::Matrix2d A_pow = Eigen::Matrix2d::Identity();
        for (int i = 0; i < Np; ++i) {
            A_pow = A_pow * Ad;
            M.block<2, 2>(i * nx, 0) = A_pow;

            for (int j = 0; j <= i; ++j) {
                if (i == j) {
                    Gamma.block<2, 1>(i * nx, j) = Bd;
                } else {
                    Eigen::Matrix2d A_diff = Eigen::Matrix2d::Identity();
                    for (int k = 0; k < (i - j); ++k) {
                        A_diff = A_diff * Ad;
                    }
                    Gamma.block<2, 1>(i * nx, j) = A_diff * Bd;
                }
            }
        }

        // 3. 가중치 행렬
        Eigen::MatrixXd Q_bar(nx * Np, nx * Np);
        Q_bar.setZero();
        for (int i = 0; i < Np; ++i) {
            Q_bar(i * nx + 0, i * nx + 0) = q_ey_;
            Q_bar(i * nx + 1, i * nx + 1) = q_epsi_;
        }

        Eigen::MatrixXd R_bar = Eigen::MatrixXd::Identity(Np, Np) * r_steer_;

        // 조향 변화율 페널티
        Eigen::MatrixXd D = Eigen::MatrixXd::Identity(Np, Np);
        for (int i = 1; i < Np; ++i) {
            D(i, i - 1) = -1.0;
        }
        Eigen::MatrixXd Rd_bar = D.transpose() * (Eigen::MatrixXd::Identity(Np, Np) * r_slew_) * D;

        Eigen::VectorXd d_prev = Eigen::VectorXd::Zero(Np);
        d_prev(0) = prev_steer_;
        Eigen::VectorXd f_delta = - D.transpose() * (Eigen::MatrixXd::Identity(Np, Np) * r_slew_) * d_prev;

        // 4. QP 비용 함수 헤시안 및 그래디언트
        Eigen::MatrixXd H = Gamma.transpose() * Q_bar * Gamma + R_bar + Rd_bar;
        H = 0.5 * (H + H.transpose());

        Eigen::Vector2d x0;
        x0 << ey, epsi;
        Eigen::VectorXd f = Gamma.transpose() * Q_bar * M * x0 + f_delta;

        // 5. 고속 해석해 산출
        Eigen::VectorXd U = - H.ldlt().solve(f);

        // 6. 부호 있는 곡률 피드포워드 (좌: +, 우: -)
        double steer_ff = std::atan(wheelbase_ * signed_kappa);
        double target_steer = std::clamp(U(0) + steer_ff, -max_steer_, max_steer_);

        // 7. 하드웨어 레이트 리미터
        double delta_steer = std::clamp(target_steer - prev_steer_, -max_steer_step_, max_steer_step_);
        double final_steer = std::clamp(prev_steer_ + delta_steer, -max_steer_, max_steer_);

        prev_steer_ = final_steer;
        return final_steer;
    }

private:
    double wheelbase_, dt_;
    int Np_;
    double q_ey_, q_epsi_, r_steer_, r_slew_;
    double max_steer_, max_steer_step_, prev_steer_;
};

// =============================================================================
// [메인 ROS 제어 노드]
// =============================================================================
class VehicleControllerNode {
public:
    VehicleControllerNode(ros::NodeHandle& nh, ros::NodeHandle& pnh)
        : nh_(nh), pnh_(pnh), is_odom_received_(false), current_path_idx_(0),
          current_yaw_rate_(0.0)
    {
        // 1. 차량 및 MPC 파라미터 로드
        double wheelbase = 3.0;
        pnh_.param<double>("wheelbase", wheelbase, 3.0);
        
        double max_steer = 0.698;
        pnh_.param<double>("max_steering_rad", max_steer, 0.698);

        double max_steer_step = 0.035;
        pnh_.param<double>("max_steering_step_rad", max_steer_step, 0.035);

        int Np = 20;
        double q_ey = 2.0, q_epsi = 5.0, r_steer = 1.0, r_slew = 40.0;
        pnh_.param<int>("mpc/Np", Np, 20);
        pnh_.param<double>("mpc/q_ey", q_ey, 2.0);
        pnh_.param<double>("mpc/q_epsi", q_epsi, 5.0);
        pnh_.param<double>("mpc/r_steer", r_steer, 1.0);
        pnh_.param<double>("mpc/r_slew", r_slew, 40.0);

        mpc_.setParameters(wheelbase, Np, q_ey, q_epsi, r_steer, r_slew, max_steer, max_steer_step);

        // 액추에이터 지연 보상 시간 (초, 기본 0.12초 = 약 2.5스텝 지연 보상)
        pnh_.param<double>("delay_compensation_sec", delay_comp_sec_, 0.12);

        // 종방향 파라미터
        pnh_.param<double>("long_ctrl/kp", kp_v_, 0.80);
        pnh_.param<double>("long_ctrl/ki", ki_v_, 0.05);
        pnh_.param<double>("long_ctrl/kd", kd_v_, 0.05);
        pnh_.param<double>("long_ctrl/integral_limit", integral_limit_, 5.0);

        pnh_.param<double>("target_speed_kph", v_general_kmh_, 60.0);
        pnh_.param<double>("highway_speed_kph", v_highway_kmh_, 100.0);
        pnh_.param<double>("v_min_kmh", v_min_kmh_, 15.0);
        pnh_.param<double>("max_lateral_accel", a_lat_max_, 3.2);
        pnh_.param<double>("a_dec_max", a_dec_max_, 2.5);
        pnh_.param<double>("a_acc_max", a_acc_max_, 2.2);

        pnh_.param<int>("highway_start_idx", hw_start_idx_, 2230);
        pnh_.param<int>("highway_end_idx", hw_end_idx_, 3660);

        control_period_ = 0.05;
        error_integral_ = 0.0;
        prev_speed_error_ = 0.0;
        current_x_ = 0.0;
        current_y_ = 0.0;
        current_yaw_ = 0.0;
        current_speed_ = 0.0;

        // 2. CSV 경로 로드
        std::string csv_path;
        if (!pnh_.getParam("waypoint_csv", csv_path)) {
            pnh_.param<std::string>("csv_path", csv_path, "path_smooth_closed.csv");
        }

        if (!loadPathAndGenerateProfile(csv_path)) {
            ROS_ERROR("[VehicleController] CSV Load Failed: %s", csv_path.c_str());
        }

        // 3. ROS 인터페이스
        sub_odom_ = nh_.subscribe("/odom", 1, &VehicleControllerNode::odomCallback, this);
        sub_imu_  = nh_.subscribe("/imu", 1, &VehicleControllerNode::imuCallback, this);
        pub_ctrl_ = nh_.advertise<morai_msgs::CtrlCmd>("/ctrl_cmd", 1);

        timer_ = nh_.createTimer(ros::Duration(control_period_), &VehicleControllerNode::controlLoop, this);
        ROS_INFO("[VehicleController] Delay-Compensated MPC Running at 20Hz.");
    }

private:
    ros::NodeHandle nh_;
    ros::NodeHandle pnh_;

    ros::Subscriber sub_odom_;
    ros::Subscriber sub_imu_;
    ros::Publisher pub_ctrl_;
    ros::Timer timer_;

    KinematicMPC mpc_;

    double control_period_, delay_comp_sec_;
    double kp_v_, ki_v_, kd_v_, integral_limit_;
    double v_general_kmh_, v_highway_kmh_, v_min_kmh_;
    double a_lat_max_, a_dec_max_, a_acc_max_;
    int hw_start_idx_, hw_end_idx_;

    double error_integral_, prev_speed_error_;
    double current_x_, current_y_, current_yaw_, current_speed_, current_yaw_rate_;
    bool is_odom_received_;
    size_t current_path_idx_;

    std::vector<PathPoint> path_;

    static double normalizeAngle(double angle) {
        while (angle > M_PI) angle -= 2.0 * M_PI;
        while (angle < -M_PI) angle += 2.0 * M_PI;
        return angle;
    }

    bool loadPathAndGenerateProfile(const std::string& filepath) {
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
                    try { std::stod(sx); } catch (...) { continue; }
                }
                try {
                    PathPoint pt;
                    pt.x = std::stod(sx);
                    pt.y = std::stod(sy);
                    pt.z = std::stod(sz);
                    pt.yaw = 0.0;
                    pt.signed_kappa = 0.0;
                    pt.v_target = 0.0;
                    path_.push_back(pt);
                } catch (...) { continue; }
            }
        }
        file.close();

        int n = static_cast<int>(path_.size());
        if (n < 3) return false;

        // 1) 10m 매크로 윈도우 기반 평활화 접선각 및 곡률 계산
        const int step = 10;
        for (int i = 0; i < n; ++i) {
            int prev_idx = (i - step + n) % n;
            int next_idx = (i + step) % n;

            double x1 = path_[prev_idx].x, y1 = path_[prev_idx].y;
            double x2 = path_[i].x,        y2 = path_[i].y;
            double x3 = path_[next_idx].x, y3 = path_[next_idx].y;

            // 평활화된 헤딩 각도
            path_[i].yaw = std::atan2(y3 - y1, x3 - x1);

            // 외적 기반 부호 있는 곡률
            double dx1 = x2 - x1, dy1 = y2 - y1;
            double dx2 = x3 - x2, dy2 = y3 - y2;
            double cross = dx1 * dy2 - dy1 * dx2;
            double d1 = std::hypot(dx1, dy1);
            double d2 = std::hypot(dx2, dy2);
            double d3 = std::hypot(x3 - x1, y3 - y1);
            double denom = d1 * d2 * d3;
            path_[i].signed_kappa = (denom > 1e-6) ? (2.0 * cross / denom) : 0.0;
        }

        // 2) 속도 프로파일 생성
        double v_gen_ms = v_general_kmh_ / 3.6;
        double v_hw_ms = v_highway_kmh_ / 3.6;
        double v_min_ms = v_min_kmh_ / 3.6;
        const double deadband = 0.008;

        for (int i = 0; i < n; ++i) {
            double v_limit = (i >= hw_start_idx_ && i <= hw_end_idx_) ? v_hw_ms : v_gen_ms;
            double kappa_mag = std::abs(path_[i].signed_kappa);
            if (kappa_mag <= deadband) {
                path_[i].v_target = v_limit;
            } else {
                double v_curve = std::sqrt(a_lat_max_ / kappa_mag);
                path_[i].v_target = std::clamp(v_curve, v_min_ms, v_limit);
            }
        }

        // 3) Backward Pass
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = n - 1; i >= 0; --i) {
                int next_idx = (i + 1) % n;
                double ds = std::hypot(path_[next_idx].x - path_[i].x, path_[next_idx].y - path_[i].y);
                double v_allow = std::sqrt(path_[next_idx].v_target * path_[next_idx].v_target + 2.0 * a_dec_max_ * ds);
                if (v_allow < path_[i].v_target) {
                    path_[i].v_target = v_allow;
                }
            }
        }

        // 4) Forward Pass
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < n; ++i) {
                int prev_idx = (i - 1 + n) % n;
                double ds = std::hypot(path_[i].x - path_[prev_idx].x, path_[i].y - path_[prev_idx].y);
                double v_allow = std::sqrt(path_[prev_idx].v_target * path_[prev_idx].v_target + 2.0 * a_acc_max_ * ds);
                if (v_allow < path_[i].v_target) {
                    path_[i].v_target = v_allow;
                }
            }
        }

        ROS_INFO("[VehicleController] %d Waypoints loaded. Profile ready (Highway: %.1f km/h).", n, v_highway_kmh_);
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

        double vx = msg->twist.twist.linear.x;
        current_speed_ = std::max(0.0, vx);
        is_odom_received_ = true;
    }

    void imuCallback(const sensor_msgs::Imu::ConstPtr& msg) {
        current_yaw_rate_ = msg->angular_velocity.z;
    }

    size_t findNearestIndex(double query_x, double query_y) {
        int n = static_cast<int>(path_.size());
        if (n == 0) return 0;

        const int search_window = 80;
        size_t best_idx = current_path_idx_;
        double min_dist_sq = std::numeric_limits<double>::max();

        for (int i = -search_window; i <= search_window; ++i) {
            int idx = ((static_cast<int>(current_path_idx_) + i) % n + n) % n;
            double dx = path_[idx].x - query_x;
            double dy = path_[idx].y - query_y;
            double dist_sq = dx * dx + dy * dy;

            if (dist_sq < min_dist_sq) {
                min_dist_sq = dist_sq;
                best_idx = static_cast<size_t>(idx);
            }
        }

        current_path_idx_ = best_idx;
        return best_idx;
    }

    std::pair<double, double> computeLongitudinalControl(double target_speed) {
        double speed_error = target_speed - current_speed_;

        error_integral_ += speed_error * control_period_;
        error_integral_ = std::clamp(error_integral_, -integral_limit_, integral_limit_);

        double error_diff = (speed_error - prev_speed_error_) / control_period_;
        prev_speed_error_ = speed_error;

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
        if (!is_odom_received_ || path_.empty()) return;

        // 1. [액추에이터 지연 보상] 현재 속도/요레이트 기준 전방 예측 위치 산출
        double x_pred = current_x_ + current_speed_ * delay_comp_sec_ * std::cos(current_yaw_);
        double y_pred = current_y_ + current_speed_ * delay_comp_sec_ * std::sin(current_yaw_);
        double yaw_pred = current_yaw_ + current_yaw_rate_ * delay_comp_sec_;

        // 2. 예측 위치 기준 최근접 경로점 인덱스 탐색
        size_t idx = findNearestIndex(x_pred, y_pred);

        // 3. 프레네 횡방향 및 헤딩 오차 계산
        double dx = x_pred - path_[idx].x;
        double dy = y_pred - path_[idx].y;
        double psi_r = path_[idx].yaw;

        double ey = -std::sin(psi_r) * dx + std::cos(psi_r) * dy;
        double epsi = normalizeAngle(yaw_pred - psi_r);

        // 4. MPC 조향각 계산
        double front_steer = mpc_.solve(ey, epsi, current_speed_, path_[idx].signed_kappa);

        // 5. 종방향 가감속 지령 계산
        double target_speed = path_[idx].v_target;
        auto [accel, brake] = computeLongitudinalControl(target_speed);

        // 6. /ctrl_cmd 메시지 발행
        morai_msgs::CtrlCmd cmd;
        cmd.longlCmdType = 1;
        cmd.front_steer = front_steer;
        cmd.rear_steer = 0.0;
        cmd.accel = accel;
        cmd.brake = brake;

        pub_ctrl_.publish(cmd);
    }
};

int main(int argc, char** argv) {
    ros::init(argc, argv, "vehicle_control");
    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");

    VehicleControllerNode node(nh, pnh);
    ros::spin();
    return 0;
}