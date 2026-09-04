#include <ros/ros.h>

#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>

#include <sensor_msgs/Imu.h>
#include <std_msgs/Float64.h>

#include <ros/transport_hints.h>

#include <morai_msgs/CtrlCmd.h>

#include <tf/tf.h>

#include <vector>
#include <cmath>
#include <string>
#include <fstream>
#include <sstream>
#include <limits>
#include <algorithm>

// ============================================================================
// Path Point
// ============================================================================
struct PathPoint
{
    double x;
    double y;
    double z;
    double yaw;

    // smoothing 전 원본 곡률
    double raw_kappa = 0.0;
    // 경로의 부호 있는 곡률 [1/m]
    // + : 좌회전
    // - : 우회전
    // 0에 가까움 : 직선
    double signed_kappa = 0.0;
};

// ============================================================================
// Vehicle Controller
// ============================================================================
class VehicleControllerNode
{
public:
    VehicleControllerNode(
        ros::NodeHandle &nh,
        ros::NodeHandle &pnh)
        : nh_(nh),
          pnh_(pnh),
          is_odom_received_(false),
          is_imu_received_(false),
          current_path_idx_(0)
    {
        // ====================================================================
        // 1. Vehicle Parameters
        // ====================================================================

        // Hyundai Ioniq 5
        // Wheelbase = 3.0 m
        pnh_.param<double>(
            "wheelbase",
            wheelbase_,
            3.0);

        // MORAI Max Wheel Angle = 40 deg
        //
        // 40 deg = 0.698 rad
        pnh_.param<double>(
            "max_steering_rad",
            max_steer_,
            0.698);

        // ====================================================================
        // 2. Reference Speed
        // ====================================================================

        // Basic controller:
        // 목표속도는 일정하게 사용
        pnh_.param<double>(
            "reference_speed_kph",
            reference_speed_kph_,
            55.0);

        // ====================================================================
        // 3. Pure Pursuit Parameters
        // ====================================================================

        // 처음에는 고정 Look-ahead Distance 사용
        //
        // Adaptive look-ahead는 이후에 추가
        pnh_.param<double>(
            "lookahead_distance",
            lookahead_distance_,
            3.0);

        // --------------------------------------------------------------------
        // Curvature-based Adaptive Look-ahead
        //
        // waypoint 곡률 분포 기준:
        // |kappa| < 0.01        -> 직선/거의 직선 -> Ld = 7.0 m
        // 0.01 <= |kappa| < 0.05 -> 일반 곡선      -> Ld = 5.0 m
        // |kappa| >= 0.05       -> 큰 곡률 구간    -> Ld = 3.0 m
        //
        // 현재 위치부터 preview_distance만큼 앞쪽 경로를 확인하고,
        // 그 구간의 max |kappa|를 이용해서 Look-ahead를 결정한다.
        // --------------------------------------------------------------------
        pnh_.param<double>(
            "lookahead/straight_kappa_threshold",
            straight_kappa_threshold_,
            0.01);

        pnh_.param<double>(
            "lookahead/sharp_kappa_threshold",
            sharp_kappa_threshold_,
            0.05);

        // Hysteresis 폭
        //
        // straight <-> curve:
        //   직선 -> 일반곡선 : 0.01 + 0.002 = 0.012
        //   일반곡선 -> 직선 : 0.01 - 0.002 = 0.008
        //
        // curve <-> sharp:
        //   일반곡선 -> 급곡선 : 0.05 + 0.005 = 0.055
        //   급곡선 -> 일반곡선 : 0.05 - 0.005 = 0.045
        pnh_.param<double>(
            "lookahead/straight_kappa_hysteresis",
            straight_kappa_hysteresis_,
            0.002);

        pnh_.param<double>(
            "lookahead/sharp_kappa_hysteresis",
            sharp_kappa_hysteresis_,
            0.005);

        pnh_.param<double>(
            "lookahead/straight_distance",
            straight_lookahead_,
            16.0);

        pnh_.param<double>(
            "lookahead/curve_distance",
            curve_lookahead_,
            8.75);

        pnh_.param<double>(
            "lookahead/sharp_distance",
            sharp_lookahead_,
            3.5);

        pnh_.param<double>(
            "lookahead/rate_up",
            lookahead_rate_up_,
            2.5); // Ld 증가 최대 속도 [m/s]

        pnh_.param<double>(
            "lookahead/rate_down",
            lookahead_rate_down_,
            6); // Ld 감소 최대 속도 [m/s]

        // 시작 시 직선 기준으로 초기화
        filtered_lookahead_ =
            straight_lookahead_;

        pnh_.param<double>(
            "lookahead/preview_distance",
            curvature_preview_distance_,
            22.0);

        // ====================================================================
        // 4. PID Parameters
        // ====================================================================

        pnh_.param<double>(
            "pid/kp",
            kp_,
            0.55);

        pnh_.param<double>(
            "pid/ki",
            ki_,
            0.05);

        pnh_.param<double>(
            "pid/kd",
            kd_,
            0.1);

        pnh_.param<double>(
            "pid/integral_limit",
            integral_limit_,
            5.0);

        // ====================================================================
        // 5. Control Rate
        // ====================================================================

        double control_rate_hz;

        pnh_.param<double>(
            "control_rate_hz",
            control_rate_hz,
            30.0);

        control_period_ =
            1.0 /
            std::max(
                control_rate_hz,
                1.0);

        // ====================================================================
        // 6. State Initialization
        // ====================================================================

        current_x_ = 0.0;
        current_y_ = 0.0;
        current_z_ = 0.0;

        current_yaw_ = 0.0;

        current_speed_ = 0.0;

        current_yaw_rate_ = 0.0;

        integral_error_ = 0.0;
        prev_speed_error_ = 0.0;
        filtered_steering_ = 0.0;
        steering_filter_initialized_ = false;

        pnh_.param<double>(
            "steering_lpf_alpha",
            steering_lpf_alpha_,
            0.4);
        // ====================================================================
        // 7. Load Waypoint CSV
        // ====================================================================

        std::string csv_path;

        pnh_.param<std::string>(
            "waypoint_csv",
            csv_path,
            "/root/catkin_ws/src/autonomous_driving/path/path_smooth_closed.csv");

        if (!loadPath(csv_path))
        {
            ROS_FATAL(
                "[vehicle_control] Failed to load waypoint CSV: %s",
                csv_path.c_str());

            ros::shutdown();
            return;
        }
        // waypoint 전체의 경로 곡률 계산
        calculatePathCurvature();
        // ====================================================================
        // CSV Logging
        // ====================================================================

        std::string log_path;

        pnh_.param<std::string>(
            "log_csv_path",
            log_path,
            "/root/catkin_ws/basic_controller_log.csv");

        csv_log_.open(log_path);

        if (!csv_log_.is_open())
        {
            ROS_WARN(
                "[LOG] Cannot open CSV log: %s",
                log_path.c_str());
        }
        else
        {
            csv_log_
                << "time,"
                << "nearest_idx,"
                << "target_idx,"
                << "x,"
                << "y,"
                << "z,"
                << "yaw,"
                << "lateral_error_m,"
                << "heading_error_rad,"
                << "speed_kph,"
                << "target_x,"
                << "target_y,"
                << "lookahead_distance,"
                << "alpha,"
                << "raw_curvature,"
                << "path_curvature,"
                << "steering_pp,"
                << "steering_heading,"
                << "steering_lateral,"
                << "steering_rad,"
                << "steering_deg,"
                << "accel,"
                << "brake,"
                << "yaw_rate,"
                << "path_source,"
                << "speed_source"
                << std::endl;

            log_start_time_ = ros::Time::now();

            ROS_INFO(
                "[LOG] Saving CSV to: %s",
                log_path.c_str());
        }

        // ====================================================================
        // 8. ROS Subscriber
        // ====================================================================

        sub_odom_ =
            nh_.subscribe(
                "/odom",
                1,
                &VehicleControllerNode::odomCallback,
                this);

        sub_imu_ =
            nh_.subscribe(
                "/imu",
                1,
                &VehicleControllerNode::imuCallback,
                this);

        sub_lattice_path_ =
            nh_.subscribe(
                "/lattice_path",
                1,
                &VehicleControllerNode::latticePathCallback,
                this);

        sub_target_velocity_ =
            nh_.subscribe(
                "/target_velocity",
                1,
                &VehicleControllerNode::targetVelocityCallback,
                this);

        // ====================================================================
        // 9. ROS Publisher
        // ====================================================================

        pub_ctrl_ =
            nh_.advertise<morai_msgs::CtrlCmd>(
                "/ctrl_cmd",
                1);

        // ====================================================================
        // 10. Control Timer
        // ====================================================================

        timer_ =
            nh_.createTimer(
                ros::Duration(control_period_),
                &VehicleControllerNode::controlLoop,
                this);

        // ====================================================================
        // Startup Log
        // ====================================================================

        ROS_INFO("======================================================");
        ROS_INFO(" Basic PID + Pure Pursuit Controller");
        ROS_INFO("======================================================");

        ROS_INFO(
            "Waypoint count       : %zu",
            path_.size());

        ROS_INFO(
            "Wheelbase            : %.3f m",
            wheelbase_);

        ROS_INFO(
            "Max steering         : %.3f rad (%.2f deg)",
            max_steer_,
            max_steer_ * 180.0 / M_PI);

        ROS_INFO(
            "Reference speed      : %.2f km/h",
            reference_speed_kph_);

        ROS_INFO(
            "Look-ahead distance  : %.2f m",
            lookahead_distance_);

        ROS_INFO(
            "PID                  : Kp=%.3f Ki=%.3f Kd=%.3f",
            kp_,
            ki_,
            kd_);

        ROS_INFO(
            "Control rate         : %.2f Hz",
            control_rate_hz);

        ROS_INFO("======================================================");
    }

private:
    // ========================================================================
    // ROS
    // ========================================================================

    ros::NodeHandle nh_;
    ros::NodeHandle pnh_;

    ros::Subscriber sub_odom_;
    ros::Subscriber sub_imu_;

    ros::Subscriber sub_lattice_path_;
    ros::Subscriber sub_target_velocity_;

    ros::Publisher pub_ctrl_;
    ros::Timer timer_;

    // ========================================================================
    // CSV Logging
    // ========================================================================
    std::ofstream csv_log_;
    ros::Time log_start_time_;

    // ========================================================================
    // Path
    // ========================================================================

    std::vector<PathPoint> path_;
    // Planning에서 들어오는 lattice path
    std::vector<PathPoint> lattice_path_;

    size_t current_path_idx_;

    // ========================================================================
    // Vehicle Parameters
    // ========================================================================

    double wheelbase_;

    double max_steer_;

    // ========================================================================
    // Longitudinal Parameters
    // ========================================================================

    double reference_speed_kph_;

    // ========================================================================
    // Pure Pursuit Parameters
    // ========================================================================

    double lookahead_distance_;

    // Curvature-based Adaptive Look-ahead Parameters
    double straight_kappa_threshold_;
    double sharp_kappa_threshold_;

    // Hysteresis 폭
    double straight_kappa_hysteresis_;
    double sharp_kappa_hysteresis_;

    // 현재 Look-ahead 구간 상태
    enum LookaheadRegion
    {
        LOOKAHEAD_STRAIGHT = 0,
        LOOKAHEAD_CURVE = 1,
        LOOKAHEAD_SHARP = 2
    };

    LookaheadRegion lookahead_region_ = LOOKAHEAD_STRAIGHT;

    double straight_lookahead_;
    double curve_lookahead_;
    double sharp_lookahead_;

    double curvature_preview_distance_;
    double filtered_lookahead_;

    double lookahead_rate_up_;
    double lookahead_rate_down_;

    // ========================================================================
    // PID Parameters
    // ========================================================================

    double kp_;
    double ki_;
    double kd_;

    double integral_limit_;

    double integral_error_;
    double prev_speed_error_;

    double control_period_;

    // ========================================================================
    // Current Vehicle State
    // ========================================================================

    double current_x_;
    double current_y_;
    double current_z_;

    double current_yaw_;

    double current_speed_;

    double current_yaw_rate_;

    double filtered_steering_;
    double steering_lpf_alpha_;
    bool steering_filter_initialized_;

    bool is_odom_received_;
    bool is_imu_received_;

    // 가장 최근에 받은 lattice path 전체 저장
    nav_msgs::Path latest_lattice_path_;

    // behavior_fsm이 보내는 목표 속도
    // 단위: m/s
    double target_velocity_mps_ = 0.0;

    // planning 데이터가 한 번이라도 들어왔는지 확인
    bool is_lattice_path_received_ = false;
    bool is_target_velocity_received_ = false;

    // 마지막으로 데이터가 들어온 시간
    // 나중에 timeout / fallback 판단에 사용
    ros::Time last_lattice_path_time_;
    ros::Time last_target_velocity_time_;

    // ========================================================================
    // Utility
    // ========================================================================

    static double normalizeAngle(
        double angle)
    {
        while (angle > M_PI)
        {
            angle -= 2.0 * M_PI;
        }

        while (angle < -M_PI)
        {
            angle += 2.0 * M_PI;
        }

        return angle;
    }

    static double clampValue(
        double value,
        double min_value,
        double max_value)
    {
        return std::max(
            min_value,
            std::min(
                value,
                max_value));
    }

    // ========================================================================
    // Load Waypoint CSV
    //
    // CSV format:
    //
    // x, y, z, yaw
    //
    // yaw unit = rad
    // ========================================================================

    bool loadPath(
        const std::string &filepath)
    {
        std::ifstream file(filepath);

        if (!file.is_open())
        {
            ROS_ERROR(
                "[PATH] Cannot open waypoint CSV: %s",
                filepath.c_str());

            return false;
        }

        path_.clear();

        std::string line;

        while (std::getline(file, line))
        {
            if (line.empty())
            {
                continue;
            }

            std::stringstream ss(line);

            std::string sx;
            std::string sy;
            std::string sz;
            std::string syaw;

            if (!std::getline(ss, sx, ','))
            {
                continue;
            }

            if (!std::getline(ss, sy, ','))
            {
                continue;
            }

            if (!std::getline(ss, sz, ','))
            {
                continue;
            }

            if (!std::getline(ss, syaw, ','))
            {
                continue;
            }

            try
            {
                PathPoint point;

                point.x =
                    std::stod(sx);

                point.y =
                    std::stod(sy);

                point.z =
                    std::stod(sz);

                point.yaw =
                    normalizeAngle(
                        std::stod(syaw));

                path_.push_back(point);
            }
            catch (...)
            {
                // CSV header가 있으면 자동으로 여기서 무시됨
                continue;
            }
        }

        file.close();

        if (path_.size() < 2)
        {
            ROS_ERROR(
                "[PATH] Not enough waypoint data.");

            return false;
        }

        ROS_INFO(
            "[PATH] Loaded %zu waypoints from %s",
            path_.size(),
            filepath.c_str());

        return true;
    }
    // ========================================================================
    // 경로 곡률 계산
    //
    // 연속된 3개의 waypoint를 이용해서
    // 각 waypoint의 부호 있는 곡률을 계산한다.
    //
    // signed_kappa > 0 : 좌회전
    // signed_kappa < 0 : 우회전
    // signed_kappa ≈ 0 : 직선
    //
    // 단위 : [1/m]
    // ========================================================================

    void calculatePathCurvature()
    {
        // 최소 3개의 waypoint가 있어야 곡률 계산 가능
        if (path_.size() < 3)
        {
            return;
        }

        // 첫 번째 점과 마지막 점은
        // 양쪽 점을 모두 사용할 수 없으므로 일단 0으로 설정
        path_.front().signed_kappa = 0.0;
        path_.back().signed_kappa = 0.0;

        for (size_t i = 1; i + 1 < path_.size(); ++i)
        {
            // 이전 waypoint
            const double x1 = path_[i - 1].x;
            const double y1 = path_[i - 1].y;

            // 현재 waypoint
            const double x2 = path_[i].x;
            const double y2 = path_[i].y;

            // 다음 waypoint
            const double x3 = path_[i + 1].x;
            const double y3 = path_[i + 1].y;

            // 이전 점 -> 현재 점 벡터
            const double dx1 = x2 - x1;
            const double dy1 = y2 - y1;

            // 현재 점 -> 다음 점 벡터
            const double dx2 = x3 - x2;
            const double dy2 = y3 - y2;

            // 세 점 사이 거리
            const double a = std::hypot(x2 - x1, y2 - y1);
            const double b = std::hypot(x3 - x2, y3 - y2);
            const double c = std::hypot(x3 - x1, y3 - y1);

            // 점 사이 거리가 너무 작으면
            // 0으로 나누는 문제 방지
            if (a < 1e-6 || b < 1e-6 || c < 1e-6)
            {
                path_[i].signed_kappa = 0.0;
                continue;
            }

            // 2차원 외적
            // 부호를 이용해서 좌/우회전 방향 구분
            const double cross =
                dx1 * dy2 -
                dy1 * dx2;

            // 세 점을 지나는 원을 이용한 signed curvature 계산
            path_[i].raw_kappa =
                2.0 * cross /
                (a * b * c);

            // 처음에는 원본 곡률을 그대로 복사
            path_[i].signed_kappa =
                path_[i].raw_kappa;
        }
        const int window_radius = 5;

        std::vector<double> original_kappa(path_.size());

        for (size_t i = 0; i < path_.size(); ++i)
        {
            original_kappa[i] = path_[i].signed_kappa;
        }

        for (size_t i = 0; i < path_.size(); ++i)
        {
            double sum = 0.0;
            int count = 0;

            const int start_idx =
                std::max(
                    0,
                    static_cast<int>(i) - window_radius);

            const int end_idx =
                std::min(
                    static_cast<int>(path_.size()) - 1,
                    static_cast<int>(i) + window_radius);

            for (int j = start_idx; j <= end_idx; ++j)
            {
                sum += original_kappa[j];
                count++;
            }

            if (count > 0)
            {
                path_[i].signed_kappa =
                    sum / static_cast<double>(count);
            }
        }
        ROS_INFO("[PATH] 경로 곡률 계산 완료.");
    }
    // ========================================================================
    // Odometry Callback
    //
    // 차량 위치 기준:
    // Rear Axle Center
    // ========================================================================

    void odomCallback(
        const nav_msgs::Odometry::ConstPtr &msg)
    {
        // --------------------------------------------------------------------
        // Position
        // --------------------------------------------------------------------

        current_x_ =
            msg->pose.pose.position.x;

        current_y_ =
            msg->pose.pose.position.y;

        current_z_ =
            msg->pose.pose.position.z;

        // --------------------------------------------------------------------
        // Quaternion -> Yaw
        // --------------------------------------------------------------------

        tf::Quaternion q(
            msg->pose.pose.orientation.x,
            msg->pose.pose.orientation.y,
            msg->pose.pose.orientation.z,
            msg->pose.pose.orientation.w);

        tf::Matrix3x3 m(q);

        double roll;
        double pitch;

        m.getRPY(
            roll,
            pitch,
            current_yaw_);

        current_yaw_ =
            normalizeAngle(
                current_yaw_);

        // --------------------------------------------------------------------
        // Current Speed
        //
        // odometry의 차량 longitudinal velocity 사용
        // --------------------------------------------------------------------

        current_speed_ =
            std::abs(
                msg->twist.twist.linear.x);

        is_odom_received_ =
            true;
    }

    // ========================================================================
    // IMU Callback
    //
    // 기본 제어에는 사용하지 않지만
    // 향후 분석 및 확장을 위해 수신
    // ========================================================================

    void imuCallback(
        const sensor_msgs::Imu::ConstPtr &msg)
    {
        current_yaw_rate_ =
            msg->angular_velocity.z;

        is_imu_received_ =
            true;
    }
    // ========================================================================
    // Lattice Path Callback
    void calculateLatticeYaw()
    {
        if (lattice_path_.size() < 2)
        {
            return;
        }

        for (size_t i = 0; i + 1 < lattice_path_.size(); ++i)
        {
            const double dx =
                lattice_path_[i + 1].x -
                lattice_path_[i].x;

            const double dy =
                lattice_path_[i + 1].y -
                lattice_path_[i].y;

            lattice_path_[i].yaw =
                std::atan2(dy, dx);
        }

        lattice_path_.back().yaw =
            lattice_path_[lattice_path_.size() - 2].yaw;
    }
    // ========================================================================

    void calculateLatticeCurvature()
    {
        if (lattice_path_.size() < 3)
        {
            return;
        }

        // 양 끝점 초기화
        lattice_path_.front().raw_kappa = 0.0;
        lattice_path_.front().signed_kappa = 0.0;

        lattice_path_.back().raw_kappa = 0.0;
        lattice_path_.back().signed_kappa = 0.0;

        // ------------------------------------------------------------
        // 1. Raw curvature
        // ------------------------------------------------------------
        for (size_t i = 1; i + 1 < lattice_path_.size(); ++i)
        {
            const double x1 =
                lattice_path_[i - 1].x;

            const double y1 =
                lattice_path_[i - 1].y;

            const double x2 =
                lattice_path_[i].x;

            const double y2 =
                lattice_path_[i].y;

            const double x3 =
                lattice_path_[i + 1].x;

            const double y3 =
                lattice_path_[i + 1].y;

            const double dx1 =
                x2 - x1;

            const double dy1 =
                y2 - y1;

            const double dx2 =
                x3 - x2;

            const double dy2 =
                y3 - y2;

            const double a =
                std::hypot(
                    x2 - x1,
                    y2 - y1);

            const double b =
                std::hypot(
                    x3 - x2,
                    y3 - y2);

            const double c =
                std::hypot(
                    x3 - x1,
                    y3 - y1);

            // 중복 waypoint / 너무 짧은 segment 방어
            if (a < 1e-6 ||
                b < 1e-6 ||
                c < 1e-6)
            {
                lattice_path_[i].raw_kappa = 0.0;
                lattice_path_[i].signed_kappa = 0.0;

                continue;
            }

            const double cross =
                dx1 * dy2 -
                dy1 * dx2;

            const double kappa =
                2.0 * cross /
                (a * b * c);

            lattice_path_[i].raw_kappa =
                kappa;

            lattice_path_[i].signed_kappa =
                kappa;
        }

        // ------------------------------------------------------------
        // 2. Curvature smoothing
        // ------------------------------------------------------------

        const int window_radius = 5;

        std::vector<double> original_kappa(
            lattice_path_.size());

        for (size_t i = 0;
             i < lattice_path_.size();
             ++i)
        {
            original_kappa[i] =
                lattice_path_[i].signed_kappa;
        }

        for (size_t i = 0;
             i < lattice_path_.size();
             ++i)
        {
            double sum = 0.0;
            int count = 0;

            const int start_idx =
                std::max(
                    0,
                    static_cast<int>(i) -
                        window_radius);

            const int end_idx =
                std::min(
                    static_cast<int>(
                        lattice_path_.size()) -
                        1,
                    static_cast<int>(i) +
                        window_radius);

            for (int j = start_idx;
                 j <= end_idx;
                 ++j)
            {
                sum +=
                    original_kappa[j];

                count++;
            }

            if (count > 0)
            {
                lattice_path_[i].signed_kappa =
                    sum /
                    static_cast<double>(count);
            }
        }
    }
    void latticePathCallback(
        const nav_msgs::Path::ConstPtr &msg)
    {
        // ------------------------------------------------------------
        // 1. 원본 nav_msgs::Path 저장
        // ------------------------------------------------------------

        latest_lattice_path_ = *msg;

        // ------------------------------------------------------------
        // 2. 수신 시간 저장
        // ------------------------------------------------------------

        last_lattice_path_time_ =
            ros::Time::now();

        is_lattice_path_received_ =
            true;

        // ------------------------------------------------------------
        // 3. nav_msgs::Path -> PathPoint 변환
        // ------------------------------------------------------------

        lattice_path_.clear();

        lattice_path_.reserve(
            msg->poses.size());

        for (const auto &pose_stamped : msg->poses)
        {
            PathPoint point;

            point.x =
                pose_stamped.pose.position.x;

            point.y =
                pose_stamped.pose.position.y;

            point.z =
                pose_stamped.pose.position.z;

            // yaw는 다음 단계에서 XY 경로로 직접 계산
            point.yaw =
                0.0;

            // curvature도 다음 단계에서 계산
            point.raw_kappa =
                0.0;

            point.signed_kappa =
                0.0;

            lattice_path_.push_back(
                point);
        }

        calculateLatticeYaw();
        calculateLatticeCurvature();
        // ------------------------------------------------------------
        // 4. Debug
        // ------------------------------------------------------------

        ROS_INFO_THROTTLE(
            1.0,
            "[PLANNING] /lattice_path received | poses=%zu | converted=%zu | frame=%s",
            msg->poses.size(),
            lattice_path_.size(),
            msg->header.frame_id.c_str());
    }
    // ========================================================================
    // Target Velocity Callback
    // ========================================================================

    void targetVelocityCallback(
        const std_msgs::Float64::ConstPtr &msg)
    {
        target_velocity_mps_ =
            std::max(
                0.0,
                msg->data);

        last_target_velocity_time_ =
            ros::Time::now();

        is_target_velocity_received_ =
            true;

        ROS_INFO_THROTTLE(
            1.0,
            "[PLANNING] /target_velocity received | %.2f m/s (%.2f km/h)",
            target_velocity_mps_,
            target_velocity_mps_ * 3.6);
    }
    // ========================================================================
    // Find Nearest Waypoint
    // ========================================================================

    size_t findNearestIndex(
        const std::vector<PathPoint> &tracking_path)
    {
        size_t best_idx = 0;

        double min_dist_sq =
            std::numeric_limits<double>::max();

        for (size_t i = 0; i < tracking_path.size(); ++i)
        {
            const double dx =
                tracking_path[i].x -
                current_x_;

            const double dy =
                tracking_path[i].y -
                current_y_;

            const double dist_sq =
                dx * dx +
                dy * dy;

            if (dist_sq < min_dist_sq)
            {
                min_dist_sq =
                    dist_sq;

                best_idx =
                    i;
            }
        }

        return best_idx;
    }

    // ========================================================================
    // Curvature-based Adaptive Look-ahead
    //
    // 현재 nearest waypoint부터 실제 XY 경로 거리를 누적하면서
    // curvature_preview_distance_ 만큼 앞쪽 구간을 확인한다.
    //
    // 해당 구간에서 가장 큰 |signed_kappa|를 구한 뒤:
    //
    // |kappa| < straight threshold          -> straight_lookahead_
    // straight threshold <= |kappa| < sharp -> curve_lookahead_
    // |kappa| >= sharp threshold            -> sharp_lookahead_
    // ========================================================================

    double updateLookaheadFromCurvature(
        const std::vector<PathPoint> &tracking_path,
        size_t nearest_idx,
        double &preview_max_kappa)
    {
        preview_max_kappa = 0.0;

        if (tracking_path.empty())
        {
            return lookahead_distance_;
        }

        // ========================================================================
        // 1. Hysteresis Threshold
        // ========================================================================

        // STRAIGHT -> CURVE
        const double straight_to_curve_threshold =
            straight_kappa_threshold_ +
            straight_kappa_hysteresis_;

        // CURVE -> STRAIGHT 판단용
        const double curve_to_straight_threshold =
            std::max(
                0.0,
                straight_kappa_threshold_ -
                    straight_kappa_hysteresis_);

        // CURVE -> SHARP
        const double curve_to_sharp_threshold =
            sharp_kappa_threshold_ +
            sharp_kappa_hysteresis_;

        // SHARP -> CURVE 판단용
        const double sharp_to_curve_threshold =
            std::max(
                0.0,
                sharp_kappa_threshold_ -
                    sharp_kappa_hysteresis_);

        // ========================================================================
        // 2. 최소 연속 거리
        // ========================================================================
        //
        // threshold를 한두 waypoint만 넘는 것은 무시한다.
        //
        // 일반 CURVE:
        //   threshold 이상 곡률이 최소 2.0 m 연속되어야 인정
        //
        // SHARP:
        //   threshold 이상 곡률이 최소 1.5 m 연속되어야 인정
        //
        // waypoint "개수"가 아니라 실제 XY 거리 기준이므로
        // waypoint 간격이 바뀌어도 의미가 유지된다.
        // ========================================================================

        const double min_curve_continuous_distance = 2.0; // [m]
        const double min_sharp_continuous_distance = 1.5; // [m]

        // ========================================================================
        // 3. Preview 구간 내 연속 곡률 거리 계산
        // ========================================================================

        double accumulated_distance = 0.0;

        // CURVE 진입용
        double curve_enter_run = 0.0;
        double max_curve_enter_run = 0.0;

        // CURVE 유지용
        double curve_hold_run = 0.0;
        double max_curve_hold_run = 0.0;

        // SHARP 진입용
        double sharp_enter_run = 0.0;
        double max_sharp_enter_run = 0.0;

        // SHARP 유지용
        double sharp_hold_run = 0.0;
        double max_sharp_hold_run = 0.0;

        for (size_t i = nearest_idx; i < tracking_path.size(); ++i)
        {
            const double kappa =
                std::abs(tracking_path[i].signed_kappa);

            // 디버깅/로그용 최대 곡률은 기존처럼 유지
            preview_max_kappa =
                std::max(
                    preview_max_kappa,
                    kappa);

            if (i + 1 >= tracking_path.size())
            {
                break;
            }

            // ------------------------------------------------------------
            // 현재 waypoint -> 다음 waypoint 실제 거리
            // ------------------------------------------------------------

            const double dx =
                tracking_path[i + 1].x -
                tracking_path[i].x;

            const double dy =
                tracking_path[i + 1].y -
                tracking_path[i].y;

            const double segment_length =
                std::hypot(dx, dy);

            // ------------------------------------------------------------
            // CURVE 진입 연속거리
            // kappa >= 0.012 정도
            // ------------------------------------------------------------

            if (kappa >= straight_to_curve_threshold)
            {
                curve_enter_run += segment_length;
            }
            else
            {
                curve_enter_run = 0.0;
            }

            max_curve_enter_run =
                std::max(
                    max_curve_enter_run,
                    curve_enter_run);

            // ------------------------------------------------------------
            // CURVE 유지 연속거리
            // hysteresis 때문에 조금 낮은 threshold 사용
            // kappa >= 0.008 정도
            // ------------------------------------------------------------

            if (kappa >= curve_to_straight_threshold)
            {
                curve_hold_run += segment_length;
            }
            else
            {
                curve_hold_run = 0.0;
            }

            max_curve_hold_run =
                std::max(
                    max_curve_hold_run,
                    curve_hold_run);

            // ------------------------------------------------------------
            // SHARP 진입 연속거리
            // kappa >= 0.055 정도
            // ------------------------------------------------------------

            if (kappa >= curve_to_sharp_threshold)
            {
                sharp_enter_run += segment_length;
            }
            else
            {
                sharp_enter_run = 0.0;
            }

            max_sharp_enter_run =
                std::max(
                    max_sharp_enter_run,
                    sharp_enter_run);

            // ------------------------------------------------------------
            // SHARP 유지 연속거리
            // kappa >= 0.045 정도
            // ------------------------------------------------------------

            if (kappa >= sharp_to_curve_threshold)
            {
                sharp_hold_run += segment_length;
            }
            else
            {
                sharp_hold_run = 0.0;
            }

            max_sharp_hold_run =
                std::max(
                    max_sharp_hold_run,
                    sharp_hold_run);

            // ------------------------------------------------------------
            // Preview 거리 누적
            // ------------------------------------------------------------

            accumulated_distance +=
                segment_length;

            if (accumulated_distance >=
                curvature_preview_distance_)
            {
                break;
            }
        }

        // ========================================================================
        // 4. 연속거리 조건 만족 여부
        // ========================================================================

        const bool curve_enter_confirmed =
            max_curve_enter_run >=
            min_curve_continuous_distance;

        const bool curve_hold_confirmed =
            max_curve_hold_run >=
            min_curve_continuous_distance;

        const bool sharp_enter_confirmed =
            max_sharp_enter_run >=
            min_sharp_continuous_distance;

        const bool sharp_hold_confirmed =
            max_sharp_hold_run >=
            min_sharp_continuous_distance;

        // ========================================================================
        // 5. Hysteresis State Machine
        // ========================================================================

        switch (lookahead_region_)
        {
        // ------------------------------------------------------------------------
        // STRAIGHT
        // ------------------------------------------------------------------------
        case LOOKAHEAD_STRAIGHT:

            // CURVE threshold가 최소 2 m 연속되어야
            // 실제 CURVE로 인정
            if (curve_enter_confirmed)
            {
                lookahead_region_ =
                    LOOKAHEAD_CURVE;
            }

            break;

        // ------------------------------------------------------------------------
        // CURVE
        // ------------------------------------------------------------------------
        case LOOKAHEAD_CURVE:

            // SHARP threshold가 최소 1.5 m 연속되어야
            // SHARP로 진입
            if (sharp_enter_confirmed)
            {
                lookahead_region_ =
                    LOOKAHEAD_SHARP;
            }

            // CURVE에 해당하는 곡률이 충분히 지속되지 않으면
            // STRAIGHT로 복귀
            else if (!curve_hold_confirmed)
            {
                lookahead_region_ =
                    LOOKAHEAD_STRAIGHT;
            }

            break;

        // ------------------------------------------------------------------------
        // SHARP
        // ------------------------------------------------------------------------
        case LOOKAHEAD_SHARP:

            // SHARP 곡률이 더 이상 충분히 연속되지 않으면
            // CURVE로 복귀
            if (!sharp_hold_confirmed)
            {
                lookahead_region_ =
                    LOOKAHEAD_CURVE;
            }

            break;

        default:

            lookahead_region_ =
                LOOKAHEAD_STRAIGHT;

            break;
        }

        // ========================================================================
        // 6. 현재 상태에 따른 Look-ahead 반환
        // ========================================================================

        if (lookahead_region_ ==
            LOOKAHEAD_SHARP)
        {
            return sharp_lookahead_;
        }

        if (lookahead_region_ ==
            LOOKAHEAD_CURVE)
        {
            return curve_lookahead_;
        }

        return straight_lookahead_;
    }

    // ========================================================================
    // Find Look-ahead Target
    //
    // nearest waypoint부터 실제 경로 거리를 누적하면서
    // Look-ahead distance만큼 앞의 목표점을 선택
    // ========================================================================

    PathPoint findLookaheadTarget(
        const std::vector<PathPoint> &tracking_path,
        size_t nearest_idx,
        size_t &target_idx)
    {
        double accumulated_distance =
            0.0;

        target_idx =
            nearest_idx;

        for (
            size_t i = nearest_idx;
            i + 1 < tracking_path.size();
            ++i)
        {
            const double x1 =
                tracking_path[i].x;

            const double y1 =
                tracking_path[i].y;

            const double z1 =
                tracking_path[i].z;

            const double x2 =
                tracking_path[i + 1].x;

            const double y2 =
                tracking_path[i + 1].y;

            const double z2 =
                tracking_path[i + 1].z;

            const double dx =
                x2 - x1;

            const double dy =
                y2 - y1;

            const double dz =
                z2 - z1;

            const double segment_length =
                std::hypot(dx, dy);

            if (
                accumulated_distance +
                    segment_length >=
                lookahead_distance_)
            {
                const double remaining =
                    lookahead_distance_ -
                    accumulated_distance;

                const double ratio =
                    remaining /
                    std::max(
                        segment_length,
                        1e-6);

                PathPoint target;

                target.x =
                    x1 +
                    ratio * dx;

                target.y =
                    y1 +
                    ratio * dy;

                target.z =
                    z1 +
                    ratio * dz;

                const double yaw1 =
                    tracking_path[i].yaw;

                const double yaw2 =
                    tracking_path[i + 1].yaw;

                const double delta_yaw =
                    normalizeAngle(
                        yaw2 - yaw1);

                target.yaw =
                    normalizeAngle(
                        yaw1 +
                        ratio * delta_yaw);

                target_idx =
                    i + 1;

                const double path_offset =
                    0.20;

                target.x +=
                    -std::sin(target.yaw) *
                    path_offset;

                target.y +=
                    std::cos(target.yaw) *
                    path_offset;

                return target;
            }

            accumulated_distance +=
                segment_length;
        }

        target_idx =
            tracking_path.size() - 1;

        return tracking_path.back();
    }

    // ========================================================================
    // Pure Pursuit
    //
    // Vehicle reference point:
    // Rear Axle Center
    //
    // alpha =
    // atan2(target_y - vehicle_y,
    //       target_x - vehicle_x)
    // - vehicle_yaw
    //
    // steering =
    // atan(2 * L * sin(alpha) / Ld)
    // ========================================================================

    double computePurePursuit(
        const PathPoint &target,
        double &alpha,
        double &actual_lookahead)
    {
        // --------------------------------------------------------------------
        // Vehicle -> Target
        // --------------------------------------------------------------------

        const double dx =
            target.x -
            current_x_;

        const double dy =
            target.y -
            current_y_;

        // --------------------------------------------------------------------
        // Target Direction
        // --------------------------------------------------------------------

        const double target_angle =
            std::atan2(
                dy,
                dx);

        // --------------------------------------------------------------------
        // Relative Angle
        // --------------------------------------------------------------------

        alpha =
            normalizeAngle(
                target_angle -
                current_yaw_);

        // --------------------------------------------------------------------
        // Actual geometric distance
        // --------------------------------------------------------------------

        actual_lookahead =
            std::hypot(
                dx,
                dy);

        actual_lookahead =
            std::max(
                actual_lookahead,
                0.5);

        // --------------------------------------------------------------------
        // Pure Pursuit Steering
        // --------------------------------------------------------------------

        double steering =
            std::atan2(
                2.0 *
                    wheelbase_ *
                    std::sin(alpha),

                actual_lookahead);

        // --------------------------------------------------------------------
        // MORAI steering limit
        //
        // ±40 deg = ±0.698 rad
        // --------------------------------------------------------------------

        steering =
            clampValue(
                steering,
                -max_steer_,
                max_steer_);
        if (!steering_filter_initialized_)
        {
            filtered_steering_ = steering;
            steering_filter_initialized_ = true;
        }
        else
        {
            filtered_steering_ =
                steering_lpf_alpha_ * steering + (1.0 - steering_lpf_alpha_) * filtered_steering_;
        }

        // 필터 결과도 조향 한계 적용
        filtered_steering_ =
            clampValue(
                filtered_steering_,
                -max_steer_,
                max_steer_);

        return filtered_steering_;
    }

    // ========================================================================
    // Longitudinal PID
    //
    // error =
    // target speed - current speed
    //
    // PID output > 0 -> accel
    // PID output < 0 -> brake
    // ========================================================================

    void computePID(
        double target_speed,
        double &accel,
        double &brake)
    {
        const double speed_error =
            target_speed -
            current_speed_;

        // --------------------------------------------------------------------
        // Integral
        // --------------------------------------------------------------------

        integral_error_ +=
            speed_error *
            control_period_;

        integral_error_ =
            clampValue(
                integral_error_,
                -integral_limit_,
                integral_limit_);

        // --------------------------------------------------------------------
        // Derivative
        // --------------------------------------------------------------------

        const double derivative =
            (speed_error -
             prev_speed_error_) /
            control_period_;

        prev_speed_error_ =
            speed_error;

        // --------------------------------------------------------------------
        // PID
        // --------------------------------------------------------------------

        const double pid_output =
            kp_ *
                speed_error +
            ki_ *
                integral_error_ +
            kd_ *
                derivative;

        // --------------------------------------------------------------------
        // PID -> MORAI accel / brake
        // --------------------------------------------------------------------

        accel =
            0.0;

        brake =
            0.0;

        if (
            pid_output >= 0.0)
        {
            accel =
                clampValue(
                    pid_output,
                    0.0,
                    1.0);

            brake =
                0.0;
        }
        else
        {
            accel =
                0.0;

            brake =
                clampValue(
                    -pid_output,
                    0.0,
                    0.65);
        }
    }

    // ========================================================================
    // Main Control Loop
    // ========================================================================

    void controlLoop(
        const ros::TimerEvent &)
    {
        // --------------------------------------------------------------------
        // Wait for vehicle state
        // --------------------------------------------------------------------

        if (!is_odom_received_)
        {
            return;
        }

        const ros::Time now =
            ros::Time::now();

        const double lattice_timeout_sec =
            0.3;

        const bool lattice_fresh =
            is_lattice_path_received_ &&
            lattice_path_.size() >= 2 &&
            (now - last_lattice_path_time_).toSec() <=
                lattice_timeout_sec;

        const std::vector<PathPoint> &tracking_path =
            lattice_fresh
                ? lattice_path_
                : path_;

        const char *path_source =
            lattice_fresh
                ? "LATTICE"
                : "CSV";

        if (tracking_path.size() < 2)
        {
            ROS_WARN_THROTTLE(
                1.0,
                "[CONTROL] No valid tracking path");

            return;
        }
        const size_t nearest_idx =
            findNearestIndex(
                tracking_path);

        // ====================================================================
        // Path Tracking Error
        // ====================================================================

        // nearest waypoint
        const double path_yaw =
            tracking_path[nearest_idx].yaw;

        const double path_offset =
            lattice_fresh ? 0.0 : 0.20;

        const double path_x =
            tracking_path[nearest_idx].x -
            std::sin(path_yaw) * path_offset;

        const double path_y =
            tracking_path[nearest_idx].y +
            std::cos(path_yaw) * path_offset;

        // Offset Path -> Vehicle position difference
        const double error_dx =
            current_x_ - path_x;

        const double error_dy =
            current_y_ - path_y;

        // Lateral Error
        // + : offset path 기준 왼쪽
        // - : offset path 기준 오른쪽
        const double lateral_error =
            -std::sin(path_yaw) * error_dx + std::cos(path_yaw) * error_dy;

        // Heading Error
        // 평행이동만 했으므로 path yaw는 그대로 사용
        const double heading_error =
            normalizeAngle(
                current_yaw_ - path_yaw);

        // ====================================================================
        // 2. Curvature-based Adaptive Look-ahead
        // ====================================================================

        double preview_max_kappa =
            0.0;

        // ====================================================================
        // 2-1. Curvature-based Target Look-ahead
        // ====================================================================

        const double target_lookahead =
            updateLookaheadFromCurvature(
                tracking_path,
                nearest_idx,
                preview_max_kappa);

        // ====================================================================
        // 2-2. Look-ahead Rate Limiter
        // ====================================================================

        const double ld_error =
            target_lookahead -
            filtered_lookahead_;

        // Ld 증가
        if (ld_error > 0.0)
        {
            const double max_step =
                lookahead_rate_up_ *
                control_period_;

            filtered_lookahead_ +=
                std::min(
                    ld_error,
                    max_step);
        }

        // Ld 감소
        else if (ld_error < 0.0)
        {
            const double max_step =
                lookahead_rate_down_ *
                control_period_;

            filtered_lookahead_ +=
                std::max(
                    ld_error,
                    -max_step);
        }

        // 실제 Pure Pursuit에서 사용할 Ld
        lookahead_distance_ =
            filtered_lookahead_;

        // ====================================================================
        // 3. Find Look-ahead Target
        // ====================================================================

        size_t target_idx =
            nearest_idx;

        const PathPoint target =
            findLookaheadTarget(
                tracking_path,
                nearest_idx,
                target_idx);

        // ====================================================================
        // 3. Pure Pursuit 조향 계산
        // ====================================================================

        double alpha = 0.0;
        double actual_lookahead = 0.0;

        // 기존 Pure Pursuit가 계산한 Feedback 조향각
        const double steering_pp =
            computePurePursuit(
                target,
                alpha,
                actual_lookahead);

        // ====================================================================
        // 4. 경로 곡률 기반 Feedforward 조향
        // ====================================================================

        // Look-ahead target 지점의 곡률 사용
        const double path_curvature =
            tracking_path[target_idx].signed_kappa;

        // ====================================================================
        // 5. 최종 조향각 계산
        // ====================================================================

        // Pure Pursuit Feedback
        // +
        // Curvature Feedforward
        const double k_heading = 0.25;

        double steering_heading =
            -k_heading * heading_error;

        // Heading correction 최대 ±3 deg
        const double max_heading_correction =
            5.0 * M_PI / 180.0;

        steering_heading =
            clampValue(
                steering_heading,
                -max_heading_correction,
                max_heading_correction);

        // --------------------------------------------------------------------
        // 5-2. Lateral Error Feedback
        //
        // lateral_error > 0
        // -> 차량이 path 진행방향 기준 왼쪽
        // -> 오른쪽 조향(-) 필요
        //
        // 속도가 높을수록 보정 조향이 과격해지지 않도록
        // Stanley 형태의 atan 보정 사용
        // --------------------------------------------------------------------

        const double k_lateral = 0.8;

        // 저속에서 분모가 너무 작아지는 것을 방지
        const double v_soft = 2.0; // [m/s]

        double steering_lateral =
            -std::atan2(
                k_lateral * lateral_error,
                current_speed_ + v_soft);

        // ====================================================================
        // 6. 최종 조향각
        //
        // Pure Pursuit
        // + Curvature Feedforward
        // + Heading Feedback
        // + Lateral Feedback
        // ====================================================================

        const double pp_gain = 1.45;
        double steering =
            pp_gain * steering_pp + steering_heading + steering_lateral;

        // MORAI 최대 조향각 제한
        // ±40 deg ≈ ±0.698 rad
        steering =
            clampValue(
                steering,
                -max_steer_,
                max_steer_);

        // ====================================================================
        // 6. Reference Speed
        // ====================================================================

        // ====================================================================
        // 6. Curvature Region-based Target Speed
        // ====================================================================

        double curvature_speed_kph =
            reference_speed_kph_;

        if (lookahead_region_ == LOOKAHEAD_SHARP)
        {
            curvature_speed_kph =
                15.0;
        }
        else if (lookahead_region_ == LOOKAHEAD_CURVE)
        {
            curvature_speed_kph =
                43.0;
        }

        // km/h -> m/s
        const double curvature_speed_mps =
            curvature_speed_kph / 3.6;

        // ====================================================================
        // 6-1. FSM Target Velocity
        // ====================================================================

        const double velocity_timeout_sec =
            0.5;

        const bool target_velocity_fresh =
            is_target_velocity_received_ &&
            (now - last_target_velocity_time_).toSec() <=
                velocity_timeout_sec;

        const char *speed_source =
            target_velocity_fresh
                ? "FSM"
                : "CURVATURE";

        double target_speed =
            curvature_speed_mps;

        if (target_velocity_fresh)
        {
            target_speed =
                std::min(
                    curvature_speed_mps,
                    target_velocity_mps_);
        }

        // 로그용 km/h
        const double target_speed_kph =
            target_speed * 3.6;

        // ====================================================================
        // 7. PID
        // ====================================================================

        double accel =
            0.0;

        double brake =
            0.0;

        computePID(
            target_speed,
            accel,
            brake);

        // ====================================================================
        // 8. MORAI Control Command
        // ====================================================================

        morai_msgs::CtrlCmd cmd;

        // Throttle control mode
        cmd.longlCmdType =
            1;

        // ------------------------------------------------------------
        // Steering
        //
        // MORAI CtrlCmd.front_steer unit = rad
        //
        // 우리가 테스트한 결과:
        // + steering -> 실제 차량 Left
        // - steering -> 실제 차량 Right
        //
        // 따라서 부호 변환 없이 그대로 전달
        // ------------------------------------------------------------

        cmd.front_steer =
            steering;

        cmd.rear_steer =
            0.0;

        // ------------------------------------------------------------
        // Longitudinal
        // ------------------------------------------------------------

        cmd.accel =
            accel;

        cmd.brake =
            brake;

        // longlCmdType = 1일 때 사용하지 않음
        cmd.velocity =
            0.0;

        cmd.acceleration =
            0.0;

        // ====================================================================
        // 7. Publish
        // ====================================================================

        pub_ctrl_.publish(
            cmd);

        // ====================================================================
        // 8. Debug Log
        // ====================================================================
        if (csv_log_.is_open())
        {
            const double elapsed_time =
                (ros::Time::now() - log_start_time_).toSec();

            csv_log_
                << elapsed_time << ","
                << nearest_idx << ","
                << target_idx << ","
                << current_x_ << ","
                << current_y_ << ","
                << current_z_ << ","
                << current_yaw_ << ","
                << lateral_error << ","
                << heading_error << ","
                << current_speed_ * 3.6 << ","
                << target.x << ","
                << target.y << ","
                << actual_lookahead << ","
                << alpha << ","
                << tracking_path[target_idx].raw_kappa << ","
                << path_curvature << ","
                << steering_pp << ","
                << steering_heading << ","
                << steering_lateral << ","
                << steering << ","
                << steering * 180.0 / M_PI << ","
                << accel << ","
                << brake << ","
                << current_yaw_rate_ << ","
                << path_source << ","
                << speed_source
                << "\n";
        }
        ROS_INFO_THROTTLE(
            0.2,

            "[BASIC PP+PID] "
            "nearest=%zu | "
            "target=%zu | "
            "pos=(%.2f, %.2f) | "
            "yaw=%.3f | "
            "e_y=%.3f m | "
            "e_psi=%.3f rad (%.2f deg) | "
            "v=%.2f/%.2f km/h | "
            "Ld=%.2f | "
            "targetXY=(%.2f, %.2f) | "
            "alpha=%.3f rad | "
            "PP=%.2f deg | "
            "H=%.2f deg | "
            "LAT=%.2f deg | "
            "FINAL=%.2f deg | "
            "accel=%.3f | "
            "brake=%.3f | "
            "path=%s | "
            "speed_src=%s",

            nearest_idx,

            target_idx,

            current_x_,
            current_y_,

            current_yaw_,

            lateral_error,

            heading_error,
            heading_error * 180.0 / M_PI,

            current_speed_ * 3.6,
            target_speed_kph,

            actual_lookahead,

            target.x,
            target.y,

            alpha,

            steering_pp * 180.0 / M_PI,
            steering_heading * 180.0 / M_PI,
            steering_lateral * 180.0 / M_PI,
            steering * 180.0 / M_PI,

            accel,
            brake,
            path_source,
            speed_source);
    }
};

// ============================================================================
// Main
// ============================================================================

int main(
    int argc,
    char **argv)
{
    ros::init(
        argc,
        argv,
        "vehicle_control");

    ros::NodeHandle nh;

    ros::NodeHandle pnh("~");

    VehicleControllerNode controller(
        nh,
        pnh);

    ros::spin();

    return 0;
}