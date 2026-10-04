#include <ros/ros.h>
#include <ros/package.h>

#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>

#include <sensor_msgs/Imu.h>
#include <std_msgs/Float64.h>

#include <ros/transport_hints.h>

#include <morai_msgs/CtrlCmd.h>
#include <morai_msgs/EgoVehicleStatus.h>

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

    // 곡률 기반 연속 속도 프로파일에서 계산된 이 지점의 목표속도 [m/s]
    // (computeVelocityProfile() 참고 - 기존 SHARP/CURVE 2단계 하드코딩(18.0)을
    //  대체하는, 곡률에 비례해 연속적으로 정해지는 값)
    double target_v = 0.0;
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
        pnh_.param<double>("wheelbase", wheelbase_, 3.0);

        // MORAI Max Wheel Angle = 40 deg
        //
        // 40 deg = 0.698 rad
        pnh_.param<double>("max_steering_rad", max_steer_, 0.698);

        // ====================================================================
        // 2. Reference Speed
        // ====================================================================

        // Basic controller:
        // 목표속도는 일정하게 사용
        pnh_.param<double>("reference_speed_kph", reference_speed_kph_, 25.0);

        // --------------------------------------------------------------------
        // 속도 상한 (2026-09-03 planning 추가)
        //
        // 왜 reference_speed_kph 를 낮추는 것으로는 안 되는가:
        //   곡률 구간별 목표속도(15 / 43 / reference)가 하드코딩돼 있어서,
        //   reference 만 40 으로 낮추면 곡선 구간(43)이 직선(40)보다 빨라진다.
        //   그래서 구간 판정이 끝난 "최종 목표속도" 에 상한을 씌운다.
        //
        // 이 상한은 FSM(/target_velocity)보다도 위에 있다. planning 이 무엇을
        // 요구하든 이 값을 넘지 않는다 - 검증 단계에서 차를 천천히 돌리기 위한
        // 안전장치다.
        // --------------------------------------------------------------------
        pnh_.param<double>("max_speed_kph", max_speed_kph_, 25.0);
        pnh_.param("require_target_velocity", require_target_velocity_, false);

        max_speed_mps_ = max_speed_kph_ / 3.6;

        // --------------------------------------------------------------------
        // 곡률 기반 연속 속도 프로파일 파라미터 (2026-09-05 추가)
        //
        // 기존에는 SHARP/CURVE 구간이면 무조건 18.0km/h 고정이었음 - 곡률이
        // 살짝만 넘어도, 아주 심하게 굽어도 똑같이 18km/h로 취급됨. 대신
        // "곡률에 정확히 비례해서 연속적으로" 속도를 정하는 방식으로 교체함
        // (v = sqrt(횡가속도한계/곡률), 코너 진입 전 미리 감속하는 backward
        // pass까지 포함) - 예전에 다른 프로젝트에서 실측 검증했던 것과 동일한
        // 방식. computeVelocityProfile()에서 사용.
        // --------------------------------------------------------------------
        pnh_.param<double>("max_lateral_accel", max_lateral_accel_, 1.8);

        pnh_.param<double>("min_speed_kph", min_speed_kph_, 10.0);

        pnh_.param<double>("profile_max_decel", profile_max_decel_, 2.5);

        pnh_.param<double>("profile_max_accel", profile_max_accel_, 1.5);

        // 곡률 프로파일(원래 전역경로 기준 정지 속도표)을 쓸지. false 면 FSM 목표(/target_velocity)만
        // 따른다 (2026-10-01 랩타임 우선). 전역경로의 S자/지터가 실제 주행경로와 무관하게 속도를
        // 깎아서 고속도로 합류 구간에서 팬텀 감속이 났다. 곡률 감속은 acc_planner 가 한다.
        // FSM 이 끊기면(0.5초) 안전하게 이 프로파일로 폴백한다.
        pnh_.param<bool>("use_curvature_profile", use_curvature_profile_, true);

        // ====================================================================
        // 3. Pure Pursuit Parameters
        // ====================================================================

        // 처음에는 고정 Look-ahead Distance 사용
        //
        // Adaptive look-ahead는 이후에 추가
        pnh_.param<double>("lookahead_distance", lookahead_distance_, 3.0);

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
        pnh_.param<double>("lookahead/straight_kappa_threshold", straight_kappa_threshold_, 0.01);

        pnh_.param<double>("lookahead/sharp_kappa_threshold", sharp_kappa_threshold_, 0.05);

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

        pnh_.param<double>("lookahead/sharp_kappa_hysteresis", sharp_kappa_hysteresis_, 0.005);

        pnh_.param<double>("lookahead/straight_distance", straight_lookahead_, 16.0);

        pnh_.param<double>("lookahead/curve_distance", curve_lookahead_, 8.75);

        // 급커브 룩어헤드 3.5 -> 5.5 (2026-10-02). 3.5m 에서는 이득(2L/Ld)이 커서 경로가 조금만 흔들려도
        // alpha 가 한 틱에 0.4rad 씩 튀며 조향이 +-40도 한계로 갔다(vehicle_control.csv, 23~31km/h 곡선).
        // 더 멀리 보면 같은 alpha 에서 조향이 작아진다. 급커브에서 안쪽을 깎으면 다시 줄이면 된다.
        pnh_.param<double>("lookahead/sharp_distance", sharp_lookahead_, 5.5);

        // 속도 비례 룩어헤드 (2026-10-01). 직진 16m 고정이면 100km/h 에서 0.58초 앞밖에 안 봐서
        // 차선 변경 같은 횡이동 구간에서 조향이 뒤늦게 따라붙었다. 구간별 기본 거리를 하한으로 두고
        // 속도 x 계수 만큼 늘린다(상한 있음). 급커브(SHARP)는 늘리지 않는다.
        pnh_.param<double>("lookahead/speed_gain_straight", ld_gain_straight_, 0.9);   // [s]
        pnh_.param<double>("lookahead/straight_max", ld_straight_max_, 35.0);          // [m]
        pnh_.param<double>("lookahead/speed_gain_curve", ld_gain_curve_, 0.5);         // [s]
        pnh_.param<double>("lookahead/curve_max", ld_curve_max_, 20.0);                // [m]
        // 직진/커브 판정 곡률 임계를 속도에 따라 키운다. 고속 차선 변경 곡선의 곡률(약 0.01)이 임계에
        // 걸려 룩어헤드가 8.75m 로 줄어드는 것을 막는다. v_lo 이하 x1, v_hi 이상 x boost.
        pnh_.param<double>("lookahead/kappa_speed_boost", kappa_speed_boost_, 2.0);
        pnh_.param<double>("lookahead/kappa_boost_v_lo", kappa_boost_v_lo_, 10.0);     // [m/s]
        pnh_.param<double>("lookahead/kappa_boost_v_hi", kappa_boost_v_hi_, 20.0);     // [m/s]

        pnh_.param<double>("lookahead/rate_up", lookahead_rate_up_, 2.5); // Ld 증가 최대 속도 [m/s]

        pnh_.param<double>("lookahead/rate_down", lookahead_rate_down_, 6); // Ld 감소 최대 속도 [m/s]

        // 시작 시 직선 기준으로 초기화
        filtered_lookahead_ = straight_lookahead_;

        pnh_.param<double>("lookahead/preview_distance", curvature_preview_distance_, 22.0);

        // ====================================================================
        // 4. PID Parameters
        // ====================================================================

        pnh_.param<double>("pid/kp", kp_, 0.45);

        pnh_.param<double>("pid/ki", ki_, 0.05);

        pnh_.param<double>("pid/kd", kd_, 0.03);

        pnh_.param<double>("pid/integral_limit", integral_limit_, 5.0);

        // 적분 와인드업 억제: 가속 구간에서 쌓인 적분이 목표 도달 후에도 남아
        // 60 km/h 위로 밀어 올리는 오버슈트 방지.
        pnh_.param<double>("pid/integral_band_mps", integral_band_mps_, 0.8);

        pnh_.param<double>("pid/integral_unwind_gain", integral_unwind_gain_, 5.0);

        // ====================================================================
        // 5. Control Rate
        // ====================================================================

        double control_rate_hz;

        pnh_.param<double>("control_rate_hz", control_rate_hz, 30.0);

        control_period_ = 1.0 / std::max(control_rate_hz, 1.0);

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

        pnh_.param<double>("steering_lpf_alpha", steering_lpf_alpha_, 0.4);
        // ====================================================================
        // 7. Load Waypoint CSV
        // ====================================================================

        std::string csv_path;

        // 기본값은 /root/catkin_ws/... 로 박혀 있었다(도커에서 root로 개발하던
        // 시절 흔적, 2026-09-06 정리) - 유저 계정으로 돌리면 존재하지 않는
        // 경로라 launch 없이 rosrun만 하면 바로 ROS_FATAL로 죽었다.
        // ros::package::getPath 로 패키지 위치를 런타임에 구하면 계정/설치
        // 위치가 달라도 항상 맞는 기본값이 된다.
        pnh_.param<std::string>(
            "waypoint_csv",
            csv_path,
            ros::package::getPath("autonomous_driving") +
                "/path/path_smooth_closed.csv");

        if (!loadPath(csv_path))
        {
            ROS_FATAL("[vehicle_control] Failed to load waypoint CSV: %s", csv_path.c_str());

            ros::shutdown();
            return;
        }
        // waypoint 전체의 경로 곡률 계산
        calculatePathCurvature();
        // 곡률 기반 연속 속도 프로파일 계산 (SHARP/CURVE 18.0 고정 대체)
        computeVelocityProfile();
        // ====================================================================
        // CSV Logging
        // ====================================================================

        std::string log_path;

        // 마찬가지로 /root/... 흔적 정리 (2026-09-06). /tmp 는 계정과 무관하게
        // 항상 쓸 수 있어서 launch 인자를 안 넘기고 rosrun만 해도 안전하다.
        pnh_.param<std::string>("log_csv_path", log_path, "/tmp/vehicle_control_log.csv");

        csv_log_.open(log_path);

        if (!csv_log_.is_open())
        {
            ROS_WARN("[LOG] Cannot open CSV log: %s", log_path.c_str());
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
                << "target_speed_kph,"
                << "speed_error_mps,"
                << "pid_p,"
                << "pid_i,"
                << "pid_d,"
                << "pid_output,"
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

            ROS_INFO("[LOG] Saving CSV to: %s", log_path.c_str());
        }

        // ====================================================================
        // 8. ROS Subscriber
        // ====================================================================

        sub_odom_ = nh_.subscribe("/odom", 1, &VehicleControllerNode::odomCallback, this);

        // 속도는 /ego_status(MORAI 가 준 시뮬 기준 실제 속도) 를 쓴다. /odom 의 twist 는 위치추정이 시뮬 배속(r)을
        // 곱해 벽시계 기준으로 줄여서 내는 값이라, 시뮬이 느려지면(r<1) 제어가 그 값을 목표에 맞추고 실제 속도는
        // 목표 / r 이 된다(r=0.84: 고속도로 100 -> 119 km/h, 터널 59 -> 70 km/h). 계획(acc/lattice)은 이미
        // /ego_status 를 본다. 위치/자세는 계속 /odom 을 쓴다.
        pnh_.param<bool>("speed_from_ego_status", use_ego_speed_, true);
        sub_ego_status_ = nh_.subscribe("/ego_status", 1, &VehicleControllerNode::egoStatusCallback, this);

        sub_imu_ = nh_.subscribe("/imu", 1, &VehicleControllerNode::imuCallback, this);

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

        pub_ctrl_ = nh_.advertise<morai_msgs::CtrlCmd>("/ctrl_cmd", 1);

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
            "[SPEED] max_speed_kph=%.1f (hard cap above curvature profile and FSM)",
            max_speed_kph_);

        ROS_INFO("Waypoint count : %zu", path_.size());

        ROS_INFO("Wheelbase : %.3f m", wheelbase_);

        ROS_INFO("Max steering : %.3f rad (%.2f deg)", max_steer_, max_steer_ * 180.0 / M_PI);

        ROS_INFO("Reference speed : %.2f km/h", reference_speed_kph_);

        ROS_INFO("Look-ahead distance : %.2f m", lookahead_distance_);

        ROS_INFO("PID : Kp=%.3f Ki=%.3f Kd=%.3f", kp_, ki_, kd_);

        ROS_INFO("Control rate : %.2f Hz", control_rate_hz);

        ROS_INFO("======================================================");
    }

private:
    // ========================================================================
    // ROS
    // ========================================================================

    ros::NodeHandle nh_;
    ros::NodeHandle pnh_;

    ros::Subscriber sub_odom_;
    ros::Subscriber sub_ego_status_;
    bool use_ego_speed_ = true;
    ros::Time ego_speed_time_;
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

    // 최종 목표속도의 절대 상한. 곡률 프로파일과 FSM 요구를 모두 덮는다.
    double max_speed_kph_;
    double max_speed_mps_;

    // 곡률 기반 연속 속도 프로파일 파라미터
    double max_lateral_accel_;
    double min_speed_kph_;
    double profile_max_decel_;
    bool use_curvature_profile_ = true;
    double profile_max_accel_;

    // ========================================================================
    // Pure Pursuit Parameters
    // ========================================================================

    double lookahead_distance_;

    // Curvature-based Adaptive Look-ahead Parameters
    double straight_kappa_threshold_;
    double ld_gain_straight_ = 0.9, ld_straight_max_ = 35.0, ld_gain_curve_ = 0.5, ld_curve_max_ = 20.0;
    double kappa_speed_boost_ = 2.0, kappa_boost_v_lo_ = 10.0, kappa_boost_v_hi_ = 20.0;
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
    double integral_band_mps_;
    double integral_unwind_gain_;

    double integral_error_;
    double prev_speed_error_;

    // 로그 저장용 PID 값
    double last_speed_error_ = 0.0;
    double last_pid_p_ = 0.0;
    double last_pid_i_ = 0.0;
    double last_pid_d_ = 0.0;
    double last_pid_output_ = 0.0;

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
    bool require_target_velocity_ = false;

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

    static double normalizeAngle(double angle)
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

    static double clampValue(double value, double min_value, double max_value)
    {
        return std::max(min_value, std::min(value, max_value));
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

    bool loadPath(const std::string &filepath)
    {
        std::ifstream file(filepath);

        if (!file.is_open())
        {
            ROS_ERROR("[PATH] Cannot open waypoint CSV: %s", filepath.c_str());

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

                point.x = std::stod(sx);

                point.y = std::stod(sy);

                point.z = std::stod(sz);

                point.yaw = normalizeAngle(std::stod(syaw));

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
            ROS_ERROR("[PATH] Not enough waypoint data.");

            return false;
        }

        ROS_INFO("[PATH] Loaded %zu waypoints from %s", path_.size(), filepath.c_str());

        return true;
    }
    // ========================================================================
    // 경로 곡률 계산 (공용 구현)
    //
    // 연속된 3개의 waypoint를 이용해서
    // 각 waypoint의 부호 있는 곡률을 계산한다.
    //
    // signed_kappa > 0 : 좌회전
    // signed_kappa < 0 : 우회전
    // signed_kappa ≈ 0 : 직선
    //
    // 단위 : [1/m]
    //
    // (2026-09-06 정리: 원본경로(path_)/lattice 회피경로(lattice_path_)용으로
    //  따로 있던 거의 동일한 두 구현 - calculatePathCurvature / calculateLatticeCurvature
    //  각각의 본문 - 을 이 함수 하나로 합쳤다. 두 곳이 각자 곡률식을 고치다
    //  한쪽만 놓치는 사고를 막기 위함 - 대상 벡터만 인자로 받는다.)
    // ========================================================================

    static void calculateCurvature(std::vector<PathPoint> &points)
    {
        // 최소 3개의 waypoint가 있어야 곡률 계산 가능
        if (points.size() < 3)
        {
            return;
        }

        // 첫 번째 점과 마지막 점은
        // 양쪽 점을 모두 사용할 수 없으므로 일단 0으로 설정
        points.front().raw_kappa = 0.0;
        points.front().signed_kappa = 0.0;

        points.back().raw_kappa = 0.0;
        points.back().signed_kappa = 0.0;

        for (size_t i = 1; i + 1 < points.size(); ++i)
        {
            // 이전 waypoint
            const double x1 = points[i - 1].x;
            const double y1 = points[i - 1].y;

            // 현재 waypoint
            const double x2 = points[i].x;
            const double y2 = points[i].y;

            // 다음 waypoint
            const double x3 = points[i + 1].x;
            const double y3 = points[i + 1].y;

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
                points[i].raw_kappa = 0.0;
                points[i].signed_kappa = 0.0;
                continue;
            }

            // 2차원 외적
            // 부호를 이용해서 좌/우회전 방향 구분
            const double cross = dx1 * dy2 - dy1 * dx2;

            // 세 점을 지나는 원을 이용한 signed curvature 계산
            const double kappa = 2.0 * cross / (a * b * c);

            points[i].raw_kappa = kappa;
            points[i].signed_kappa = kappa;
        }

        const int window_radius = 5;

        std::vector<double> original_kappa(points.size());

        for (size_t i = 0; i < points.size(); ++i)
        {
            original_kappa[i] = points[i].signed_kappa;
        }

        for (size_t i = 0; i < points.size(); ++i)
        {
            double sum = 0.0;
            int count = 0;

            const int start_idx = std::max(0, static_cast<int>(i) - window_radius);

            const int end_idx =
                std::min(
                    static_cast<int>(points.size()) - 1,
                    static_cast<int>(i) + window_radius);

            for (int j = start_idx; j <= end_idx; ++j)
            {
                sum += original_kappa[j];
                count++;
            }

            if (count > 0)
            {
                points[i].signed_kappa = sum / static_cast<double>(count);
            }
        }
    }

    // path_ 용 진입점 (생성자에서 1회 호출) - 실제 계산은 calculateCurvature 공유.
    void calculatePathCurvature()
    {
        calculateCurvature(path_);
        ROS_INFO("[PATH] 경로 곡률 계산 완료.");
    }

    // ========================================================================
    // 곡률 기반 연속 속도 프로파일 (2026-09-05 추가)
    //
    // 기존 SHARP/CURVE -> 18.0km/h 고정 방식을, 곡률 크기에 정확히 비례하는
    // 연속 속도로 대체함. 예전에 다른 프로젝트(MATLAB/C++ 양쪽)에서 실측
    // 검증했던 것과 동일한 3단계 방식:
    //   1) 각 점의 곡률 기반 순간 최대속도: v = sqrt(횡가속도한계 / |kappa|)
    //   2) Backward pass: 코너 진입 전 미리 감속할 거리 확보(뒤에서부터 역산)
    //   3) Forward pass: 코너 탈출 후 급가속 방지
    //
    // 경로가 폐루프(closed loop)라는 전제로 인덱스를 순환(mod) 처리함 - 지금
    // 쓰는 path_smooth_closed.csv가 실제로 폐루프임을 이미 확인했음.
    // ========================================================================

    void computeVelocityProfile()
    {
        const size_t n = path_.size();

        if (n < 3)
        {
            return;
        }

        // 점 사이 거리(ds) 미리 계산 (i -> i+1, 마지막 점은 첫 점으로 순환)
        std::vector<double> ds(n);

        for (size_t i = 0; i < n; ++i)
        {
            const size_t next = (i + 1) % n;

            ds[i] = std::hypot(path_[next].x - path_[i].x, path_[next].y - path_[i].y);
        }

        const double v_min_mps = min_speed_kph_ / 3.6;
        const double v_max_mps = max_speed_kph_ / 3.6;

        // 1) 곡률 기반 순간 최대속도
        for (size_t i = 0; i < n; ++i)
        {
            const double kappa = std::abs(path_[i].signed_kappa);

            double v_curve = v_max_mps;

            if (kappa > 1e-4)
            {
                v_curve = std::sqrt(max_lateral_accel_ / kappa);
            }

            path_[i].target_v = clampValue(v_curve, v_min_mps, v_max_mps);
        }

        // 2) Backward pass: 코너 진입 전 사전 감속 (폐루프라 2바퀴 돌려서 수렴)
        for (int pass = 0; pass < 2; ++pass)
        {
            for (int i = static_cast<int>(n) - 1; i >= 0; --i)
            {
                const size_t idx = static_cast<size_t>(i);
                const size_t next = (idx + 1) % n;

                const double v_allow = std::sqrt(
                    path_[next].target_v * path_[next].target_v +
                    2.0 * profile_max_decel_ * ds[idx]);

                if (v_allow < path_[idx].target_v)
                {
                    path_[idx].target_v = v_allow;
                }
            }
        }

        // 3) Forward pass: 코너 탈출 후 안정적인 가속 한계
        for (int pass = 0; pass < 2; ++pass)
        {
            for (size_t i = 0; i < n; ++i)
            {
                const size_t prev = (i + n - 1) % n;

                const double v_allow = std::sqrt(
                    path_[prev].target_v * path_[prev].target_v +
                    2.0 * profile_max_accel_ * ds[prev]);

                if (v_allow < path_[i].target_v)
                {
                    path_[i].target_v = v_allow;
                }
            }
        }

        ROS_INFO(
            "[PATH] 곡률기반 속도 프로파일 계산 완료 (횡가속도한계=%.2fm/s^2, "
            "범위 %.1f~%.1fkm/h)",
            max_lateral_accel_,
            min_speed_kph_,
            max_speed_kph_);
    }
    // ========================================================================
    // Odometry Callback
    //
    // 차량 위치 기준:
    // Rear Axle Center
    // ========================================================================

    void odomCallback(const nav_msgs::Odometry::ConstPtr &msg)
    {
        // --------------------------------------------------------------------
        // Position
        // --------------------------------------------------------------------

        current_x_ = msg->pose.pose.position.x;

        current_y_ = msg->pose.pose.position.y;

        current_z_ = msg->pose.pose.position.z;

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

        m.getRPY(roll, pitch, current_yaw_);

        current_yaw_ = normalizeAngle(current_yaw_);

        // --------------------------------------------------------------------
        // Current Speed
        //
        // odometry의 차량 longitudinal velocity 사용
        // --------------------------------------------------------------------

        // /ego_status 가 최근(0.3초 안)에 왔으면 그 속도를 쓰고(egoStatusCallback 이 설정), 아니면 /odom 속도로 대체한다.
        if (!(use_ego_speed_ && !ego_speed_time_.isZero() &&
              (ros::Time::now() - ego_speed_time_).toSec() <= 0.3))
        {
            current_speed_ = std::abs(msg->twist.twist.linear.x);
        }

        is_odom_received_ = true;
    }

    // ========================================================================
    // /ego_status Callback - 시뮬 기준 실제 차속(km/h, 차체 종방향)
    // ========================================================================

    void egoStatusCallback(const morai_msgs::EgoVehicleStatus::ConstPtr &msg)
    {
        if (!use_ego_speed_)
        {
            return;
        }

        current_speed_ = std::abs(msg->velocity.x) / 3.6;
        ego_speed_time_ = ros::Time::now();
    }

    // ========================================================================
    // IMU Callback
    //
    // 기본 제어에는 사용하지 않지만
    // 향후 분석 및 확장을 위해 수신
    // ========================================================================

    void imuCallback(const sensor_msgs::Imu::ConstPtr &msg)
    {
        current_yaw_rate_ = msg->angular_velocity.z;

        is_imu_received_ = true;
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
            const double dx = lattice_path_[i + 1].x - lattice_path_[i].x;

            const double dy = lattice_path_[i + 1].y - lattice_path_[i].y;

            lattice_path_[i].yaw = std::atan2(dy, dx);
        }

        lattice_path_.back().yaw = lattice_path_[lattice_path_.size() - 2].yaw;
    }
    // ========================================================================

    // lattice_path_ 용 진입점 (latticePathCallback 에서 매 수신마다 호출) -
    // 실제 계산은 calculateCurvature 공유.
    void calculateLatticeCurvature()
    {
        calculateCurvature(lattice_path_);
    }
    void latticePathCallback(const nav_msgs::Path::ConstPtr &msg)
    {
        // ------------------------------------------------------------
        // 1. 원본 nav_msgs::Path 저장
        // ------------------------------------------------------------

        latest_lattice_path_ = *msg;

        // ------------------------------------------------------------
        // 2. 수신 시간 저장
        // ------------------------------------------------------------

        last_lattice_path_time_ = ros::Time::now();

        is_lattice_path_received_ = true;

        // ------------------------------------------------------------
        // 3. nav_msgs::Path -> PathPoint 변환
        // ------------------------------------------------------------

        lattice_path_.clear();

        lattice_path_.reserve(msg->poses.size());

        for (const auto &pose_stamped : msg->poses)
        {
            PathPoint point;

            point.x = pose_stamped.pose.position.x;

            point.y = pose_stamped.pose.position.y;

            point.z = pose_stamped.pose.position.z;

            // yaw는 다음 단계에서 XY 경로로 직접 계산
            point.yaw = 0.0;

            // curvature도 다음 단계에서 계산
            point.raw_kappa = 0.0;

            point.signed_kappa = 0.0;

            lattice_path_.push_back(point);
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

    void targetVelocityCallback(const std_msgs::Float64::ConstPtr &msg)
    {
        target_velocity_mps_ = std::max(0.0, msg->data);

        last_target_velocity_time_ = ros::Time::now();

        is_target_velocity_received_ = true;

        ROS_INFO_THROTTLE(
            1.0,
            "[PLANNING] /target_velocity received | %.2f m/s (%.2f km/h)",
            target_velocity_mps_,
            target_velocity_mps_ * 3.6);
    }
    // ========================================================================
    // Find Nearest Waypoint
    // ========================================================================

    size_t findNearestIndex(const std::vector<PathPoint> &tracking_path)
    {
        size_t best_idx = 0;

        double min_dist_sq = std::numeric_limits<double>::max();

        for (size_t i = 0; i < tracking_path.size(); ++i)
        {
            const double dx = tracking_path[i].x - current_x_;

            const double dy = tracking_path[i].y - current_y_;

            const double dist_sq = dx * dx + dy * dy;

            if (dist_sq < min_dist_sq)
            {
                min_dist_sq = dist_sq;

                best_idx = i;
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

        // 속도에 따라 커진 직진/커브 임계 (kappa_speed_boost 참고)
        const double boost_t = std::max(0.0, std::min(1.0,
            (current_speed_ - kappa_boost_v_lo_) /
                std::max(1e-6, kappa_boost_v_hi_ - kappa_boost_v_lo_)));
        const double straight_thr =
            straight_kappa_threshold_ * (1.0 + boost_t * (kappa_speed_boost_ - 1.0));

        // STRAIGHT -> CURVE
        const double straight_to_curve_threshold =
            straight_thr +
            straight_kappa_hysteresis_;

        // CURVE -> STRAIGHT 판단용
        const double curve_to_straight_threshold =
            std::max(
                0.0,
                straight_thr -
                    straight_kappa_hysteresis_);

        // CURVE -> SHARP
        const double curve_to_sharp_threshold = sharp_kappa_threshold_ + sharp_kappa_hysteresis_;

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
            const double kappa = std::abs(tracking_path[i].signed_kappa);

            // 디버깅/로그용 최대 곡률은 기존처럼 유지
            preview_max_kappa = std::max(preview_max_kappa, kappa);

            if (i + 1 >= tracking_path.size())
            {
                break;
            }

            // ------------------------------------------------------------
            // 현재 waypoint -> 다음 waypoint 실제 거리
            // ------------------------------------------------------------

            const double dx = tracking_path[i + 1].x - tracking_path[i].x;

            const double dy = tracking_path[i + 1].y - tracking_path[i].y;

            const double segment_length = std::hypot(dx, dy);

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

            max_curve_enter_run = std::max(max_curve_enter_run, curve_enter_run);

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

            max_curve_hold_run = std::max(max_curve_hold_run, curve_hold_run);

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

            max_sharp_enter_run = std::max(max_sharp_enter_run, sharp_enter_run);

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

            max_sharp_hold_run = std::max(max_sharp_hold_run, sharp_hold_run);

            // ------------------------------------------------------------
            // Preview 거리 누적
            // ------------------------------------------------------------

            accumulated_distance += segment_length;

            if (accumulated_distance >= curvature_preview_distance_)
            {
                break;
            }
        }

        // ========================================================================
        // 4. 연속거리 조건 만족 여부
        // ========================================================================

        const bool curve_enter_confirmed = max_curve_enter_run >= min_curve_continuous_distance;

        const bool curve_hold_confirmed = max_curve_hold_run >= min_curve_continuous_distance;

        const bool sharp_enter_confirmed = max_sharp_enter_run >= min_sharp_continuous_distance;

        const bool sharp_hold_confirmed = max_sharp_hold_run >= min_sharp_continuous_distance;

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
                lookahead_region_ = LOOKAHEAD_CURVE;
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
                lookahead_region_ = LOOKAHEAD_SHARP;
            }

            // CURVE에 해당하는 곡률이 충분히 지속되지 않으면
            // STRAIGHT로 복귀
            else if (!curve_hold_confirmed)
            {
                lookahead_region_ = LOOKAHEAD_STRAIGHT;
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
                lookahead_region_ = LOOKAHEAD_CURVE;
            }

            break;

        default:

            lookahead_region_ = LOOKAHEAD_STRAIGHT;

            break;
        }

        // ========================================================================
        // 6. 현재 상태에 따른 Look-ahead 반환
        // ========================================================================

        if (lookahead_region_ == LOOKAHEAD_SHARP)
        {
            return sharp_lookahead_;
        }

        if (lookahead_region_ == LOOKAHEAD_CURVE)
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
        double accumulated_distance = 0.0;

        target_idx = nearest_idx;

        for (size_t i = nearest_idx; i + 1 < tracking_path.size(); ++i)
        {
            const double x1 = tracking_path[i].x;

            const double y1 = tracking_path[i].y;

            const double z1 = tracking_path[i].z;

            const double x2 = tracking_path[i + 1].x;

            const double y2 = tracking_path[i + 1].y;

            const double z2 = tracking_path[i + 1].z;

            const double dx = x2 - x1;

            const double dy = y2 - y1;

            const double dz = z2 - z1;

            const double segment_length = std::hypot(dx, dy);

            if (accumulated_distance + segment_length >= lookahead_distance_)
            {
                const double remaining = lookahead_distance_ - accumulated_distance;

                const double ratio = remaining / std::max(segment_length, 1e-6);

                PathPoint target;

                target.x = x1 + ratio * dx;

                target.y = y1 + ratio * dy;

                target.z = z1 + ratio * dz;

                const double yaw1 = tracking_path[i].yaw;

                const double yaw2 = tracking_path[i + 1].yaw;

                const double delta_yaw = normalizeAngle(yaw2 - yaw1);

                target.yaw = normalizeAngle(yaw1 + ratio * delta_yaw);

                target_idx = i + 1;

                const double path_offset = 0.20;

                target.x += -std::sin(target.yaw) * path_offset;

                target.y += std::cos(target.yaw) * path_offset;

                return target;
            }

            accumulated_distance += segment_length;
        }

        target_idx = tracking_path.size() - 1;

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

    double computePurePursuit(const PathPoint &target, double &alpha, double &actual_lookahead)
    {
        // --------------------------------------------------------------------
        // Vehicle -> Target
        // --------------------------------------------------------------------

        const double dx = target.x - current_x_;

        const double dy = target.y - current_y_;

        // --------------------------------------------------------------------
        // Target Direction
        // --------------------------------------------------------------------

        const double target_angle = std::atan2(dy, dx);

        // --------------------------------------------------------------------
        // Relative Angle
        // --------------------------------------------------------------------

        alpha = normalizeAngle(target_angle - current_yaw_);

        // --------------------------------------------------------------------
        // Actual geometric distance
        // --------------------------------------------------------------------

        actual_lookahead = std::hypot(dx, dy);

        actual_lookahead = std::max(actual_lookahead, 0.5);

        // --------------------------------------------------------------------
        // Pure Pursuit Steering
        // --------------------------------------------------------------------

        double steering = std::atan2(2.0 * wheelbase_ * std::sin(alpha),

                                     actual_lookahead);

        // --------------------------------------------------------------------
        // MORAI steering limit
        //
        // ±40 deg = ±0.698 rad
        // --------------------------------------------------------------------

        steering = clampValue(steering, -max_steer_, max_steer_);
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
        filtered_steering_ = clampValue(filtered_steering_, -max_steer_, max_steer_);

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

    void computePID(double target_speed, double &accel, double &brake)
    {
        if (require_target_velocity_ && target_speed <= 0.01)
        {
            // Explicit stop/hold overrides residual positive PID integral.
            accel = 0.0;
            brake = 0.65;
            integral_error_ = 0.0;
            prev_speed_error_ = 0.0;
            return;
        }
        const double speed_error = target_speed - current_speed_;

        // --------------------------------------------------------------------
        // Integral
        // --------------------------------------------------------------------

        // 목표에서 멀리 떨어진 가속/감속 구간(|e| > band)에서는 적분하지 않고,
        // 목표 위로 넘어간(e<0) 상태에서 적분이 양수면 빠르게 풀어준다.
        if (speed_error < 0.0 && integral_error_ > 0.0)
        {
            integral_error_ += speed_error * control_period_ * integral_unwind_gain_;
            integral_error_ = std::max(integral_error_, 0.0);
        }
        else if (std::fabs(speed_error) <= integral_band_mps_)
        {
            integral_error_ += speed_error * control_period_;
        }

        integral_error_ = clampValue(integral_error_, -integral_limit_, integral_limit_);

        // --------------------------------------------------------------------
        // Derivative
        // --------------------------------------------------------------------

        const double derivative = (speed_error - prev_speed_error_) / control_period_;

        prev_speed_error_ = speed_error;

        // --------------------------------------------------------------------
        // PID
        // --------------------------------------------------------------------

        const double p_term = kp_ * speed_error;
        const double i_term = ki_ * integral_error_;
        const double d_term = kd_ * derivative;

        const double pid_output =
            p_term + i_term + d_term;

        // CSV 로그 저장용
        last_speed_error_ = speed_error;
        last_pid_p_ = p_term;
        last_pid_i_ = i_term;
        last_pid_d_ = d_term;
        last_pid_output_ = pid_output;

        // --------------------------------------------------------------------
        // PID -> MORAI accel / brake
        // --------------------------------------------------------------------

        accel = 0.0;

        brake = 0.0;

        if (pid_output >= 0.0)
        {
            accel = clampValue(pid_output, 0.0, 1.0);

            brake = 0.0;
        }
        else
        {
            accel = 0.0;

            brake = clampValue(-pid_output, 0.0, 0.65);
        }
    }

    // ========================================================================
    // Main Control Loop
    // ========================================================================

    void controlLoop(const ros::TimerEvent &)
    {
        // --------------------------------------------------------------------
        // Wait for vehicle state
        // --------------------------------------------------------------------

        if (!is_odom_received_)
        {
            return;
        }

        const ros::Time now = ros::Time::now();

        const double lattice_timeout_sec = 0.3;

        const bool lattice_fresh =
            is_lattice_path_received_ &&
            lattice_path_.size() >= 2 &&
            (now - last_lattice_path_time_).toSec() <=
                lattice_timeout_sec;

        const std::vector<PathPoint> &tracking_path = lattice_fresh ? lattice_path_ : path_;

        const char *path_source = lattice_fresh ? "LATTICE" : "CSV";

        if (tracking_path.size() < 2)
        {
            ROS_WARN_THROTTLE(1.0, "[CONTROL] No valid tracking path");

            return;
        }
        const size_t nearest_idx = findNearestIndex(tracking_path);

        // ====================================================================
        // Path Tracking Error
        // ====================================================================

        // nearest waypoint
        const double path_yaw = tracking_path[nearest_idx].yaw;

        const double path_offset = lattice_fresh ? 0.0 : 0.20;

        const double path_x = tracking_path[nearest_idx].x - std::sin(path_yaw) * path_offset;

        const double path_y = tracking_path[nearest_idx].y + std::cos(path_yaw) * path_offset;

        // Offset Path -> Vehicle position difference
        const double error_dx = current_x_ - path_x;

        const double error_dy = current_y_ - path_y;

        // Lateral Error
        // + : offset path 기준 왼쪽
        // - : offset path 기준 오른쪽
        const double lateral_error = -std::sin(path_yaw) * error_dx + std::cos(path_yaw) * error_dy;

        // Heading Error
        // 평행이동만 했으므로 path yaw는 그대로 사용
        const double heading_error = normalizeAngle(current_yaw_ - path_yaw);

        // ====================================================================
        // 2. Curvature-based Adaptive Look-ahead
        // ====================================================================

        double preview_max_kappa = 0.0;

        // ====================================================================
        // 2-1. Curvature-based Target Look-ahead
        // ====================================================================

        double target_lookahead =
            updateLookaheadFromCurvature(
                tracking_path,
                nearest_idx,
                preview_max_kappa);

        // 속도 비례: 구간별 기본 거리가 하한, 속도 x 계수가 더 크면 그만큼(상한까지) 더 멀리 본다.
        if (lookahead_region_ == LOOKAHEAD_STRAIGHT)
        {
            target_lookahead = std::max(
                target_lookahead,
                std::min(ld_straight_max_, ld_gain_straight_ * current_speed_));
        }
        else if (lookahead_region_ == LOOKAHEAD_CURVE)
        {
            target_lookahead = std::max(
                target_lookahead,
                std::min(ld_curve_max_, ld_gain_curve_ * current_speed_));
        }

        // ====================================================================
        // 2-2. Look-ahead Rate Limiter
        // ====================================================================

        const double ld_error = target_lookahead - filtered_lookahead_;

        // Ld 증가
        if (ld_error > 0.0)
        {
            const double max_step = lookahead_rate_up_ * control_period_;

            filtered_lookahead_ += std::min(ld_error, max_step);
        }

        // Ld 감소
        else if (ld_error < 0.0)
        {
            const double max_step = lookahead_rate_down_ * control_period_;

            filtered_lookahead_ += std::max(ld_error, -max_step);
        }

        // 실제 Pure Pursuit에서 사용할 Ld
        lookahead_distance_ = filtered_lookahead_;

        // ====================================================================
        // 3. Find Look-ahead Target
        // ====================================================================

        size_t target_idx = nearest_idx;

        const PathPoint target = findLookaheadTarget(tracking_path, nearest_idx, target_idx);

        // ====================================================================
        // 3. Pure Pursuit 조향 계산
        // ====================================================================

        double alpha = 0.0;
        double actual_lookahead = 0.0;

        // 기존 Pure Pursuit가 계산한 Feedback 조향각
        const double steering_pp = computePurePursuit(target, alpha, actual_lookahead);

        // ====================================================================
        // 4. 경로 곡률 기반 Feedforward 조향
        // ====================================================================

        // Look-ahead target 지점의 곡률 사용
        const double path_curvature = tracking_path[target_idx].signed_kappa;

        // ====================================================================
        // 5. 최종 조향각 계산
        // ====================================================================

        // Pure Pursuit Feedback
        // +
        // Curvature Feedforward
        const double k_heading = 0.25;

        double steering_heading = -k_heading * heading_error;

        // Heading correction 최대 ±3 deg
        const double max_heading_correction = 5.0 * M_PI / 180.0;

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

        double steering_lateral = -std::atan2(k_lateral * lateral_error, current_speed_ + v_soft);

        // ====================================================================
        // 6. 최종 조향각
        //
        // Pure Pursuit
        // + Curvature Feedforward
        // + Heading Feedback
        // + Lateral Feedback
        // ====================================================================

        const double pp_gain = 1.45;
        double steering = pp_gain * steering_pp + steering_heading + steering_lateral;

        // MORAI 최대 조향각 제한
        // ±40 deg ≈ ±0.698 rad
        steering = clampValue(steering, -max_steer_, max_steer_);

        // ====================================================================
        // 6. Reference Speed
        // ====================================================================

        // ====================================================================
        // 6. Curvature-based Target Speed (연속 프로파일 조회)
        //
        // !!! 2026-09-05 수정 !!! SHARP/CURVE 구간이면 무조건 18.0km/h로
        // 고정하던 걸 없애고, computeVelocityProfile()이 미리 계산해둔
        // 지점별 target_v를 그대로 씀 - 곡률이 살짝 넘든 심하게 굽든 뭉뚱그려
        // 18km/h로 취급되던 문제가 없어지고, 코너 진입 전 미리 감속(backward
        // pass)까지 반영됨. lookahead_region_(SHARP/CURVE 분류)은 이제 이
        // 속도 결정에는 안 쓰이고, 여전히 조향 lookahead 거리 조절에만 쓰임.
        //
        // !!! CONFIRM 중요 !!! target_v는 원본 path_에서만 계산해뒀음
        // (lattice_path_는 매번 새로 생기는 회피용 임시 경로라 target_v가
        // 없음 - 항상 0). 조향은 회피 중이면 tracking_path(=lattice_path_)를
        // 따라가지만, 속도는 그거랑 무관하게 항상 원본 path_ 기준으로 별도
        // 조회함 - 안 그러면 회피 중에 target_v=0이 돼서 차가 멈춰버림.
        // ====================================================================

        const size_t speed_ref_idx = findNearestIndex(path_);

        const double curvature_speed_kph = path_[speed_ref_idx].target_v * 3.6;

        // km/h -> m/s
        const double curvature_speed_mps = path_[speed_ref_idx].target_v;

        // ====================================================================
        // 6-1. FSM Target Velocity
        // ====================================================================

        const double velocity_timeout_sec = 0.5;

        const bool target_velocity_fresh =
            is_target_velocity_received_ &&
            (now - last_target_velocity_time_).toSec() <=
                velocity_timeout_sec;

        const char *speed_source = target_velocity_fresh ? "FSM" : "CURVATURE";

        double target_speed = curvature_speed_mps;

        if (target_velocity_fresh)
        {
            target_speed = use_curvature_profile_
                               ? std::min(curvature_speed_mps, target_velocity_mps_)
                               : target_velocity_mps_;
        }
        else if (require_target_velocity_) {
            target_speed = 0.0;
            speed_source = "STALE_STOP";
        }

        // --------------------------------------------------------------------
        // 속도 상한 (max_speed_kph). 곡률 프로파일과 FSM 요구 위에 있다.
        //
        // 상한이 실제로 걸린 프레임은 speed_source 를 "CAP" 으로 바꿔 남긴다.
        // 조용히 자르면 "왜 안 빨라지지" 를 로그로 추적할 수 없다.
        // --------------------------------------------------------------------
        if (target_speed > max_speed_mps_)
        {
            target_speed = max_speed_mps_;

            speed_source = "CAP";
        }

        // 로그용 km/h
        const double target_speed_kph = target_speed * 3.6;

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
        // STOP HOLD
        //
        // Planning에서 신호등 STOP 등으로 target_speed = 0이 들어오고
        // 차량이 거의 정지했으면 brake = 1.0으로 정지 상태 유지
        //
        // target_speed, current_speed_ 단위 = m/s
        // ====================================================================

        const double stop_target_threshold = 0.05; // 약 0.18 km/h
        const double stop_speed_threshold = 0.15;  // 약 0.54 km/h

        if (target_speed <= stop_target_threshold &&
            current_speed_ <= stop_speed_threshold)
        {
            accel = 0.0;
            brake = 1.0;

            // 정지 중 PID 적분항이 쌓이지 않도록 초기화
            integral_error_ = 0.0;
            prev_speed_error_ = 0.0;
        }

        // ====================================================================
        // 8. MORAI Control Command
        // ====================================================================

        morai_msgs::CtrlCmd cmd;

        // Throttle control mode
        cmd.longlCmdType = 1;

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

        cmd.front_steer = steering;

        cmd.rear_steer = 0.0;

        // ------------------------------------------------------------
        // Longitudinal
        // ------------------------------------------------------------

        cmd.accel = accel;

        cmd.brake = brake;

        // longlCmdType = 1일 때 사용하지 않음
        cmd.velocity = 0.0;

        cmd.acceleration = 0.0;

        // ====================================================================
        // 7. Publish
        // ====================================================================

        pub_ctrl_.publish(cmd);

        // ====================================================================
        // 8. Debug Log
        // ====================================================================
        if (csv_log_.is_open())
        {
            const double elapsed_time = (ros::Time::now() - log_start_time_).toSec();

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
                << target_speed_kph << ","

                << last_speed_error_ << ","
                << last_pid_p_ << ","
                << last_pid_i_ << ","
                << last_pid_d_ << ","
                << last_pid_output_ << ","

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
        ROS_INFO_THROTTLE(0.2,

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

                          current_x_, current_y_,

                          current_yaw_,

                          lateral_error,

                          heading_error, heading_error * 180.0 / M_PI,

                          current_speed_ * 3.6, target_speed_kph,

                          actual_lookahead,

                          target.x, target.y,

                          alpha,

                          steering_pp * 180.0 / M_PI,
                          steering_heading * 180.0 / M_PI,
                          steering_lateral * 180.0 / M_PI,
                          steering * 180.0 / M_PI,

                          accel, brake, path_source, speed_source);
    }
};

// ============================================================================
// Main
// ============================================================================

int main(int argc, char **argv)
{
    ros::init(argc, argv, "vehicle_control");

    ros::NodeHandle nh;

    ros::NodeHandle pnh("~");

    VehicleControllerNode controller(nh, pnh);

    ros::spin();

    return 0;
}
