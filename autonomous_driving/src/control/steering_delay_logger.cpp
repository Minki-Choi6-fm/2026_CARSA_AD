#include <ros/ros.h>

#include <morai_msgs/CtrlCmd.h>
#include <sensor_msgs/Imu.h>

#include <fstream>
#include <iomanip>
#include <string>
#include <cmath>
#include <mutex>

// ============================================================
// Steering Delay Logger
//
// 목적:
//   /ctrl_cmd 의 front_steer 와
//   /imu 의 angular_velocity.z(yaw rate)를
//   동일한 시간축으로 CSV에 기록.
//
// 이후 MATLAB/Python에서 cross-correlation을 이용해
//   steer(t) -> yaw_rate(t)
// 사이의 시간 지연을 추정.
//
// CSV:
//   time_sec,
//   steer_cmd_rad,
//   yaw_rate_radps,
//   steer_rx_age_sec,
//   imu_rx_age_sec
//
// ============================================================

class SteeringDelayLogger
{
public:
    SteeringDelayLogger()
        : nh_(),
          pnh_("~"),
          steer_cmd_(0.0),
          yaw_rate_(0.0),
          steer_received_(false),
          imu_received_(false),
          log_hz_(50.0)
    {
        // --------------------------------------------------------
        // Parameters
        // --------------------------------------------------------
        pnh_.param<std::string>(
            "ctrl_topic",
            ctrl_topic_,
            "/ctrl_cmd"
        );

        pnh_.param<std::string>(
            "imu_topic",
            imu_topic_,
            "/imu"
        );

        pnh_.param<std::string>(
            "csv_path",
            csv_path_,
            "/root/steering_delay_log.csv"
        );

        pnh_.param<double>(
            "log_hz",
            log_hz_,
            50.0
        );

        if (log_hz_ <= 0.0)
        {
            ROS_WARN("Invalid log_hz %.2f. Using 50 Hz.", log_hz_);
            log_hz_ = 50.0;
        }

        // --------------------------------------------------------
        // Subscribers
        // queue_size를 크게 잡아서 순간적인 scheduling jitter 완화
        // --------------------------------------------------------
        ctrl_sub_ = nh_.subscribe(
            ctrl_topic_,
            100,
            &SteeringDelayLogger::ctrlCallback,
            this
        );

        imu_sub_ = nh_.subscribe(
            imu_topic_,
            200,
            &SteeringDelayLogger::imuCallback,
            this
        );

        // --------------------------------------------------------
        // CSV open
        // --------------------------------------------------------
        csv_.open(
            csv_path_,
            std::ios::out | std::ios::trunc
        );

        if (!csv_.is_open())
        {
            ROS_FATAL(
                "Failed to open CSV file: %s",
                csv_path_.c_str()
            );

            ros::shutdown();
            return;
        }

        csv_ << std::fixed << std::setprecision(9);

        csv_
            << "time_sec,"
            << "steer_cmd_rad,"
            << "yaw_rate_radps,"
            << "steer_rx_age_sec,"
            << "imu_rx_age_sec"
            << "\n";

        start_wall_time_ = ros::WallTime::now();

        last_steer_rx_wall_time_ = ros::WallTime::now();
        last_imu_rx_wall_time_   = ros::WallTime::now();

        // --------------------------------------------------------
        // Logging timer
        // WallTimer 사용:
        // ROS simulated time 설정과 독립적으로 실제 경과시간 기록
        // --------------------------------------------------------
        const double period_sec = 1.0 / log_hz_;

        log_timer_ = nh_.createWallTimer(
            ros::WallDuration(period_sec),
            &SteeringDelayLogger::logTimerCallback,
            this
        );

        ROS_INFO("=================================================");
        ROS_INFO(" Steering Delay Logger Started");
        ROS_INFO(" ctrl topic : %s", ctrl_topic_.c_str());
        ROS_INFO(" imu topic  : %s", imu_topic_.c_str());
        ROS_INFO(" CSV path   : %s", csv_path_.c_str());
        ROS_INFO(" log rate   : %.1f Hz", log_hz_);
        ROS_INFO("=================================================");
        ROS_INFO("Waiting for /ctrl_cmd and /imu...");
    }

    ~SteeringDelayLogger()
    {
        if (csv_.is_open())
        {
            csv_.flush();
            csv_.close();
        }
    }

private:

    // ============================================================
    // CtrlCmd callback
    // ============================================================
    void ctrlCallback(
        const morai_msgs::CtrlCmd::ConstPtr& msg)
    {
        std::lock_guard<std::mutex> lock(data_mutex_);

        // 네 MORAI CtrlCmd에서 사용하는 실제 전륜 조향 필드
        steer_cmd_ = msg->front_steer;

        steer_received_ = true;

        last_steer_rx_wall_time_ =
            ros::WallTime::now();
    }


    // ============================================================
    // IMU callback
    // ============================================================
    void imuCallback(
        const sensor_msgs::Imu::ConstPtr& msg)
    {
        std::lock_guard<std::mutex> lock(data_mutex_);

        // yaw rate [rad/s]
        yaw_rate_ =
            msg->angular_velocity.z;

        imu_received_ = true;

        last_imu_rx_wall_time_ =
            ros::WallTime::now();
    }


    // ============================================================
    // Fixed-rate logging callback
    // ============================================================
    void logTimerCallback(
        const ros::WallTimerEvent&)
    {
        double steer;
        double yaw_rate;

        bool steer_ok;
        bool imu_ok;

        ros::WallTime steer_rx_time;
        ros::WallTime imu_rx_time;

        {
            std::lock_guard<std::mutex> lock(data_mutex_);

            steer = steer_cmd_;
            yaw_rate = yaw_rate_;

            steer_ok = steer_received_;
            imu_ok = imu_received_;

            steer_rx_time =
                last_steer_rx_wall_time_;

            imu_rx_time =
                last_imu_rx_wall_time_;
        }

        // 두 토픽이 모두 들어오기 전에는 저장하지 않음
        if (!steer_ok || !imu_ok)
        {
            ROS_WARN_THROTTLE(
                2.0,
                "Waiting for data... ctrl=%d imu=%d",
                static_cast<int>(steer_ok),
                static_cast<int>(imu_ok)
            );

            return;
        }

        const ros::WallTime now =
            ros::WallTime::now();

        const double elapsed =
            (now - start_wall_time_).toSec();

        // 마지막 메시지가 도착한 뒤 얼마나 시간이 지났는지
        const double steer_age =
            (now - steer_rx_time).toSec();

        const double imu_age =
            (now - imu_rx_time).toSec();

        csv_
            << elapsed << ","
            << steer << ","
            << yaw_rate << ","
            << steer_age << ","
            << imu_age
            << "\n";

        // 매번 flush하면 디스크 I/O가 커질 수 있으므로
        // 주기적으로만 flush
        static int flush_count = 0;

        flush_count++;

        if (flush_count >= 50)
        {
            csv_.flush();
            flush_count = 0;
        }

        ROS_INFO_THROTTLE(
            1.0,
            "[DELAY LOGGER] "
            "t=%.2f "
            "steer=%+.4f rad "
            "yaw_rate=%+.4f rad/s "
            "steer_age=%.1f ms "
            "imu_age=%.1f ms",
            elapsed,
            steer,
            yaw_rate,
            steer_age * 1000.0,
            imu_age * 1000.0
        );
    }


private:

    // ROS
    ros::NodeHandle nh_;
    ros::NodeHandle pnh_;

    ros::Subscriber ctrl_sub_;
    ros::Subscriber imu_sub_;

    ros::WallTimer log_timer_;

    // Topics / parameters
    std::string ctrl_topic_;
    std::string imu_topic_;
    std::string csv_path_;

    double log_hz_;

    // CSV
    std::ofstream csv_;

    // Timing
    ros::WallTime start_wall_time_;
    ros::WallTime last_steer_rx_wall_time_;
    ros::WallTime last_imu_rx_wall_time_;

    // Shared data
    std::mutex data_mutex_;

    double steer_cmd_;
    double yaw_rate_;

    bool steer_received_;
    bool imu_received_;
};


// ============================================================
// main
// ============================================================
int main(int argc, char** argv)
{
    ros::init(
        argc,
        argv,
        "steering_delay_logger"
    );

    SteeringDelayLogger logger;

    // spinner를 분리하면 subscriber callback과
    // logging callback scheduling이 조금 더 안정적
    ros::AsyncSpinner spinner(2);

    spinner.start();

    ros::waitForShutdown();

    return 0;
}