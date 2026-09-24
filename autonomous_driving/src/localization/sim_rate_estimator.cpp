// ============================================================================
// sim_rate_estimator.cpp
//   sim_rate_estimator.py를 C++로 이식. 원본 파이썬 노드가 하던 일(GT 없이
//   MORAI 시뮬 배속 r을 온라인으로 추정해서 /sim_rate로 발행)을 그대로 함.
//   로직/파라미터/수식은 원본과 최대한 동일하게 유지함 - 포팅 과정에서 값이
//   달라지면 원본이 이미 검증한 결과(GT 대비 평균 +4.1%, RMS 7.2%)가 재현
//   안 될 수 있어서, 임의로 "개선"하지 않고 그대로 옮기는 걸 우선함.
//
// 왜 필요한가 (원본 파이썬 docstring 요약)
//   MORAI는 물리를 "시뮬 시간"으로 돌린다. 머신이 버거우면 벽시계 1초 동안
//   시뮬은 r초분만 진행한다. 우리 스택엔 /clock이 없어 모든 스탬프가 벽시계라,
//   "시뮬 속도 × 벽시계 dt"로 위치를 적분하면 위치가 1/r배로 과전진한다.
//   이 노드는 GPS(/odometry/gps, EKF 이전 신호) vs 속도계+IMU헤딩으로 예측한
//   변위를 비교해서 r = 실제변위/예측변위 를 실시간으로 추정만 하고 발행한다.
//   GPS가 끊기면(터널 등) IMU 도착빈도(시뮬시간 주기로 나옴)로 대체 추정한다.
//
// 입력: /imu, /ego_status, /odometry/gps
// 출력: /sim_rate (std_msgs/Float64)
// ============================================================================

#include <ros/ros.h>
#include <sensor_msgs/Imu.h>
#include <morai_msgs/EgoVehicleStatus.h>
#include <nav_msgs/Odometry.h>
#include <std_msgs/Float64.h>

#include <deque>
#include <cmath>
#include <algorithm>
#include <map>
#include <string>

namespace {

double yawFromQuat(const geometry_msgs::Quaternion& q) {
    double siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
    double cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
    return std::atan2(siny_cosp, cosy_cosp);
}

struct GpsSample { double t, x, y; };
struct MotionSample { double t, v, yaw; };

}  // namespace

class SimRateEstimator {
public:
    SimRateEstimator(ros::NodeHandle& nh, ros::NodeHandle& pnh) {
        pnh.param("window_sec", window_, 4.0);
        pnh.param("min_speed", min_speed_, 3.0);
        pnh.param("alpha", alpha_, 0.1);
        pnh.param("clamp_lo", clamp_lo_, 0.2);
        pnh.param("clamp_hi", clamp_hi_, 1.5);
        pnh.param("max_gps_gap", max_gap_, 1.0);
        pnh.param("gps_stale_sec", gps_stale_, 1.5);
        pnh.param("imu_window_sec", imu_window_, 2.0);

        reject_["짧은창"] = 0;
        reject_["GPS끊김"] = 0;
        reject_["저속"] = 0;
        reject_["범위밖"] = 0;

        pub_ = nh.advertise<std_msgs::Float64>("/sim_rate", 1);
        imu_sub_ = nh.subscribe("/imu", 10, &SimRateEstimator::cbImu, this);
        ego_sub_ = nh.subscribe("/ego_status", 10, &SimRateEstimator::cbEgo, this);
        gps_sub_ = nh.subscribe("/odometry/gps", 10, &SimRateEstimator::cbGps, this);
        pub_timer_ = nh.createTimer(ros::Duration(0.1), &SimRateEstimator::cbPub, this);

        ROS_INFO("[sim_rate] start - window %.1fs, 최저속도 %.1f m/s", window_, min_speed_);
    }

    ~SimRateEstimator() { finish(); }

private:
    // ---- 파라미터 ----
    double window_, min_speed_, alpha_, clamp_lo_, clamp_hi_, max_gap_;
    double gps_stale_, imu_window_;

    // ---- 상태 ----
    std::deque<GpsSample> gps_;
    std::deque<MotionSample> motion_;
    double yaw_ = 0.0;
    bool has_yaw_ = false;

    bool has_ema_ = false;
    double ema_n_ = 0.0, ema_d_ = 0.0;  // 실제 변위 / 예측 변위 EMA
    std::vector<double> raw_;
    std::map<std::string, int> reject_;

    std::deque<double> imu_times_;
    bool has_n_ratio_ = false;
    double n_ratio_ = 0.0;             // imuHz / r (GPS 있을 때 배움)
    ros::Time last_est_;
    bool has_last_est_ = false;
    bool fallback_ = false;
    double fallback_secs_ = 0.0;

    ros::Publisher pub_;
    ros::Subscriber imu_sub_, ego_sub_, gps_sub_;
    ros::Timer pub_timer_;

    // ── 입력 ──────────────────────────────────────────────────────────
    void cbImu(const sensor_msgs::Imu::ConstPtr& m) {
        yaw_ = yawFromQuat(m->orientation);
        has_yaw_ = true;
        // 도착 시각만 쌓는다. 내용은 안 본다 - 빈도 자체가 배속 신호다.
        double now = ros::Time::now().toSec();
        imu_times_.push_back(now);
        double cutoff = imu_times_.back() - imu_window_;
        while (imu_times_.size() > 2 && imu_times_.front() < cutoff) {
            imu_times_.pop_front();
        }
    }

    bool imuHz(double& hz_out) const {
        if (imu_times_.size() < 5) return false;
        double span = imu_times_.back() - imu_times_.front();
        if (span <= 0.5) return false;
        hz_out = (static_cast<double>(imu_times_.size()) - 1.0) / span;
        return true;
    }

    void cbEgo(const morai_msgs::EgoVehicleStatus::ConstPtr& m) {
        if (!has_yaw_) return;
        // velocity는 km/h다 (원본 파이썬 주석 그대로 - udp_bridge 기준).
        motion_.push_back({m->header.stamp.toSec(), m->velocity.x / 3.6, yaw_});
        prune(motion_);
    }

    void cbGps(const nav_msgs::Odometry::ConstPtr& m) {
        gps_.push_back({m->header.stamp.toSec(),
                         m->pose.pose.position.x, m->pose.pose.position.y});
        prune(gps_);
        estimate();
    }

    template <typename Deque>
    void prune(Deque& dq) {
        if (dq.empty()) return;
        double cutoff = dq.back().t - window_ * 1.5;
        while (dq.size() > 2 && dq.front().t < cutoff) {
            dq.pop_front();
        }
    }

    // ── 추정 ──────────────────────────────────────────────────────────
    void estimate() {
        if (gps_.size() < 3 || motion_.size() < 3) return;

        const double t2 = gps_.back().t, x2 = gps_.back().x, y2 = gps_.back().y;

        int left = -1;
        for (size_t i = 0; i < gps_.size(); ++i) {
            if (gps_[i].t >= t2 - window_) { left = static_cast<int>(i); break; }
        }
        if (left < 0 || static_cast<size_t>(left) >= gps_.size() - 1) return;

        const double t1 = gps_[left].t, x1 = gps_[left].x, y1 = gps_[left].y;
        if (t2 - t1 < window_ * 0.7) { reject_["짧은창"]++; return; }

        for (size_t i = static_cast<size_t>(left); i + 1 < gps_.size(); ++i) {
            if (gps_[i + 1].t - gps_[i].t > max_gap_) { reject_["GPS끊김"]++; return; }
        }

        std::vector<MotionSample> seg;
        for (const auto& s : motion_) {
            if (s.t >= t1 && s.t <= t2) seg.push_back(s);
        }
        if (seg.size() < 3 || seg.front().t - t1 > 0.5 || t2 - seg.back().t > 0.5) {
            reject_["짧은창"]++; return;
        }
        double min_v = seg[0].v;
        for (const auto& s : seg) min_v = std::min(min_v, s.v);
        if (min_v < min_speed_) { reject_["저속"]++; return; }

        // 예측 변위: 시뮬 속도를 IMU 헤딩 방향으로 벽시계 시간만큼 적분(사다리꼴)
        double px = 0.0, py = 0.0;
        for (size_t i = 0; i + 1 < seg.size(); ++i) {
            const auto& a = seg[i];
            const auto& b = seg[i + 1];
            double dt = b.t - a.t;
            px += 0.5 * (a.v * std::cos(a.yaw) + b.v * std::cos(b.yaw)) * dt;
            py += 0.5 * (a.v * std::sin(a.yaw) + b.v * std::sin(b.yaw)) * dt;
        }
        double d_pred = std::hypot(px, py);
        if (d_pred <= 0.1) return;
        double d_real = std::hypot(x2 - x1, y2 - y1);

        double ratio = d_real / d_pred;
        if (!(clamp_lo_ <= ratio && ratio <= clamp_hi_)) { reject_["범위밖"]++; return; }

        // 비율이 아니라 분자·분모를 각각 EMA 한다 (원본 파이썬 머리말 참고 -
        // 창마다 이동거리가 달라서, 비율만 평균하면 편향됨).
        if (!has_ema_) {
            ema_n_ = d_real; ema_d_ = d_pred; has_ema_ = true;
        } else {
            ema_n_ = alpha_ * d_real + (1.0 - alpha_) * ema_n_;
            ema_d_ = alpha_ * d_pred + (1.0 - alpha_) * ema_d_;
        }
        double r_now = ema_n_ / ema_d_;
        raw_.push_back(r_now);
        last_est_ = ros::Time::now();
        has_last_est_ = true;

        // GPS가 있는 동안 "IMU 몇 Hz가 배속 1에 해당하는가"를 배워 둔다.
        double hz;
        if (imuHz(hz) && r_now > 0.05) {
            double n = hz / r_now;
            n_ratio_ = has_n_ratio_ ? (alpha_ * n + (1.0 - alpha_) * n_ratio_) : n;
            has_n_ratio_ = true;
        }
    }

    // ── 출력 ──────────────────────────────────────────────────────────
    void cbPub(const ros::TimerEvent&) {
        if (!has_ema_) return;  // 표본이 아예 없으면 아무것도 안 낸다.

        double r_gps = ema_n_ / ema_d_;
        bool stale = !has_last_est_ ||
                     (ros::Time::now() - last_est_).toSec() > gps_stale_;

        double r_out = r_gps;
        if (stale && has_n_ratio_) {
            double hz;
            if (imuHz(hz)) {
                double r_fb = hz / n_ratio_;
                if (clamp_lo_ <= r_fb && r_fb <= clamp_hi_) {
                    r_out = r_fb;
                    fallback_secs_ += 0.1;
                    if (!fallback_) {
                        ROS_WARN("[sim_rate] GPS 두절. IMU 빈도로 전환 (r %.3f -> %.3f)",
                                 r_gps, r_fb);
                    }
                    fallback_ = true;
                }
            }
        }
        if (fallback_ && !stale) {
            ROS_INFO("[sim_rate] GPS 복귀. 다시 GPS 기반으로.");
            fallback_ = false;
        }

        std_msgs::Float64 msg;
        msg.data = r_out;
        pub_.publish(msg);
    }

    void finish() {
        printf("\n[sim_rate] 결과\n");
        if (!raw_.empty()) {
            std::vector<double> s = raw_;
            std::sort(s.begin(), s.end());
            double median = (s.size() % 2 == 0)
                ? 0.5 * (s[s.size()/2 - 1] + s[s.size()/2])
                : s[s.size()/2];
            printf("  갱신 %zu회   r_hat 중앙값 %.3f   (10%%=%.3f  90%%=%.3f)   마지막 %.3f\n",
                   s.size(), median, s[s.size()/10], s[s.size()*9/10], raw_.back());
        } else {
            printf("  경고: 갱신이 하나도 없다.\n");
        }
        printf("  버린 창:");
        for (const auto& kv : reject_) printf(" %s %d", kv.first.c_str(), kv.second);
        printf("\n");
        if (has_n_ratio_) {
            printf("  IMU 빈도 환산계수 N = %.1f Hz (배속 1 기준)\n", n_ratio_);
        }
        printf("  GPS 두절 폴백 사용 시간: %.1f초\n\n", fallback_secs_);
    }
};

int main(int argc, char** argv) {
    ros::init(argc, argv, "sim_rate_estimator");
    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");
    SimRateEstimator node(nh, pnh);
    ros::spin();
    return 0;
}
