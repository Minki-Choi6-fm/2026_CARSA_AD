// ============================================================================
// localization_node.cpp
//   [2026-08-08 전면 정리] 순수 "로컬라이제이션" 전용 노드.
//
//   Planning 팀 인터페이스 명세에 맞춰, 이 노드의 책임은 딱 하나다:
//     "GPS/IMU/차량속도계를 robot_localization이 먹을 수 있는 형태로 전처리하고,
//      최종 /odom(nav_msgs/Odometry, map 프레임 ENU)을 만들어 Planning에 낸다."
//
//   전체 파이프라인 [2026-09-09 재설계 - 위치와 자세/속도를 분리]:
//     /gps        -> GpsPreprocessor       -> /gps/fix               (NavSatFix)
//                                           -> /localization/gps_shadow (음영구간 신호)
//     /imu        -> ImuPreprocessor       -> /imu/ekf               (covariance 채운 Imu)
//     /ego_status -> EgoSpeedPreprocessor  -> /odom/wheel_speed      (종방향 속도)
//         |
//         +-> navsat_transform_node -> /odometry/gps  ─────────┐
//         +-> ekf_localization_node -> /odom/ekf_internal ─────┤ (자세/속도만 씀,
//                                       (내부용, launch에서 remap)│  위치는 버림)
//                                                                 v
//                                                          OdomBlender -> /odom
//   OdomBlender: GPS 정상이면 /odometry/gps 위치를 속도적분 없이 그대로 쓰고
//   (급가감속 스파이크가 애초에 낄 자리가 없어짐 - 2026-09-08 실측: 60~100km/h
//   급제동시 EKF 위치적분 방식이 1~2.5m씩 튀는 문제, Q튜닝/IMU가속도fusion으로도
//   근본 해결 안 됨), 음영구간(/localization/gps_shadow)일 땐 마지막 GPS 위치에서
//   ekf_internal의 twist+yaw로 추측항법. 복귀시엔 순간이동 없이 부드럽게 수렴.
//   자세(yaw)/속도(twist)는 그대로 ekf_localization_node 융합 결과를 씀 - 그건
//   원래 잘 맞았고 이번 문제의 원인도 아니었음. 상세 설계 근거는 OdomBlender
//   클래스 주석 참고.
//
//   !!! 이 파일에서 제거된 것들 (2026-08-08) !!!
//   1) WaypointPath 클래스 전체 + /localization/state 발행
//      -> 경로추종 오차(e_y/e_psi/kappa_ref/target_v) 계산은 "제어" 관심사지
//         로컬라이제이션이 아님. 제어 쪽으로 이관 대상.
//   2) RollingNoiseEstimator + adaptive_noise 경로 전체(구버전)
//      -> "최근 몇 초는 등속직진 운동" 가정이 코너링에서 계속 깨져서, 정상적인
//         회전을 노이즈로 오인하는 문제가 있었음. 계속 adaptive_noise=false로
//         꺼둔 채 방치돼 있던 죽은 코드라 통째로 삭제. 아래 RollingRmsEstimator/
//         AdaptiveGpsNoise가 그 자리를 대체하는 새 구현.
//   3) GPS 음영구역 호길이 지도매칭(/odom/map_matched)
//      -> 실측에서 음영구역 오차가 오히려 26m까지 튀어서 폐기.
//         나중에 MGeo 기반으로 제대로 다시 설계할 것.
//
//   !!! 시뮬 배속(sim_rate) 보정은 2026-10-03 에 완전히 삭제됨 !!!
//   팀 방침(승연 브랜치 2026-09-22)대로 sim_rate_estimator 노드와 이 파일의 배속 보정 블록(ImuPreprocessor의
//   ax, EgoSpeedPreprocessor의 vx/vy), speed/sim_rate_* 파라미터, /sim_rate 구독을 모두 뺐다. 이유: planning
//   은 /ego_status(시뮬 기준), control 은 /odom twist(r 곱해진 벽시계 기준)를 봐서 시간 기준이 어긋났다.
//   대가: 시뮬 단위 속도를 벽시계 dt 로 적분하므로 시뮬이 느리면(r<1) 터널 음영구간 추측항법의 종방향이
//   1/r 배 과전진한다. GPS 가 살아있으면 GPS 가 잡아준다.
// ============================================================================

#include <ros/ros.h>
#include <nav_msgs/Odometry.h>

#include <morai_msgs/GPSMessage.h>
#include <morai_msgs/EgoVehicleStatus.h>
#include <sensor_msgs/NavSatFix.h>
#include <sensor_msgs/Imu.h>
#include <std_msgs/Bool.h>
#include <std_msgs/Float64MultiArray.h>
#include <std_msgs/Float64.h>
#include <tf/transform_broadcaster.h>

#include <algorithm>
#include <boost/array.hpp>
#include <cmath>
#include <deque>
#include <memory>

// ============================================================================
// 1) GPS 전처리
//    morai_msgs/GPSMessage(우리 UDP 브릿지가 NMEA에서 만든 커스텀 타입)를
//    ROS 표준 sensor_msgs/NavSatFix로 변환. robot_localization은 표준 타입만
//    받으므로 이 변환이 필요함. 좌표변환(위경도->UTM)은 여기서 하지 않고
//    navsat_transform_node가 전담한다.
//
//    covariance: 실측한 GPS 노이즈(수평 표준편차 약 0.62m)를 고정값으로 넣음.
//    EKF가 "GPS를 얼마나 믿을지" 판단하는 근거가 되므로 반드시 채워야 함.
// ============================================================================
// !!! CONFIRM 2026-08-08 리팩터링 !!! GPS에서 쓰던 "롤링 윈도우 RMS" 로직을
// 재사용 가능한 형태로 분리 - IMU(gyro, accel)에도 똑같은 패턴을 적용하기 위함.
class RollingRmsEstimator {
public:
    RollingRmsEstimator(int window_size, double min_std, double max_std, double fallback_std)
        : window_size_(window_size), min_std_(min_std), max_std_(max_std),
          current_std_(fallback_std) {}

    void push(double residual) {
        window_.push_back(residual);
        if (static_cast<int>(window_.size()) > window_size_) window_.pop_front();
        if (static_cast<int>(window_.size()) >= std::min(5, window_size_)) {
            double sq_sum = 0.0;
            for (double v : window_) sq_sum += v * v;
            double rms = std::sqrt(sq_sum / window_.size());
            current_std_ = std::clamp(rms, min_std_, max_std_);
        }
    }

    double stdDev() const { return current_std_; }

private:
    int window_size_;
    double min_std_, max_std_;
    double current_std_;
    std::deque<double> window_;
};

// GPS 전용 - "연속 두 GPS점 사이 거리"(gps_dist) vs "속도계로 계산한 예상거리"
// (expected_dist)를 비교. residual은 노이즈가 두 점에 각각 한 번씩(총 두 번, 서로
// 독립) 섞여 들어간 값이라, 진짜 단일점 노이즈를 구하려면 √2로 나눠야 함(실측
// 확인: 안 나누면 EKF가 GPS를 실제보다 41% 과소평가해서 시간이 갈수록 드리프트가
// 쌓이는 문제가 있었음).
class AdaptiveGpsNoise {
public:
    explicit AdaptiveGpsNoise(int window_size, double min_std, double max_std,
                               double fallback_std)
        : rms_(window_size, min_std, max_std, fallback_std) {}

    void setSpeed(double vx) { vx_ = vx; has_speed_ = true; }

    // 새 GPS 위경도 도착시 호출. dt<=0이거나 첫 샘플이면 추정 스킵.
    void update(double lat, double lon, const ros::Time& stamp) {
        if (!has_prev_ || !has_speed_) {
            prev_lat_ = lat; prev_lon_ = lon; prev_time_ = stamp;
            has_prev_ = true;
            return;
        }
        double dt = (stamp - prev_time_).toSec();
        if (dt <= 1e-3 || dt > 1.0) {  // 너무 짧거나(중복) 너무 김(끊김 후 재시작)
            prev_lat_ = lat; prev_lon_ = lon; prev_time_ = stamp;
            return;
        }

        // 짧은 구간(수 미터)에 한한 평면근사 - 정밀한 UTM은 navsat_transform_node가
        // 따로 함. 여기선 "연속 두 GPS점 사이 거리"만 필요하므로 이 정도로 충분함.
        constexpr double R = 6378137.0;  // 지구 반경 [m] (WGS84 장반경)
        double lat_avg_rad = (lat + prev_lat_) * 0.5 * M_PI / 180.0;
        double dlat = (lat - prev_lat_) * M_PI / 180.0;
        double dlon = (lon - prev_lon_) * M_PI / 180.0;
        double dy = dlat * R;
        double dx = dlon * R * std::cos(lat_avg_rad);
        double gps_dist = std::hypot(dx, dy);

        double expected_dist = std::abs(vx_) * dt;
        double residual = std::abs(gps_dist - expected_dist);

        constexpr double SQRT2 = 1.4142135623730951;
        rms_.push(residual / SQRT2);

        prev_lat_ = lat; prev_lon_ = lon; prev_time_ = stamp;
    }

    double stdDev() const { return rms_.stdDev(); }

private:
    RollingRmsEstimator rms_;
    bool has_prev_ = false, has_speed_ = false;
    double prev_lat_ = 0.0, prev_lon_ = 0.0;
    ros::Time prev_time_;
    double vx_ = 0.0;
};

class GpsPreprocessor {
public:
    explicit GpsPreprocessor(ros::NodeHandle& nh, ros::NodeHandle& pnh) {
        // !!! 2026-09-09 갱신 !!! 0.62 -> 0.08 - launch 파라미터와 동일 근거(실측:
        // /odometry/gps 원본 76초 조용한 구간 평균 0.109m/중앙값 0.086m -> 레일리분포
        // σ 환산 0.073~0.087m). 0.62는 낡은 값(대회 노이즈 발표 이전 다른 조건 실측).
        double horiz_std = 0.08;  // 실측 기반(수평 노이즈 표준편차 [m]) - adaptive_noise=false일
                                  // 때 고정값, 또는 adaptive_noise=true일 때 추정 시작 전 fallback
        double vert_std = 1.0;
        pnh.param("horizontal_std", horiz_std, horiz_std);
        pnh.param("vertical_std", vert_std, vert_std);
        vert_var_ = vert_std * vert_std;

        pnh.param("adaptive_noise", adaptive_noise_, adaptive_noise_);
        int window_size = 15;
        double min_std = 0.02, max_std = 5.0;
        pnh.param("window_size", window_size, window_size);
        pnh.param("min_std", min_std, min_std);
        pnh.param("max_reasonable_std", max_std, max_std);
        noise_est_ = std::make_unique<AdaptiveGpsNoise>(window_size, min_std, max_std, horiz_std);
        fixed_horiz_var_ = horiz_std * horiz_std;

        // !!! CONFIRM 2026-08-08 추가 !!! 노이즈 설정을 낮추는 대신, 지금 이 노이즈
        // 수준 그대로 알고리즘적으로 더 잡아달라는 요청. 화이트노이즈는 N개를
        // 평균내면 표준편차가 √N배 줄어든다는 통계적 사실을 이용 - GPS를 EKF에
        // 넣기 전에 최근 N개를 미리 평균내서 스무딩함. 대가는 (N-1)/2 샘플분의
        // 아주 약간의 지연뿐, IMU/속도계가 그 사이를 이미 잘 메꿔주고 있어서
        // 실질적 영향은 적을 것으로 예상. smoothing_window=1이면 예전과 동일(끔).
        int smoothing_window = 5;
        pnh.param("smoothing_window", smoothing_window, smoothing_window);
        smoothing_window_ = std::max(1, smoothing_window);

        pub_ = nh.advertise<sensor_msgs::NavSatFix>("/gps/fix", 1);
        // !!! 2026-09-09 추가 !!! GPS 음영구역(터널 등) 대응. MORAI는 음영구간에서
        // GPS를 끊는 게 아니라 "위경도를 (0,0)으로 찍으면서 status는 계속 FIX(정상)라고
        // 우기는" 방식으로 동작함(bag 실측으로 확인, 10초 가까이 지속됨). 이걸 그냥
        // 통과시키면 EKF/후단이 (0,0)을 진짜 위치로 믿어버려 순간이동/속도폭주가 남.
        // 그래서 위경도가 정확히 (0,0)이면 msg->status와 무관하게 NO_FIX로 강제하고,
        // 별도 신호(/localization/gps_shadow)로 음영 여부를 후단(OdomBlender)에 알림 -
        // 후단은 이 신호를 보고 GPS 직접반영 대신 추측항법으로 전환한다.
        shadow_pub_ = nh.advertise<std_msgs::Bool>("/localization/gps_shadow", 1, true);
        sub_ = nh.subscribe("/gps", 1, &GpsPreprocessor::callback, this);
        speed_sub_ = nh.subscribe("/ego_status", 1, &GpsPreprocessor::speedCallback, this);
        ROS_INFO("[localization/gps] 시작 - adaptive_noise=%s(window=%d), 초기/고정값=%.2fm, "
                 "smoothing_window=%d(√%d≈%.2f배 노이즈감소 기대), 음영구역((0,0)) 감지 켬",
                 adaptive_noise_ ? "true" : "false", window_size, horiz_std,
                 smoothing_window_, smoothing_window_, std::sqrt(double(smoothing_window_)));
    }

private:
    void speedCallback(const morai_msgs::EgoVehicleStatus::ConstPtr& msg) {
        noise_est_->setSpeed(msg->velocity.x / 3.6);  // km/h -> m/s
    }

    void callback(const morai_msgs::GPSMessage::ConstPtr& msg) {
        sensor_msgs::NavSatFix out;
        out.header = msg->header;
        if (out.header.stamp.isZero()) out.header.stamp = ros::Time::now();
        // frame_id가 비어 있으면 tf lookup이 빈 프레임을 찾다가 실패해 경고가 쏟아짐
        if (out.header.frame_id.empty()) out.header.frame_id = "gps";

        // 음영구역 감지 - 위 생성자 주석 참고. status 필드를 못 믿으므로 위경도
        // 자체로 판정한다(정상 GPS라면 위경도가 정확히 0.0이 될 일이 없음).
        const bool is_shadow = (msg->latitude == 0.0 && msg->longitude == 0.0);
        std_msgs::Bool shadow_msg;
        shadow_msg.data = is_shadow;
        shadow_pub_.publish(shadow_msg);

        out.status.status = (!is_shadow && msg->status >= 1)
                                 ? sensor_msgs::NavSatStatus::STATUS_FIX
                                 : sensor_msgs::NavSatStatus::STATUS_NO_FIX;
        out.status.service = sensor_msgs::NavSatStatus::SERVICE_GPS;

        if (is_shadow) {
            // (0,0)을 그대로 내보내면 navsat_transform_node가 이걸로 UTM 변환을 시도해서
            // 말도 안 되는 좌표를 만들어낼 수 있음 - 후단(OdomBlender)이 gps_shadow 신호를
            // 보고 이 /gps/fix 값 자체를 아예 안 쓰게 설계했지만, 방어적으로 여기서도
            // 최소한 NO_FIX로 표시해 다른 잠재적 구독자가 있어도 안전하게 함.
            pub_.publish(out);
            return;
        }

        // 이동평균 스무딩 - 원본 노이즈 추정(residual 계산)은 스무딩 전 원본으로 하고,
        // 실제 EKF에 나가는 위경도만 스무딩된 값을 씀. (원본으로 추정해야 "진짜
        // 센서 노이즈"를 재는 거고, 스무딩된 값으로 추정하면 자기 자신의 필터링
        // 효과까지 노이즈 추정에 섞여 들어가 혼란스러워짐)
        lat_window_.push_back(msg->latitude);
        lon_window_.push_back(msg->longitude);
        if (static_cast<int>(lat_window_.size()) > smoothing_window_) lat_window_.pop_front();
        if (static_cast<int>(lon_window_.size()) > smoothing_window_) lon_window_.pop_front();
        double lat_smooth = 0.0, lon_smooth = 0.0;
        for (double v : lat_window_) lat_smooth += v;
        for (double v : lon_window_) lon_smooth += v;
        lat_smooth /= lat_window_.size();
        lon_smooth /= lon_window_.size();

        out.latitude  = lat_smooth;
        out.longitude = lon_smooth;
        out.altitude  = msg->altitude;

        double horiz_var = fixed_horiz_var_;
        if (adaptive_noise_) {
            // 원본(스무딩 전) 값으로 노이즈 추정 - 위 주석 참고
            noise_est_->update(msg->latitude, msg->longitude, out.header.stamp);
            double std_now = noise_est_->stdDev();
            // 실제로 EKF에 나가는 건 스무딩된 값이라, covariance도 그만큼(√N배)
            // 줄어든 걸로 정직하게 반영함 - 안 그러면 스무딩으로 실제 좋아진
            // 정확도를 EKF가 covariance만 보고 여전히 "못 믿겠다"고 오판함.
            double std_smoothed = std_now / std::sqrt(double(smoothing_window_));
            horiz_var = std_smoothed * std_smoothed;
        }

        std::fill(std::begin(out.position_covariance), std::end(out.position_covariance), 0.0);
        out.position_covariance[0] = horiz_var;   // x(동)
        out.position_covariance[4] = horiz_var;   // y(북)
        out.position_covariance[8] = vert_var_;    // z(고도)
        out.position_covariance_type = sensor_msgs::NavSatFix::COVARIANCE_TYPE_DIAGONAL_KNOWN;

        pub_.publish(out);
    }

    bool adaptive_noise_ = true;
    std::unique_ptr<AdaptiveGpsNoise> noise_est_;
    double fixed_horiz_var_ = 0.0, vert_var_ = 0.0;
    int smoothing_window_ = 5;
    std::deque<double> lat_window_, lon_window_;
    ros::Publisher pub_;
    ros::Publisher shadow_pub_;
    ros::Subscriber sub_;
    ros::Subscriber speed_sub_;
};

// ============================================================================
// 2) IMU 전처리
//    MORAI가 보내는 원본 /imu는 covariance가 전부 0으로 옴. 그대로 두면 EKF가
//    "이 센서는 오차가 전혀 없다"고 착각해서 IMU를 과신하게 되므로 반드시 채워야 함.
//
//    원본 /imu는 건드리지 않고 별도 토픽 /imu/ekf로 내보낸다
//    (다른 노드가 원본을 그대로 구독하고 있을 수 있으므로).
// ============================================================================
class ImuPreprocessor {
public:
    explicit ImuPreprocessor(ros::NodeHandle& nh, ros::NodeHandle& pnh) {
        double ori_std = 0.017;    // rad (약 1도) - 독립적인 자세 기준이 없어 고정값 유지
        double gyro_std = 0.02;    // rad/s - adaptive_noise=false일 때 고정값 or 추정 시작 전 fallback
        double accel_std = 0.1;    // m/s^2 - 위와 동일
        pnh.param("orientation_std_rad", ori_std, ori_std);
        pnh.param("angular_velocity_std", gyro_std, gyro_std);
        pnh.param("linear_accel_std", accel_std, accel_std);
        ori_var_ = ori_std * ori_std;

        pnh.param("adaptive_noise", adaptive_noise_, adaptive_noise_);
        int window_size = 15;
        double min_gyro_std = 0.0001, max_gyro_std = 0.5;
        double min_accel_std = 0.001, max_accel_std = 2.0;
        pnh.param("window_size", window_size, window_size);
        pnh.param("min_gyro_std", min_gyro_std, min_gyro_std);
        pnh.param("max_gyro_std", max_gyro_std, max_gyro_std);
        pnh.param("min_accel_std", min_accel_std, min_accel_std);
        pnh.param("max_accel_std", max_accel_std, max_accel_std);
        gyro_est_ = std::make_unique<RollingRmsEstimator>(window_size, min_gyro_std,
                                                            max_gyro_std, gyro_std);
        accel_est_ = std::make_unique<RollingRmsEstimator>(window_size, min_accel_std,
                                                             max_accel_std, accel_std);
        fixed_gyro_var_ = gyro_std * gyro_std;
        fixed_accel_var_ = accel_std * accel_std;

        pub_ = nh.advertise<sensor_msgs::Imu>("/imu/ekf", 1);
        sub_ = nh.subscribe("/imu", 1, &ImuPreprocessor::callback, this);
        speed_sub_ = nh.subscribe("/ego_status", 1, &ImuPreprocessor::speedCallback, this);
        ROS_INFO("[localization/imu] 시작 - adaptive_noise=%s(window=%d), ori=%.3frad(고정) "
                 "gyro/accel 초기값=%.3f/%.2f, 종가속도(x) EKF 반영",
                 adaptive_noise_ ? "true" : "false", window_size, ori_std, gyro_std, accel_std);
    }

private:
    void speedCallback(const morai_msgs::EgoVehicleStatus::ConstPtr& msg) {
        vx_ = msg->velocity.x / 3.6;  // km/h -> m/s
        has_vx_ = true;
    }

    static double yawFromQuat(double x, double y, double z, double w) {
        return std::atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
    }

    void callback(const sensor_msgs::Imu::ConstPtr& msg) {
        sensor_msgs::Imu out = *msg;

        // 원본 /imu의 frame_id가 비어 있어서 navsat_transform_node가
        // "base_link -> (빈 프레임)" tf를 찾으려다 실패해 경고가 쏟아졌음.
        // IMU도 차량 원점에 있다고 확인됐으므로 base_link로 채움.
        if (out.header.frame_id.empty()) out.header.frame_id = "base_link";
        if (out.header.stamp.isZero()) out.header.stamp = ros::Time::now();

        // !!! CONFIRM 2026-08-08 추가 !!! GPS와 같은 패턴으로 gyro/accel도 적응형
        // 추정. 독립적인 두 번째 소스와 비교하는 방식(GPS 때의 "속도계로 계산한
        // 예상거리"와 동일한 원리) -
        //   gyro: IMU 자체가 같이 주는 orientation(쿼터니언)에서 역산한 요레이트
        //         vs 원본 gyro(angular_velocity.z) - 서로 다른 두 신호(적분된 자세
        //         vs 순간 각속도)를 비교하는 거라 GPS 때와 달리 "같은 신호를 두 번
        //         비교"하는 게 아니므로 √2 보정은 적용 안 함.
        //   accel: 속도계(vx) 미분으로 계산한 예상 가속도 vs 원본 linear_acceleration.x
        // orientation(자세) 자체는 비교할 독립적인 두 번째 소스가 없어서(쿼터니언이
        // 이미 그 자체임) 고정값 유지.
        if (adaptive_noise_ && dt_ok(out.header.stamp)) {
            double dt = (out.header.stamp - prev_time_).toSec();

            double yaw_now = yawFromQuat(out.orientation.x, out.orientation.y,
                                          out.orientation.z, out.orientation.w);
            double dyaw = yaw_now - prev_yaw_;
            while (dyaw > M_PI) dyaw -= 2.0 * M_PI;
            while (dyaw < -M_PI) dyaw += 2.0 * M_PI;
            double yaw_rate_from_quat = dyaw / dt;
            double gyro_residual = std::abs(yaw_rate_from_quat - out.angular_velocity.z);
            gyro_est_->push(gyro_residual);

            if (has_vx_) {
                double expected_accel = (vx_ - prev_vx_) / dt;
                double accel_residual = std::abs(expected_accel - out.linear_acceleration.x);
                accel_est_->push(accel_residual);
            }
        }
        prev_time_ = out.header.stamp;
        prev_yaw_ = yawFromQuat(out.orientation.x, out.orientation.y,
                                 out.orientation.z, out.orientation.w);
        prev_vx_ = vx_;
        has_prev_ = true;

        double gyro_var = adaptive_noise_ ? std::pow(gyro_est_->stdDev(), 2) : fixed_gyro_var_;
        double accel_var = adaptive_noise_ ? std::pow(accel_est_->stdDev(), 2) : fixed_accel_var_;

        // 종가속도(x)는 EKF 예측 단계에 그대로 넘긴다(급가속/제동시 "다음 측정치가 올 때까지 등속"이라 예측하던
        // 문제를 줄이려는 것 - 배경은 ekf.yaml imu0_config 주석). 시뮬 배속(r) 보정은 2026-10-03 에 팀 방침
        // (승연 브랜치 2026-09-22)대로 완전히 뺐다.
        const double accel_var_x = accel_var;

        std::fill(out.orientation_covariance.begin(), out.orientation_covariance.end(), 0.0);
        out.orientation_covariance[0] = ori_var_;
        out.orientation_covariance[4] = ori_var_;
        out.orientation_covariance[8] = ori_var_;

        std::fill(out.angular_velocity_covariance.begin(),
                  out.angular_velocity_covariance.end(), 0.0);
        out.angular_velocity_covariance[0] = gyro_var;
        out.angular_velocity_covariance[4] = gyro_var;
        out.angular_velocity_covariance[8] = gyro_var;

        std::fill(out.linear_acceleration_covariance.begin(),
                  out.linear_acceleration_covariance.end(), 0.0);
        out.linear_acceleration_covariance[0] = accel_var_x;  // x만 fusion에 씀(ekf.yaml imu0_config)
        out.linear_acceleration_covariance[4] = accel_var;    // y/z는 config에서 안 씀 - 참고용
        out.linear_acceleration_covariance[8] = accel_var;

        pub_.publish(out);
    }

    bool dt_ok(const ros::Time& stamp) {
        if (!has_prev_) return false;
        double dt = (stamp - prev_time_).toSec();
        return dt > 1e-3 && dt < 0.5;
    }

    bool adaptive_noise_ = true;
    std::unique_ptr<RollingRmsEstimator> gyro_est_, accel_est_;
    double fixed_gyro_var_ = 0.0, fixed_accel_var_ = 0.0;
    double ori_var_ = 0.0;

    bool has_prev_ = false, has_vx_ = false;
    ros::Time prev_time_;
    double prev_yaw_ = 0.0, prev_vx_ = 0.0, vx_ = 0.0;

    ros::Publisher pub_;
    ros::Subscriber sub_, speed_sub_;
};

// ============================================================================
// 3) 차량 속도계 전처리 - GPS 음영구역 대응
//    음영구역에서 IMU 가속도만 두 번 적분하면, 아주 작은 편향도 시간의 제곱으로
//    누적돼 위치 오차가 급격히 커진다. /ego_status.velocity(차체좌표 종방향
//    실측 속도)를 EKF의 추가 입력으로 주면 적분이 아닌 매 순간의 실측값이라
//    오차가 쌓이지 않는다 (실차의 휠 오도메트리 융합과 같은 원리).
//
//    pose는 쓰지 않고 twist.linear.x(종방향 속도)만 융합한다.
// ============================================================================
// !!! CONFIRM 2026-08-08 실측으로 확인 !!! /ego_status.velocity.y(차체 횡속도)가
// 대회 제한 채널(9109)에서는 막혀있는 걸 확인함(9111 개발채널에서만 값이 나옴).
// 그래서 velocity.y를 그대로 쓰는 대신, IMU(횡가속도+요레이트)로 직접 추정함.
// 차량 운동학의 기본 관계식: ay = vy_dot + vx*r (ay=횡가속도, r=요레이트)
// 이걸 뒤집으면: vy_dot = ay - vx*r  ->  이 값을 적분해서 vy를 구함.
// 타이어 강성 같은 모델 파라미터가 필요 없는 순수 운동학적 관계라 더 안정적임.
// 다만 적분이라 시간이 지나면 드리프트가 쌓이므로, 아주 약한 "0으로 서서히
// 당기는" 누설(leak) 항을 같이 둬서 장기 드리프트를 억제함(순간적인 슬립은
// 그대로 반영하면서, 오래 쌓이는 편향만 서서히 지워짐).
class EgoSpeedPreprocessor {
public:
    explicit EgoSpeedPreprocessor(ros::NodeHandle& nh, ros::NodeHandle& pnh) {
        double speed_std = 0.2;  // m/s - 속도계는 IMU 적분보다 훨씬 신뢰도 높음
        double vy_std = 0.5;     // m/s - 추정치라 vx보다 신뢰도 낮게
        pnh.param("speed_std", speed_std, speed_std);
        pnh.param("vy_std", vy_std, vy_std);
        // !!! CONFIRM 2026-08-08 실측으로 확인 !!! 고정 누설(0.05/s, 완전 회복까지
        // 20초)이 너무 느려서, 회전이 끝난 뒤에도 vy 잔상이 약 1초간 남아 오차가
        // 계속 높게 유지되는 문제가 확인됨(0.8m 넘는 샘플들의 요레이트가 전체
        // 평균이랑 비슷 - "회전 중"이 아니라 "회전 직후" 문제였음). 회전 중(요레이트/
        // 횡가속도 큼)엔 지금처럼 느긋하게 두고 실제 슬립을 그대로 반영하되,
        // 직진에 가까운 상태(요레이트/횡가속도 둘 다 작음)일 땐 "지금은 슬립이
        // 거의 0이어야 정상"이라고 확신할 수 있으니 훨씬 강하게 0으로 당김.
        pnh.param("vy_leak_active", vy_leak_active_, vy_leak_active_);  // 회전 중 - 느긋하게
        pnh.param("vy_leak_idle", vy_leak_idle_, vy_leak_idle_);        // 직진 중 - 빠르게
        pnh.param("idle_ay_thresh", idle_ay_thresh_, idle_ay_thresh_);  // m/s^2
        pnh.param("idle_r_thresh", idle_r_thresh_, idle_r_thresh_);     // rad/s
        speed_var_ = speed_std * speed_std;
        vy_var_ = vy_std * vy_std;

        pub_ = nh.advertise<nav_msgs::Odometry>("/odom/wheel_speed", 1);
        speed_sub_ = nh.subscribe("/ego_status", 1, &EgoSpeedPreprocessor::speedCallback, this);
        imu_sub_ = nh.subscribe("/imu", 1, &EgoSpeedPreprocessor::imuCallback, this);
        ROS_INFO("[localization/speed] 시작 - vx 실측(%.2fm/s 노이즈) + "
                 "vy는 IMU로 추정(%.2fm/s 노이즈, leak: 회전중=%.3f/s 직진중=%.3f/s)",
                 speed_std, vy_std, vy_leak_active_, vy_leak_idle_);
    }

private:
    void speedCallback(const morai_msgs::EgoVehicleStatus::ConstPtr& msg) {
        vx_ = msg->velocity.x / 3.6;  // km/h -> m/s (차체 종방향, 대회채널에서도 안 막힘)
        has_vx_ = true;
    }

    void imuCallback(const sensor_msgs::Imu::ConstPtr& msg) {
        ros::Time now = ros::Time::now();
        double dt = last_imu_time_.isZero() ? 0.0 : (now - last_imu_time_).toSec();
        last_imu_time_ = now;

        if (has_vx_ && dt > 0.0 && dt < 0.5) {  // 너무 큰 dt(첫 콜백 등)는 적분 스킵
            double ay = msg->linear_acceleration.y;   // 차체좌표 횡가속도(중력 안 섞임, 실측확인됨)
            double r = msg->angular_velocity.z;        // 요레이트
            double vy_dot = ay - vx_ * r;
            vy_ += vy_dot * dt;

            // !!! CONFIRM 2026-08-08 실측으로 확인 !!! 노이즈를 아예 꺼둔 상태에서도
            // 요레이트 0인 구간에서 오차가 0.5~1.7m로 빠르게 왔다갔다 하는 게 확인됨
            // (회전 잔상 패턴이랑 다름 - 매우 짧은 주기로 계속 진동). 원인으로
            // is_idle 이진 판정을 의심함 - ay/r이 문턱값(0.5, 0.05) 바로 근처에서
            // 미세하게 넘나들면(서스펜션/미세 조향 보정 등 아주 작은 실제 물리량만
            // 으로도 가능, 노이즈 없어도 발생 가능), 매 프레임 "직진"<->"회전"
            // 판정이 바뀌면서 누설속도(0.05<->1.0)가 같이 딱딱 튐 -> vy가 흔들리고
            // 그게 위치에 그대로 반영됨. 이진 스위치 대신 연속적으로 블렌딩해서
            // 문턱값 근처에서의 채터링을 없앰.
            double dyn_ratio = std::max(std::abs(ay) / idle_ay_thresh_,
                                         std::abs(r) / idle_r_thresh_);
            double active_blend = std::clamp(dyn_ratio, 0.0, 1.0);  // 0=완전 직진, 1=완전 회전
            double leak = vy_leak_idle_ * (1.0 - active_blend) + vy_leak_active_ * active_blend;
            vy_ *= std::max(0.0, 1.0 - leak * dt);
        }

        if (!has_vx_) return;  // vx 한 번도 못 받았으면 아직 발행 안 함

        const double vx_pub = vx_;
        const double vy_pub = vy_;
        const double var_vx = speed_var_;
        const double var_vy = vy_var_;

        nav_msgs::Odometry out;
        out.header.stamp = now;
        out.header.frame_id = "odom";
        out.child_frame_id = "base_link";

        // pose 전체를 미사용 처리 (covariance를 크게 줘서 EKF가 무시하게 함)
        std::fill(out.pose.covariance.begin(), out.pose.covariance.end(), 0.0);
        for (int i = 0; i < 6; ++i) out.pose.covariance[i * 6 + i] = 1e6;

        out.twist.twist.linear.x = vx_pub;
        out.twist.twist.linear.y = vy_pub;  // IMU 기반 추정치(슬립각 반영)
        out.twist.twist.linear.z = 0.0;

        std::fill(out.twist.covariance.begin(), out.twist.covariance.end(), 0.0);
        out.twist.covariance[0] = var_vx;  // vx 신뢰(실측값)
        out.twist.covariance[7] = var_vy;  // vy(추정치라 vx보다 신뢰도 낮게)
        for (int i : {2, 3, 4, 5}) out.twist.covariance[i * 6 + i] = 1e6;  // z,roll,pitch,yaw 미사용

        pub_.publish(out);
    }

    double speed_var_ = 0.0, vy_var_ = 0.0;
    double vy_leak_active_ = 0.05;  // 1/s - 회전 중(동역학 큼) 느긋하게, 실제 슬립 보존
    double vy_leak_idle_ = 1.0;     // 1/s - 직진 중(동역학 작음) 빠르게 0으로 - 1초면 대부분 회복
    double idle_ay_thresh_ = 0.5;   // m/s^2 - 이 이하면 "직진 중"으로 판단
    double idle_r_thresh_ = 0.05;   // rad/s - 이 이하면 "직진 중"으로 판단
    double vx_ = 0.0, vy_ = 0.0;
    bool has_vx_ = false;
    ros::Time last_imu_time_;

    ros::Publisher pub_;
    ros::Subscriber speed_sub_, imu_sub_;
};

// ============================================================================
// 4) 최종 /odom 발행 - GPS 직접반영 + 음영구간 추측항법 폴백
//    [2026-09-09 재설계] 기존엔 ekf_localization_node가 GPS/IMU/속도계를 전부
//    하나의 상태공간(위치+자세+속도+가속도)으로 융합해서 /odom을 직접 냈음.
//    근데 이 방식은 "위치를 속도상태의 적분으로 만드는" 구조라, 급가감속처럼
//    속도가 빠르게 변하는 순간 속도추정이 살짝만 늦어도 그게 그대로 위치오차로
//    적분돼 쌓이는 문제가 실측으로 확인됨(2026-09-08, 60~100km/h 급제동에서
//    1~2.5m 스파이크, Q 튜닝/IMU가속도 fusion으로도 근본 해결 안 됨).
//
//    새 구조: "위치"와 "자세+속도"를 분리한다.
//      - 자세(yaw)+속도(twist)는 그대로 ekf_localization_node에 맡김 - 이건
//        원래 잘 맞았고 오늘 문제의 원인도 아니었음. 단, 그 노드의 위치
//        출력은 이제 안 씀(내부용으로만, /odom/ekf_internal로 remap).
//      - 위치는 GPS가 정상일 땐 navsat_transform_node가 낸 /odometry/gps를
//        그대로 씀(속도적분을 안 거치니 급가감속 스파이크 자체가 생길 수가
//        없음). GPS 스무딩(이동평균)은 일부러 안 함 - GpsPreprocessor에서
//        이미 시도했다가 이동중 motion blur 편향으로 악화 확인됨(2026-08-09).
//      - GPS 음영구간(/localization/gps_shadow)일 땐 마지막으로 믿을 만했던
//        GPS 위치에서 시작해서 twist+yaw로 추측항법(dead reckoning)함.
//      - 음영구간이 끝나 GPS가 돌아오면, 그 사이 쌓인 추측항법 오차 때문에
//        새 GPS 위치와 어긋나 있을 수 있음 - 순간이동(discontinuity)으로
//        보이지 않게 blend_duration 동안 부드럽게 섞어서 새 위치로 수렴시킴.
//
//    Planning 인터페이스 명세 준수: frame_id="map", child_frame_id="base_link",
//    pose.position(전역 ENU)/pose.orientation(yaw)/twist.linear(속도) 채움,
//    covariance는 평상시엔 GPS 분산, 음영구간엔 경과시간에 비례해 키움(참고용).
// ============================================================================
class OdomBlender {
public:
    explicit OdomBlender(ros::NodeHandle& nh, ros::NodeHandle& pnh) {
        pnh.param("blend_duration", blend_duration_, 1.5);
        // 음영구간 경과시간의 제곱에 비례해 분산을 키움(추측항법 드리프트가
        // 시간이 갈수록 가속도로 누적되는 걸 대략적으로 반영 - 엄밀한 모델은
        // 아니고 "보수 주행 판단의 참고값" 정도로 충분하다는 인터페이스 명세에 맞춤).
        pnh.param("shadow_growth_var_per_s2", shadow_growth_var_per_s2_, 0.09);
        // !!! 2026-09-09 추가 !!! 음영구간 진입시 헤딩을 고정하고 진행/횡방향을
        // 나눠 적분함(직선구간 특화, ekfCallback의 in_shadow_ 블록 주석 참고).
        // !!! 2026-10-03 !!! 횡방향 ±2.5m 클램프(cross_track_clamp)는 없앴다. 횡방향/방향은 이제 라이다
        // 벽 관측(/tunnel/wall_obs, perception/tunnel_wall_node.py)으로 잡는다. 벽 관측이 없으면(터널이
        // 아니거나 벽을 못 보면) 횡방향은 속도 적분을 그대로 따른다.
        pnh.param("shadow_vy_scale", shadow_vy_scale_, 0.0);
        // 음영구간 속도 적분 배율. 시뮬이 느려지면(터널에서 r~0.7, GT 확인) 시뮬 속도를 벽시계 dt 로 적분해 거리가
        // 1/r 배 과전진한다. 지금은 1.0(무보정) - 시뮬 시간 기준 교정이 정해지면 이 자리에 들어간다.
        pnh.param("shadow_speed_scale", shadow_speed_scale_, 1.0);
        // 터널 출구 앵커 (2026-10-03). 속도 적분은 시뮬이 느려지면(터널에서 r~0.7) 진행 거리가 앞서간다. 라이다로 벽이
        // 앞쪽 몇 m 까지 이어지는지(wall_far)를 알 수 있으므로: 아직 far_open 이상 보이면 출구는 그보다 멀다 ->
        // 진행 거리에 상한. far_open 보다 짧아지면 출구 위치(직선 끝 + portal_after_straight)에서 far 를 뺀 곳으로 맞춘다.
        pnh.param("portal_after_straight", portal_after_straight_, 20.0);   // m, 경로 직선 끝 -> 터널 출구 (실측 19~22)
        pnh.param("far_open", far_open_, 27.0);        // m, 라이다 시야(30m) 근처 - 이만큼 보이면 "벽이 계속된다"
        pnh.param("anchor_tau", anchor_tau_, 0.3);     // s
        pnh.param("use_anchor", use_anchor_, true);
        pnh.param("anchor_max_correction_rate", anchor_max_correction_rate_, 2.0);
        pnh.param("far_jump_tolerance", far_jump_tolerance_, 6.0);
        pnh.param("far_confirm_samples", far_confirm_samples_, 3);
        anchor_max_correction_rate_ = std::max(0.0, anchor_max_correction_rate_);
        far_jump_tolerance_ = std::max(0.0, far_jump_tolerance_);
        far_confirm_samples_ = std::max(1, far_confirm_samples_);
        pnh.param("anchor_r_lo", anchor_r_lo_, 0.6);       // 진짜 진행 / 추측항법 진행 의 하한(시뮬 배속 r 의 하한)
        pnh.param("anchor_r_hi", anchor_r_hi_, 1.1);       // 상한
        pnh.param("anchor_slack", anchor_slack_, 5.0);     // m
        // 시뮬 속도 r 모델 (2026-10-04): 속도는 시뮬 시간, dt 는 벽시계라 시뮬이 느려지면 음영 거리 적분이 1/r 배 앞서간다.
        // 별도 추정 노드/토픽 없이, /ego_status 수신율(Hz)에서 r 을 구한다. 한 PC 의 GT 녹화 4개(123개 창) 실측:
        // 40Hz 이상 r=1.00, 25Hz r~0.83, 20Hz r~0.71, 17Hz r~0.67, 잔차 표준편차 0.04 -> r = a + b*Hz (1 상한).
        // 음영 구간 거리 적분에만 곱한다(/odom 속도, 제어, planning 시간 기준은 그대로).
        pnh.param("use_rate_model", use_rate_model_, true);
        pnh.param("rate_a", rate_a_, 0.401);
        pnh.param("rate_b", rate_b_, 0.01605);
        pnh.param("rate_min", rate_min_, 0.45);
        pnh.param("wall_timeout", wall_timeout_, 0.3);   // s - 이보다 오래된 벽 관측은 안 쓴다
        pnh.param("wall_tau", wall_tau_, 0.3);           // s - 벽 관측으로 끌어당기는 시정수
        pnh.param("wall_init_samples", wall_init_samples_, 5);
        double wall_max_yaw_off_deg = 6.0;   // deg - 벽이 요구하는 yaw 보정이 이보다 크면 벽 관측을 버린다(EKF yaw 편향은 ~1~3도)
        pnh.param("wall_max_yaw_off_deg", wall_max_yaw_off_deg, wall_max_yaw_off_deg);
        wall_max_yaw_off_ = wall_max_yaw_off_deg * M_PI / 180.0;
        pnh.param("gps_outlier_speed_thresh", gps_outlier_speed_thresh_, 55.0);

        pub_ = nh.advertise<nav_msgs::Odometry>("/odom", 1);
        gps_sub_ = nh.subscribe("/odometry/gps", 5, &OdomBlender::gpsCallback, this);
        shadow_sub_ = nh.subscribe("/localization/gps_shadow", 1,
                                    &OdomBlender::shadowCallback, this);
        ekf_sub_ = nh.subscribe("/odom/ekf_internal", 1, &OdomBlender::ekfCallback, this);
        wall_sub_ = nh.subscribe("/tunnel/wall_obs", 1, &OdomBlender::wallCallback, this);
        ego_rate_sub_ = nh.subscribe("/ego_status", 1, &OdomBlender::egoRateCallback, this);

        ROS_INFO("[localization/odom_blender] 시작 - GPS 정상시 위치 직접반영, "
                 "음영구간엔 추측항법(복귀시 %.1fs에 걸쳐 부드럽게 수렴)",
                 blend_duration_);
    }

private:
    static double yawFromQuat(const geometry_msgs::Quaternion& q) {
        return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
    }

    void shadowCallback(const std_msgs::Bool::ConstPtr& msg) {
        if (msg->data && !in_shadow_) resetFarGate();
        in_shadow_ = msg->data;
    }

    // /ego_status 수신율에서 시뮬 속도 r 을 구한다 (use_rate_model). 1초 창의 도착 수 / 창 길이.
    void egoRateCallback(const morai_msgs::EgoVehicleStatus::ConstPtr&) {
        const double t = ros::Time::now().toSec();
        ego_rx_times_.push_back(t);
        while (!ego_rx_times_.empty() && t - ego_rx_times_.front() > 1.0) ego_rx_times_.pop_front();
        if (ego_rx_times_.size() < 8) return;
        const double span = ego_rx_times_.back() - ego_rx_times_.front();
        if (span < 0.5) return;
        const double hz = (ego_rx_times_.size() - 1) / span;
        const double r_raw = std::clamp(rate_a_ + rate_b_ * hz, rate_min_, 1.0);
        r_hat_ += 0.2 * (r_raw - r_hat_);     // 완만하게 따라간다
    }

    // Gate each distinct observation once; rejected range never reaches the anchor.
    // The range prediction is approximate: forward speed * observation-time delta.
    bool acceptWallFar(double far, double stamp) {
        if (!std::isfinite(stamp) || stamp <= far_seen_stamp_) return false;
        far_seen_stamp_ = stamp;
        if (!std::isfinite(far) || far < 0.0) {
            far_pending_n_ = 0;
            far_near_n_ = 0;
            return false;
        }
        // Once the exit is confirmed, a single distant wall must not re-enable the cap.
        if (exit_approach_ && far >= far_open_) {
            far_pending_n_ = 0;
            return false;
        }
        bool plausible = !far_has_reference_;
        if (far_has_reference_) {
            const double dt = stamp - far_reference_stamp_;
            const double expected = std::max(0.0, far_reference_ - anchor_forward_speed_ * dt);
            // Two long ranges are sensor-range-limited, not measurements of the portal.
            plausible = (far_reference_ >= far_open_ && far >= far_open_) ||
                        std::fabs(far - expected) <= far_jump_tolerance_;
        }
        if (!plausible) {
            const double dt = stamp - far_pending_stamp_;
            const double expected = std::max(0.0, far_pending_ - anchor_forward_speed_ * dt);
            const bool coherent = far_pending_n_ > 0 && dt > 0.0 && dt <= 1.0 &&
                                  std::fabs(far - expected) <= far_jump_tolerance_;
            far_pending_n_ = coherent ? far_pending_n_ + 1 : 1;
            far_pending_ = far;
            far_pending_stamp_ = stamp;
            far_near_n_ = 0;
            if (far_pending_n_ < far_confirm_samples_) return false;
        }
        far_pending_n_ = 0;
        far_reference_ = far;
        far_reference_stamp_ = stamp;
        far_has_reference_ = true;
        far_near_n_ = far < far_open_ - 2.0 ? far_near_n_ + 1 : 0;
        if (far_near_n_ >= far_confirm_samples_) exit_approach_ = true;
        return true;
    }

    void resetFarGate() {
        far_has_reference_ = false;
        exit_approach_ = false;
        far_seen_stamp_ = far_reference_stamp_ = far_pending_stamp_ = 0.0;
        far_reference_ = far_pending_ = 0.0;
        far_pending_n_ = far_near_n_ = 0;
        wall_far_ = std::nan("");
    }

    // /tunnel/wall_obs = [stamp, valid, e_c, dpsi, width, sides] (perception/tunnel_wall_node.py)
    void wallCallback(const std_msgs::Float64MultiArray::ConstPtr& msg) {
        if (msg->data.size() < 6) return;
        wall_valid_ = msg->data[1] > 0.5;
        wall_e_c_ = msg->data[2];
        wall_dpsi_ = msg->data[3];
        // data[6], data[7]: 지도 경로에서 얻은 터널 축 방향(map 프레임 rad)과 직선 끝 거리(진입점에서 m). 없으면 NaN.
        wall_axis_ = msg->data.size() >= 8 ? msg->data[6] : std::nan("");
        wall_straight_end_ = msg->data.size() >= 8 ? msg->data[7] : std::nan("");
        const double raw_far = msg->data.size() >= 9 ? msg->data[8] : std::nan("");
        const bool range_ok = wall_valid_ && acceptWallFar(raw_far, msg->data[0]);
        wall_far_ = range_ok ? raw_far : std::nan("");
        if (wall_valid_ && !range_ok && in_shadow_) {
            ROS_WARN_THROTTLE(0.5, "[tunnel_anchor] range rejected: far=%.2f, approach=%d",
                              raw_far, static_cast<int>(exit_approach_));
        }
        wall_stamp_ = msg->data[0];         // 점군 시각(알고리즘 PC 시계) - 그 시각의 yaw 와 짝지으려고 저장
        wall_rx_time_ = ros::Time::now();   // 시계 차이를 피하려고 받은 시각으로 신선도를 본다
    }

    static double wrapPi(double a) {
        while (a > M_PI) a -= 2.0 * M_PI;
        while (a < -M_PI) a += 2.0 * M_PI;
        return a;
    }

    // 벽 관측은 점군을 받은 뒤 처리 지연(~0.2s)이 있어 "지금" yaw 와 짝지으면 회전 중에 최대 수 도 틀어진다
    // (GT 비교로 확인: 진입 커브에서 축이 -1.6도 어긋났다). 관측 시각의 yaw 를 이력에서 보간해 쓴다.
    double yawAt(double t, double fallback) const {
        if (yaw_hist_.size() < 2) return fallback;
        if (t <= yaw_hist_.front().first) return yaw_hist_.front().second;
        if (t >= yaw_hist_.back().first) return yaw_hist_.back().second;
        for (size_t i = 1; i < yaw_hist_.size(); ++i) {
            if (yaw_hist_[i].first >= t) {
                const auto& a = yaw_hist_[i - 1];
                const auto& b = yaw_hist_[i];
                const double f = (t - a.first) / std::max(1e-6, b.first - a.first);
                return a.second + wrapPi(b.second - a.second) * f;
            }
        }
        return fallback;
    }

    // q 에 z축 회전 h 를 곱한다 (yaw 보정을 롤/피치 손실 없이 적용)
    static geometry_msgs::Quaternion rotateYaw(const geometry_msgs::Quaternion& q, double h) {
        const double sz = std::sin(0.5 * h), cz = std::cos(0.5 * h);
        geometry_msgs::Quaternion o;
        o.w = cz * q.w - sz * q.z;
        o.x = cz * q.x - sz * q.y;
        o.y = cz * q.y + sz * q.x;
        o.z = cz * q.z + sz * q.w;
        return o;
    }

    void gpsCallback(const nav_msgs::Odometry::ConstPtr& msg) {
        // 음영구간 중엔 navsat_transform_node가 (0,0) 위경도를 변환해서 만든
        // 값이 들어올 수 있음 - shadowCallback이 in_shadow_를 켜뒀을 것이므로
        // 여기선 그냥 무시(추측항법 쪽에서 처리). in_shadow_가 아직 안 켜진
        // 첫 프레임의 경합은 있을 수 있지만, 다음 GPS 콜백에서 바로 걸러짐.
        if (in_shadow_) return;

        const double new_x = msg->pose.pose.position.x;
        const double new_y = msg->pose.pose.position.y;
        const ros::Time now = ros::Time::now();

        // !!! 2026-09-09 추가 !!! GPS 이상치 방어. 실측 확인: GPS를 EKF 스무딩 없이
        // 그대로 통과시키니, 원본에 딱 한 번 튄 값이 그대로 /odom에 실려서 118m급
        // 스파이크가 났다가 다음 정상 GPS로 한 프레임 만에 원복됨(블렌드가 아니라
        // "원본 자체가 나빴다"는 신호 - 블렌드였으면 1.5초에 걸쳐 서서히 돌아왔어야
        // 함). EKF를 빼면서 그게 암묵적으로 걸러주던 이상치 방어까지 같이 없어진
        // 것 - 직전 위치 대비 "말이 안 되는 속도"(기본 55m/s≈198km/h, 대회 어떤
        // 속도보다도 넉넉히 위)로 튀면 이번 샘플은 버리고 이전 값을 유지한다.
        if (has_fix_ && !last_gps_time_.isZero()) {
            const double dt_gps = (now - last_gps_time_).toSec();
            if (dt_gps > 1e-3) {
                const double implied_speed = std::hypot(new_x - last_gps_x_, new_y - last_gps_y_) / dt_gps;
                if (implied_speed > gps_outlier_speed_thresh_) {
                    if (last_outlier_warn_.isZero() || (now - last_outlier_warn_).toSec() > 1.0) {
                        ROS_WARN("[localization/odom_blender] GPS 이상치 거부: (%.1f,%.1f) -> "
                                 "(%.1f,%.1f)가 %.0fm/s 내포 - 직전값 유지",
                                 last_gps_x_, last_gps_y_, new_x, new_y, implied_speed);
                        last_outlier_warn_ = now;
                    }
                    return;
                }
            }
        }
        last_gps_time_ = now;

        if (was_dead_reckoning_) {
            // 복귀 순간의 위치 차이만 저장한다. GPS의 이후 이동은 그대로 반영하고
            // 이 차이만 서서히 줄여, 고정된 과거 위치와 섞을 때 생기는 이동 지연을 피한다.
            blend_offset_x_ = dr_x_ - new_x;
            blend_offset_y_ = dr_y_ - new_y;
            blend_start_time_ = ros::Time::now();
            in_blend_ = true;
            was_dead_reckoning_ = false;
            ROS_INFO("[localization/odom_blender] GPS 복귀 - 추측항법(%.1f,%.1f) -> "
                     "GPS(%.1f,%.1f), %.1fs에 걸쳐 수렴",
                     dr_x_, dr_y_, new_x, new_y, blend_duration_);
        }

        last_gps_x_ = new_x;
        last_gps_y_ = new_y;
        last_gps_cov_ = msg->pose.covariance;
        has_fix_ = true;
    }

    void ekfCallback(const nav_msgs::Odometry::ConstPtr& msg) {
        ros::Time now = ros::Time::now();
        double dt = last_ekf_time_.isZero() ? 0.0 : (now - last_ekf_time_).toSec();
        last_ekf_time_ = now;

        const double yaw = yawFromQuat(msg->pose.pose.orientation);
        yaw_hist_.emplace_back(now.toSec(), yaw);
        while (!yaw_hist_.empty() && now.toSec() - yaw_hist_.front().first > 2.0) yaw_hist_.pop_front();
        // !!! 2026-09-09 추가 !!! 추측항법 적분에만 쓰는 방어용 클램프 - ekf_internal의
        // twist가 한 프레임 이상치를 내도(예: 위 Q를 키운 뒤로 튀는 값에 더 민감해짐)
        // along_track_이 자기교정 없이 그 값을 영구히 먹어버리는 걸 막음. 출력
        // twist(out.twist, Planning이 받는 속도)는 이 클램프 영향 안 받음 - 위치
        // 적분용 로컬 변수만 방어.
        // 음영 추측항법에서는 시뮬 속도 r 을 곱한다(use_rate_model). 음영이 아닐 땐 vx 를 위치에 쓰지 않으므로 영향 없음.
        const double rate_scale = (use_rate_model_ && (in_shadow_ || was_dead_reckoning_)) ? r_hat_ : 1.0;
        const double vx = shadow_speed_scale_ * rate_scale * std::clamp(msg->twist.twist.linear.x,
                                      -gps_outlier_speed_thresh_, gps_outlier_speed_thresh_);
        const double vy = shadow_vy_scale_ * std::clamp(msg->twist.twist.linear.y, -10.0, 10.0);
        anchor_forward_speed_ = std::max(0.0, vx);

        if (!has_fix_) {
            // 시작하자마자 터널 안이라 GPS를 한 번도 못 믿어본 경우 - 추측항법을
            // 시작할 기준점 자체가 없으므로 발행을 보류한다(엉뚱한 원점에서
            // 추측항법을 시작하는 것보다 안전).
            if (last_warn_time_.isZero() || (now - last_warn_time_).toSec() > 5.0) {
                ROS_WARN("[localization/odom_blender] 유효 GPS 위치를 아직 한 번도 "
                         "못 받음 - /odom 발행 보류");
                last_warn_time_ = now;
            }
            // 첫 GPS 를 받기 전엔 EKF 자세로 tf 를 낸다: navsat_transform 이 odom->base_link tf 가 있어야 /odometry/gps 를
            // 내고, OdomBlender 는 그 /odometry/gps 가 있어야 시작하므로(닭과 달걀) 시작 때만 EKF 값을 빌려 준다.
            publishTf(msg->pose.pose.position.x, msg->pose.pose.position.y, msg->pose.pose.position.z,
                      msg->pose.pose.orientation, now);
            return;
        }

        double out_x, out_y;
        double var_x, var_y;

        // !!! 2026-10-04 경쟁 상태 수정 !!! 음영 플래그(/localization/gps_shadow)가 false 로 바뀐 직후부터 새 GPS 가 도착해
        // gpsCallback 이 블렌드를 시작하기 전까지(수십 ms) 예전엔 else 분기로 가서 "터널 진입 직전의 마지막 GPS 위치"
        // (last_gps_x_)를 그대로 냈다. 실측(tunnel_obj.bag): 터널 출구에서 /odom 이 한 틱 진입 지점으로 110m 뒤로 튀었다
        // 돌아왔고, 신호등 정지 노드가 이를 POSITION_JUMP 오류로 래치해 속도 0 을 계속 내서 차가 급정거했다.
        // 새 GPS 가 올 때까지(was_dead_reckoning_ 가 풀릴 때까지) 추측항법을 계속한다.
        if (in_shadow_ || was_dead_reckoning_) {
            if (!was_dead_reckoning_) {
                // 방금 음영구간에 진입 - 마지막 GPS 위치를 추측항법 시작점으로.
                // !!! 2026-09-09 개선 !!! 진입 순간의 헤딩을 "고정 기준방향"으로
                // 얼려두고, 그 뒤로는 진행방향(along-track)/횡방향(cross-track)을
                // 나눠서 적분함(아래 dt>0 블록 참고) - 실측 확인: 7초짜리 음영구간
                // 에서 기존(매 순간 요를 그대로 써서 회전) 방식이 5.4m 튐. 원인은
                // "진행거리 x 헤딩오차각"으로 오차가 누적되는 구조라 - 직선구간
                // (대회 터널이 완전 직선 100m라고 확인됨) 특성을 살려서, 헤딩을
                // 고정하고 횡방향만 차선폭 정도로 클램프하면 이 누적 자체가
                // 원천 차단됨.
                dr_x_ = last_gps_x_;
                dr_y_ = last_gps_y_;
                shadow_bearing_ = yaw;
                along_track_ = 0.0;
                cross_track_ = 0.0;
                axis_ready_ = false;       // 터널 축/중심선은 벽 관측이 모이면 정한다
                post_straight_ = false;
                wall_init_n_ = 0;
                wall_init_sin_ = wall_init_cos_ = wall_init_ec_ = 0.0;
                yaw_off_ = 0.0;
                shadow_start_time_ = now;
                was_dead_reckoning_ = true;
                in_blend_ = false;  // 음영구간 재진입시 이전 blend는 무효화
                ROS_WARN("[localization/odom_blender] GPS 음영구간 진입(%.1f,%.1f), "
                         "기준헤딩=%.1f도로 고정 - 추측항법으로 전환",
                         dr_x_, dr_y_, shadow_bearing_ * 180.0 / M_PI);
            }
            if (dt > 0.0 && dt < 0.5) {
                const bool wall_fresh = wall_valid_ && !wall_rx_time_.isZero()
                                        && (now - wall_rx_time_).toSec() <= wall_timeout_;
                const double yaw_c = yaw + yaw_off_;   // 벽으로 보정한 yaw (보정 전엔 yaw_off_=0)

                // 터널 축을 아직 못 정했으면 벽 관측을 모은다. 모이면 축 방향(= yaw + dpsi 의 평균)과
                // 중심선 위치를 확정한다. 터널은 직선이라 축 방향은 상수다.
                const double yaw_w = yawAt(wall_stamp_, yaw);   // 벽 관측 시각의 EKF yaw
                if (!axis_ready_ && wall_fresh) {
                    wall_init_sin_ += std::sin(yaw_w + wall_dpsi_);
                    wall_init_cos_ += std::cos(yaw_w + wall_dpsi_);
                    wall_init_ec_ += wall_e_c_;
                    if (++wall_init_n_ >= wall_init_samples_) {
                        // 축 방향은 지도 경로에서 온 값을 우선 쓴다. EKF yaw 로 구하면 yaw 편향(실측 ~0.7도)이
                        // 100m 에서 횡오차 ~1.2m 가 된다. 경로에서 못 구했으면(NaN) 벽 관측 평균을 쓴다.
                        const bool map_axis = std::isfinite(wall_axis_);
                        const double axis = map_axis ? wall_axis_ : std::atan2(wall_init_sin_, wall_init_cos_);
                        // 지금까지의 추측항법 위치를 새 축 기준 along/cross 로 다시 표현한다(위치 불연속 없음)
                        const double dx = dr_x_ - last_gps_x_, dy = dr_y_ - last_gps_y_;
                        shadow_bearing_ = axis;
                        along_track_ = dx * std::cos(axis) + dy * std::sin(axis);
                        cross_track_ = -dx * std::sin(axis) + dy * std::cos(axis);
                        // cross = e_c - ec0 : 지금 cross 와 지금 e_c 가 같은 위치를 가리키도록 ec0 를 잡는다
                        wall_ec0_ = wall_init_ec_ / wall_init_n_ - cross_track_;
                        axis_ready_ = true;
                        if (map_axis) yaw_off_ = wrapPi(axis - wall_dpsi_ - yaw_w);   // 절대 yaw 로 바로 맞춘다
                        ROS_WARN("[localization/odom_blender] 터널 벽 축 확정(%s): 방향 %.1f도, 중심선 대비 횡위치 %.2fm, 직선 끝 %.0fm",
                                 map_axis ? "지도 경로" : "EKF yaw", axis * 180.0 / M_PI,
                                 wall_init_ec_ / wall_init_n_, wall_straight_end_);
                    }
                }

                // 차체좌표 속도(vx,vy) -> 월드(ENU) 순간속도로 회전. 축이 확정되면 벽으로 보정한 yaw 를 쓴다.
                const double world_vx = vx * std::cos(yaw_c) - vy * std::sin(yaw_c);
                const double world_vy = vx * std::sin(yaw_c) + vy * std::cos(yaw_c);

                // 지도 경로의 직선 구간이 끝나면(터널 뒤 커브) "축 따라 직선" 가정이 틀리다. 그 뒤로는 벽 보정을
                // 멈추고, 마지막으로 보정한 yaw 오프셋을 유지한 채 일반 추측항법(보정 yaw 로 회전)으로 이어간다.
                // 추측항법의 종방향이 앞서가므로(실측 ~6%) 끝 지점보다 조금 일찍 넘어간다 - 직선 끝 근처에서
                // 일찍 넘어가는 비용은 작다(yaw 편향 0.7도 x 8m = 0.1m).
                // 출구 앵커가 있으면 진행 거리가 믿을 만하므로, 벽이 사라질 때(출구 통과) 또는 출구 위치에 닿았을 때 전환한다.
                const bool portal_known = std::isfinite(wall_straight_end_);
                const double portal_along = wall_straight_end_ + portal_after_straight_;
                const bool far_valid = wall_fresh && std::isfinite(wall_far_);
                if (axis_ready_ && !post_straight_ && portal_known
                    && (along_track_ >= portal_along - 1.0 || (far_valid && wall_far_ < 3.0))) {
                    post_straight_ = true;
                    ROS_WARN("[localization/odom_blender] 터널 직선 구간 끝(진행 %.0fm) - 벽 보정 중단, 보정 yaw 로 일반 추측항법",
                             along_track_);
                }
                if (post_straight_) {
                    dr_x_ += world_vx * dt;
                    dr_y_ += world_vy * dt;
                } else {

                    // 터널 축(shadow_bearing_) 기준으로 분해 - along 은 속도계가 직접 재는 값이라 그대로 적분.
                    // cross 는 클램프 없이 적분하고, 벽 관측이 있으면 거기로 끌어당긴다.
                    const double v_along = world_vx * std::cos(shadow_bearing_)
                                          + world_vy * std::sin(shadow_bearing_);
                    const double v_cross = -world_vx * std::sin(shadow_bearing_)
                                          + world_vy * std::cos(shadow_bearing_);
                    along_track_ += v_along * dt;
                    cross_track_ += v_cross * dt;

                    // Bound correction rate; never undo more than this tick's forward travel.
                    if (use_anchor_ && axis_ready_ && far_valid && portal_known) {
                        double target_along = along_track_;
                        bool apply_anchor = false;
                        if (wall_far_ >= far_open_) {
                            if (!exit_approach_) {
                                target_along = std::min(along_track_, portal_along - far_open_);
                                apply_anchor = true;
                            }
                        } else {
                            const double implied = portal_along - wall_far_;
                            if (implied >= anchor_r_lo_ * along_track_ - anchor_slack_ &&
                                implied <= anchor_r_hi_ * along_track_ + anchor_slack_) {
                                target_along = implied;
                                apply_anchor = true;
                            }
                        }
                        if (apply_anchor) {
                            const double k_a = 1.0 - std::exp(-dt / std::max(anchor_tau_, 1e-3));
                            const double limit = anchor_max_correction_rate_ * dt;
                            const double backward_limit = std::min(limit, std::max(0.0, v_along * dt));
                            const double correction = std::clamp(k_a * (target_along - along_track_),
                                                                 -backward_limit, limit);
                            along_track_ += correction;
                        }
                    }

                    // !!! 2026-10-24 !!! 벽 관측이 EKF yaw 와 크게 어긋나면 그 틱의 벽 관측(횡위치/yaw 둘 다)을 버린다.
                    // EKF yaw(IMU)의 편향은 실측 ~1~3도라, 벽이 말하는 yaw 보정량(yaw_off 목표)이 wall_max_yaw_off 를 넘으면
                    // 벽 쪽이 틀린 것이다. 터널 안 장애물 회피로 차가 축에서 20도 넘게 틀어지면 벽이 한쪽만 보여 dpsi 가
                    // 작게/반대 부호로 나와(lane_fusion_1024_1756.bag: 실제 +18~+34도, 벽 -5~-11도) /odom yaw 가 24~46도 틀어졌고,
                    // 제어가 그걸 따라 조향 -40도로 포화해 벽에 박았다. EKF yaw 는 같은 구간에서 실제와 0.3도 안쪽이었다.
                    if (axis_ready_ && wall_fresh) {
                        const double yaw_off_target = wrapPi(shadow_bearing_ - wall_dpsi_ - yaw_w);
                        if (std::fabs(yaw_off_target) <= wall_max_yaw_off_) {
                            const double k = 1.0 - std::exp(-dt / wall_tau_);
                            cross_track_ += k * ((wall_e_c_ - wall_ec0_) - cross_track_);
                            // 차 방향 = 축 방향 - dpsi. EKF yaw 와의 차이를 같은 시정수로 따라간다.
                            yaw_off_ += k * (yaw_off_target - yaw_off_);
                        } else {
                            ROS_WARN_THROTTLE(1.0, "[localization/odom_blender] 벽 관측 무시: EKF 대비 yaw 보정 목표 %.1f도 > 한도 %.1f도 "
                                              "(벽 dpsi %.1f도) - EKF yaw 를 유지한다",
                                              yaw_off_target * 180.0 / M_PI, wall_max_yaw_off_ * 180.0 / M_PI,
                                              wall_dpsi_ * 180.0 / M_PI);
                        }
                    }

                    dr_x_ = last_gps_x_ + along_track_ * std::cos(shadow_bearing_)
                                         - cross_track_ * std::sin(shadow_bearing_);
                    dr_y_ = last_gps_y_ + along_track_ * std::sin(shadow_bearing_)
                                         + cross_track_ * std::cos(shadow_bearing_);
                }
            }
            out_x = dr_x_;
            out_y = dr_y_;

            const double t_shadow = (now - shadow_start_time_).toSec();
            const double grown = shadow_growth_var_per_s2_ * t_shadow * t_shadow;
            var_x = last_gps_cov_[0] + grown;
            var_y = last_gps_cov_[7] + grown;
        } else if (in_blend_) {
            const double t = (now - blend_start_time_).toSec();
            const double alpha = std::clamp(t / blend_duration_, 0.0, 1.0);
            // 현재 GPS 위치에 복귀 시 오차의 잔여분만 더한다.
            out_x = last_gps_x_ + (1.0 - alpha) * blend_offset_x_;
            out_y = last_gps_y_ + (1.0 - alpha) * blend_offset_y_;
            // 분산도 같이 수렴시킴 - 블렌드 중엔 아직 추측항법 불확실성이 안 가셨다고 봄.
            const double t_shadow_end = (blend_start_time_ - shadow_start_time_).toSec();
            const double grown_at_end = shadow_growth_var_per_s2_ * t_shadow_end * t_shadow_end;
            var_x = last_gps_cov_[0] + (1.0 - alpha) * grown_at_end;
            var_y = last_gps_cov_[7] + (1.0 - alpha) * grown_at_end;
            yaw_off_out_ = yaw_off_ * (1.0 - alpha);   // 보정한 yaw 에서 EKF yaw 로 서서히 복귀
            if (alpha >= 1.0) in_blend_ = false;
        } else {
            out_x = last_gps_x_;
            out_y = last_gps_y_;
            var_x = last_gps_cov_[0];
            var_y = last_gps_cov_[7];
        }

        nav_msgs::Odometry out;
        out.header.stamp = now;
        out.header.frame_id = "map";  // Planning 인터페이스 명세: 전역 ENU는 map 프레임
        out.child_frame_id = "base_link";

        out.pose.pose.position.x = out_x;
        out.pose.pose.position.y = out_y;
        out.pose.pose.position.z = 0.0;
        // 음영구간엔 벽으로 보정한 yaw, 복귀 블렌드 동안엔 그 보정을 서서히 푼다. 그 외엔 EKF yaw 그대로.
        const double yaw_corr = in_shadow_ ? yaw_off_ : (in_blend_ ? yaw_off_out_ : 0.0);
        out.pose.pose.orientation = (yaw_corr != 0.0)
            ? rotateYaw(msg->pose.pose.orientation, yaw_corr) : msg->pose.pose.orientation;

        std::fill(out.pose.covariance.begin(), out.pose.covariance.end(), 0.0);
        out.pose.covariance[0] = var_x;
        out.pose.covariance[7] = var_y;
        // 자세(orientation) 쪽 분산은 ekf_internal(자세 담당) 값을 그대로 승계.
        for (int i : {21, 28, 35}) out.pose.covariance[i] = msg->pose.covariance[i];

        out.twist = msg->twist;  // 속도/각속도는 그대로 ekf_internal 승계(오늘 문제의 원인 아니었음)

        pub_.publish(out);
        // tf(odom->base_link)도 최종 /odom 과 같은 위치로 낸다(2026-10-04). 예전엔 EKF 가 자기 내부 추정치로 냈고, 그래서
        // RViz 의 base_link/lidar 축, 뷰 중심, base_link 프레임 마커가 /odom 과 달랐다(GT 비교: 터널에서 EKF 는 앞뒤 +42m).
        // ekf.yaml 의 publish_tf 는 false 로 껐다 - 이 노드가 유일한 odom->base_link 발행자다.
        publishTf(out_x, out_y, 0.0, out.pose.pose.orientation, now);
    }

    void publishTf(double x, double y, double z, const geometry_msgs::Quaternion& q, const ros::Time& stamp) {
        geometry_msgs::TransformStamped t;
        t.header.stamp = stamp;
        t.header.frame_id = "odom";      // map->odom 은 launch 의 정적 항등 tf
        t.child_frame_id = "base_link";
        t.transform.translation.x = x;
        t.transform.translation.y = y;
        t.transform.translation.z = z;
        t.transform.rotation = q;
        tf_br_.sendTransform(t);
    }

    tf::TransformBroadcaster tf_br_;
    double blend_duration_ = 1.5;
    double shadow_growth_var_per_s2_ = 0.09;

    bool has_fix_ = false;
    double last_gps_x_ = 0.0, last_gps_y_ = 0.0;
    boost::array<double, 36> last_gps_cov_{};
    ros::Time last_gps_time_;
    double gps_outlier_speed_thresh_ = 55.0;  // m/s - 이보다 빠른 "이동"을 내포하면 이상치로 거부
    ros::Time last_outlier_warn_;

    bool in_shadow_ = false;
    bool was_dead_reckoning_ = false;
    double dr_x_ = 0.0, dr_y_ = 0.0;
    ros::Time shadow_start_time_;
    // 음영구간 진입시 고정하는 기준헤딩 + along/cross-track 적분값(위 ekfCallback 참고)
    double shadow_bearing_ = 0.0;
    double along_track_ = 0.0, cross_track_ = 0.0;

    // 라이다 벽 관측 (2026-10-03)
    // EKF 의 횡속도 vy 는 터널에서 -1.2m/s(GT 는 0), 충돌 후엔 -20m/s 까지 폭주한다(GT 비교, 2026-10-03). 음영
    // 추측항법에선 vy 를 0 으로 본다(횡방향은 벽 관측이 잡는다). 되돌리려면 1.0.
    double shadow_vy_scale_ = 0.0, shadow_speed_scale_ = 1.0;
    std::deque<std::pair<double, double>> yaw_hist_;   // (시각[s], EKF yaw)
    double wall_stamp_ = 0.0;
    double wall_far_ = std::nan("");
    double portal_after_straight_ = 20.0, far_open_ = 27.0, anchor_tau_ = 0.3;
    bool use_anchor_ = true;
    double anchor_max_correction_rate_ = 2.0, far_jump_tolerance_ = 6.0;
    int far_confirm_samples_ = 3;
    double anchor_forward_speed_ = 0.0;
    bool far_has_reference_ = false, exit_approach_ = false;
    double far_seen_stamp_ = 0.0, far_reference_stamp_ = 0.0, far_reference_ = 0.0;
    double far_pending_stamp_ = 0.0, far_pending_ = 0.0;
    int far_pending_n_ = 0, far_near_n_ = 0;
    double anchor_r_lo_ = 0.6, anchor_r_hi_ = 1.1, anchor_slack_ = 5.0;
    bool use_rate_model_ = true;
    double rate_a_ = 0.401, rate_b_ = 0.01605, rate_min_ = 0.45;
    std::deque<double> ego_rx_times_;     // /ego_status 도착 시각(최근 1초)
    double r_hat_ = 1.0;
    double wall_timeout_ = 0.3, wall_tau_ = 0.3;
    int wall_init_samples_ = 5;
    bool wall_valid_ = false;
    double wall_e_c_ = 0.0, wall_dpsi_ = 0.0;
    double wall_max_yaw_off_ = 6.0 * M_PI / 180.0;
    ros::Time wall_rx_time_;
    bool axis_ready_ = false;
    int wall_init_n_ = 0;
    double wall_init_sin_ = 0.0, wall_init_cos_ = 0.0, wall_init_ec_ = 0.0;
    double wall_ec0_ = 0.0;
    double wall_axis_ = std::nan(""), wall_straight_end_ = std::nan("");
    bool post_straight_ = false;
    double yaw_off_ = 0.0, yaw_off_out_ = 0.0;

    bool in_blend_ = false;
    double blend_offset_x_ = 0.0, blend_offset_y_ = 0.0;
    ros::Time blend_start_time_;

    ros::Time last_ekf_time_;
    ros::Time last_warn_time_;

    ros::Publisher pub_;
    ros::Subscriber gps_sub_, shadow_sub_, ekf_sub_, wall_sub_, ego_rate_sub_;
};

// ============================================================================
int main(int argc, char** argv) {
    ros::init(argc, argv, "localization_node");
    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");

    // 파라미터 이름 충돌 방지용 서브 네임스페이스 (~gps/..., ~imu/..., ~speed/..., ~odom/...)
    ros::NodeHandle gps_pnh(pnh, "gps");
    ros::NodeHandle imu_pnh(pnh, "imu");
    ros::NodeHandle speed_pnh(pnh, "speed");
    ros::NodeHandle odom_pnh(pnh, "odom");

    GpsPreprocessor      gps(nh, gps_pnh);
    ImuPreprocessor      imu(nh, imu_pnh);
    EgoSpeedPreprocessor speed(nh, speed_pnh);
    OdomBlender          odom_blender(nh, odom_pnh);

    ROS_INFO("[localization] 센서 전처리 준비 완료 - "
             "최종 출력 /odom은 이제 OdomBlender가 냄(GPS 직접반영 + 음영구간 추측항법). "
             "ekf_localization_node는 자세/속도 융합용으로만 쓰이고 그 위치 출력은 "
             "/odom/ekf_internal로 내부용(launch에서 remap 필요). "
             "/odom/wheel_speed 는 /ego_status 속도(시뮬 기준) 그대로임.");

    ros::spin();
    return 0;
}
