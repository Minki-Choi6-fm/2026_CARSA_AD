// ============================================================================
// waypoint_recorder_node.cpp
//   GPS(latitude/longitude/altitude) 기반 waypoint 기록 노드.
//   /ego_status의 position이 대회 측 제한으로 추정되어 항상 0.0으로 옴 -> 대신
//   GPS 위경도를 직접 로컬 평면좌표(x=동쪽, y=북쪽 [m])로 변환해서 기록.
//
//   좌표 변환: 첫 GPS fix(혹은 기존 origin 파일)를 원점으로 삼는 Equirectangular
//   근사 투영. K-City 정도 크기(수백m ~ 수km)에서는 오차가 사실상 무시할 만큼 작음.
//
//   *** 중요 ***
//   여기서 만든 origin 파일(gps_origin.txt)은 나중에 lateral_mpc_node(실주행 제어)도
//   반드시 "똑같은 파일"을 읽어서 똑같은 원점 기준으로 변환해야 합니다.
//   원점이 다르면 기록된 경로와 실시간 위치가 서로 다른 좌표계에 놓입니다.
//   -> 이 노드를 먼저 한 번 돌려서 origin 파일을 만든 뒤, 그 경로를 lateral_mpc_node의
//      launch 파라미터로도 똑같이 넘겨주세요.
// ============================================================================

#include <ros/ros.h>
#include <morai_msgs/GPSMessage.h>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <string>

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

void saveOrigin(const std::string& path, const GpsOrigin& origin) {
    std::ofstream f(path);
    f << std::setprecision(12) << origin.lat0 << " " << origin.lon0 << " " << origin.alt0 << "\n";
}

// 위경도 -> 원점 기준 로컬 평면좌표 (x: 동쪽+, y: 북쪽+, z: 고도차)
void latlonToLocal(double lat, double lon, double alt, const GpsOrigin& origin,
                    double& x, double& y, double& z) {
    constexpr double kEarthRadius = 6378137.0;  // WGS84 적도 반지름 [m], 소규모 지역 근사엔 충분
    double lat0_rad = origin.lat0 * M_PI / 180.0;
    double lat_rad = lat * M_PI / 180.0;
    double lon_rad = lon * M_PI / 180.0;
    double lon0_rad = origin.lon0 * M_PI / 180.0;
    x = (lon_rad - lon0_rad) * std::cos(lat0_rad) * kEarthRadius;
    y = (lat_rad - lat0_rad) * kEarthRadius;
    z = alt - origin.alt0;
}

class WaypointRecorderNode {
public:
    WaypointRecorderNode(ros::NodeHandle& nh, ros::NodeHandle& pnh) {
        pnh.param<std::string>("output_csv", output_csv_, std::string("path.csv"));
        pnh.param<std::string>("origin_file", origin_file_, std::string("gps_origin.txt"));
        pnh.param("min_point_dist", min_point_dist_, 0.5);  // 최소 이 거리(m) 이상 움직여야 한 점 기록

        if (loadOrigin(origin_file_, origin_)) {
            ROS_INFO("[waypoint_recorder] 기존 origin 로드: lat0=%.8f lon0=%.8f alt0=%.3f",
                     origin_.lat0, origin_.lon0, origin_.alt0);
        } else {
            ROS_INFO("[waypoint_recorder] origin 파일 없음 -> 첫 GPS fix로 새로 생성: %s",
                     origin_file_.c_str());
        }

        out_.open(output_csv_, std::ios::out | std::ios::trunc);
        out_ << "x,y,z\n";

        gps_sub_ = nh.subscribe("/gps", 1, &WaypointRecorderNode::gpsCallback, this);
        ROS_INFO("[waypoint_recorder] 기록 시작 -> %s (최소 %.2fm 이동마다 기록)",
                 output_csv_.c_str(), min_point_dist_);
    }

    ~WaypointRecorderNode() {
        if (out_.is_open()) out_.close();
        ROS_INFO("[waypoint_recorder] 총 %d개 점 기록 완료: %s", count_, output_csv_.c_str());
    }

private:
    void gpsCallback(const morai_msgs::GPSMessage::ConstPtr& msg) {
        // origin 파일이 없었으면 이번 fix를 원점으로 확정하고 저장
        if (!origin_.valid) {
            origin_.lat0 = msg->latitude;
            origin_.lon0 = msg->longitude;
            origin_.alt0 = msg->altitude;
            origin_.valid = true;
            saveOrigin(origin_file_, origin_);
            ROS_INFO("[waypoint_recorder] 새 origin 저장: lat0=%.8f lon0=%.8f alt0=%.3f",
                     origin_.lat0, origin_.lon0, origin_.alt0);
        }

        double x, y, z;
        latlonToLocal(msg->latitude, msg->longitude, msg->altitude, origin_, x, y, z);

        if (!has_last_) {
            writePoint(x, y, z);
            has_last_ = true;
            last_x_ = x;
            last_y_ = y;
            return;
        }

        double dist = std::hypot(x - last_x_, y - last_y_);
        if (dist >= min_point_dist_) {
            writePoint(x, y, z);
            last_x_ = x;
            last_y_ = y;
        }
    }

    void writePoint(double x, double y, double z) {
        out_ << std::setprecision(10) << x << "," << y << "," << z << "\n";
        out_.flush();  // 중간에 노드 죽어도 그때까지 기록한 건 남도록
        ++count_;
        ROS_INFO_THROTTLE(1.0, "[waypoint_recorder] %d개 기록됨 (마지막: %.2f, %.2f)", count_, x, y);
    }

    std::string output_csv_;
    std::string origin_file_;
    double min_point_dist_ = 0.5;

    GpsOrigin origin_;
    std::ofstream out_;
    bool has_last_ = false;
    double last_x_ = 0.0, last_y_ = 0.0;
    int count_ = 0;

    ros::Subscriber gps_sub_;
};

int main(int argc, char** argv) {
    ros::init(argc, argv, "waypoint_recorder_node");
    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");
    WaypointRecorderNode node(nh, pnh);
    ros::spin();
    return 0;
}
