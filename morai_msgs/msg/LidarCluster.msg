# LidarCluster.msg
#   lidar_node의 DBSCAN+OBB 클러스터링 결과 하나.
#   좌표는 전부 "lidar" 프레임 기준 (x=좌우, y=전방, z=위 - REP-103과 다름, 실측 확인됨).

geometry_msgs/Point center   # OBB 중심 (지면제거+클러스터링 후 보정된 중심점)
geometry_msgs/Vector3 size   # x=length(주축 방향), y=width(부축 방향), z=height
float32 yaw                 # 주축이 라이다 x축과 이루는 각 [rad]
float32 distance            # 라이다로부터 수평(x,y) 거리 [m]
int32 num_points             # 클러스터 포인트 수 (신뢰도 참고용)

# 2026-09-24: 원본 포인트(x,y,z 순으로 평탄화, 길이 = num_points*3) - object_fusion_node가
# 같은 카메라 박스에 매칭된 여러 클러스터를 발견했을 때, 요약값(center/size/yaw)만으로는
# 다시 합쳐서 정확한 박스를 못 만들기 때문에 원본 포인트를 그대로 실어보냄. geometry_msgs/
# Point[]보다 float32[]가 메시지 용량이 작음(포인트당 24바이트 -> 12바이트).
float32[] points_flat
