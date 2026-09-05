# RecognizedObject.msg
#   object_fusion_node의 최종 결과물 하나: 라이다 클러스터(기하) + 카메라 YOLO(분류) 매칭 결과.
#   카메라와 매칭 안 되면 class_name="unknown", confidence=0.0 (그래도 장애물 박스 자체는 유지 -
#   Planning 쪽 "정적장애물"류로 쓰일 수 있게 절대 드롭하지 않음).

string class_name
float32 confidence
int32 type   # Planning 스펙 매핑: 0=보행자, 1=NPC차량, 2=정적장애물(미분류 포함), -1=ego(안 씀)

geometry_msgs/Point center    # /perception/recognized_objects: 라이다 프레임 (x=전방,y=좌측,z=위)
                               # /perception/recognized_objects_global: odom 프레임(전역, global_transform_node.py)
geometry_msgs/Vector3 size    # x=length(주축),y=width(부축),z=height
float32 yaw
float32 distance
int32 num_points

# ---- tracking_node.py가 채우는 필드 (/perception/tracked_objects만 유의미) ----
int32 unique_id                    # 트랙 ID, 트랙이 살아있는 동안 고정. 그 전 단계 토픽에서는 의미 없음(0)
geometry_msgs/Vector3 velocity     # 칼만필터 추정 속도 [m/s], odom 프레임(x=동,y=북,z=0). 그 전 단계는 (0,0,0)
geometry_msgs/Vector3 acceleration # 칼만필터 추정 가속도 [m/s^2], odom 프레임. 그 전 단계는 (0,0,0)
