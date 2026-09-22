# Detection2D.msg
#   camera_detection_node(YOLO)의 2D 탐지 결과 하나. 아직 거리/3D 정보 없음
#   (라이다 클러스터와의 융합은 별도 노드에서 처리 예정).

string class_name
float32 confidence
int32 bbox_x1
int32 bbox_y1
int32 bbox_x2
int32 bbox_y2
int32 track_id   # ByteTrack(camera_detection_node)이 부여한 프레임 간 고정 ID. 못 받으면 -1
