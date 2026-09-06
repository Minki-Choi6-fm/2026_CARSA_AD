Header header

bool left_present
geometry_msgs/Point32[] left_points   # 픽셀 좌표 (x=u, y=v, z 미사용)
uint8 COLOR_UNKNOWN = 0
uint8 COLOR_WHITE   = 1
uint8 COLOR_YELLOW  = 2
uint8 left_color

bool right_present
geometry_msgs/Point32[] right_points
uint8 right_color
