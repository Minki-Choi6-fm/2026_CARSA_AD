# 어느 쪽 선인가
uint8 SIDE_UNKNOWN = 0
uint8 SIDE_LEFT    = 1
uint8 SIDE_RIGHT   = 2
uint8 side

# 선의 종류 (Planning이 "넘어도 되는가" 판단에 사용)
uint8 TYPE_UNKNOWN      = 0
uint8 TYPE_SOLID        = 1
uint8 TYPE_DASHED       = 2
uint8 TYPE_DOUBLE_SOLID = 3
uint8 type

uint8 COLOR_UNKNOWN = 0
uint8 COLOR_WHITE   = 1
uint8 COLOR_YELLOW  = 2
uint8 COLOR_BLUE    = 3
uint8 color

# 차량 좌표계(base_link)에서의 선 모양: y = c0 + c1*x + c2*x^2 + c3*x^3   [m]
#   x = 전방, y = 좌측
#   2차까지만 맞췄으면 c3 = 0
float32[4] coeff
float32 x_min        # 이 다항식이 유효한 전방 구간 시작 [m] (실제로 본 구간만)
float32 x_max        # 끝 [m]
float32 confidence   # 0.0 ~ 1.0
