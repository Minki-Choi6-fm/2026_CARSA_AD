#!/usr/bin/env python3
"""
UDP <-> ROS 브릿지 (2026-09-22 전면 재작성)
------------------------------------------------
근거 자료 (이 순서로 우선함):
  1) MORAI-Autonomous/MORAI-NetworkModule GitHub, branch 26.R1.0
     (https://github.com/MORAI-Autonomous/MORAI-NetworkModule/tree/26.R1.0)
     - lib/define/*.py 의 ctypes.Structure 필드 정의 (오프셋의 1차 근거)
  2) MORAI 공식 "UDP 통신 메세지" 문서 (32p, help-morai-sim.scrollhelp.site)
     - 패킷 총 길이 / 필드 순서 확인용
  3) KATRI 2026 대회 규정집 v1.1
     - 이번 대회에서 허용된 채널, 대회용 시뮬레이터 버전(25.S4.MolitComp03),
       "Competition Vehicle Status" 채널 스펙(경쟁 채널은 pos/vel_y,z/accel_x,y,z/
       타이어 동역학 필드를 안 채워서 0으로 보낸다 - 필드 자체가 없는 게 아니라
       "값이 0으로 옴")

★ 중요 - 이번 재작성으로 확인된 버전 불일치:
  GitHub repo(26.R1.0)의 EgoVehicleStatus / EgoCtrlCmd 구조체는 최신판이라
  팀이 실제로 붙는 대회 시뮬레이터(25.S4, 더 오래된 프로토콜)보다 필드가
  더 많다:
    - EgoVehicleStatus: 26.R1.0 은 front_steer 뒤에 rear_steer(4B)가 있고,
      link_id(38B) 뒤에 tire_lateral_force/side_slip_angle/
      tire_cornering_stiffness(각 4개 float)와 distance_left/right_lane_boundary,
      cross_track_error 가 더 있음 (총 245B).
    - 팀이 실측 캡처로 확인한 실제 패킷은 front_steer 바로 뒤에 link_id 가
      온다 (rear_steer 없음) - 즉 이 필드가 추가되기 전 버전의 프로토콜.
    - EgoCtrlCmd 도 마찬가지: repo는 rear_steer 포함 27바이트, 공식 PDF의
      "전체 55바이트/데이터 23바이트"와 팀의 실측(data_length=23)은 모두
      rear_steer 없는 버전과 일치.
  결론: 오프셋 계산은 26.R1.0 구조체를 그대로 베끼지 않고, "필드 등장 순서"만
  가져오되 rear_steer 이후에 추가된 필드들은 이 대회 시뮬레이터에는 없는 것으로
  보고 제외했다. (아래 EgoVehicleStatusUDP/CtrlCmdUDP 클래스 주석 참고)

  VLP16 3D 라이다 원본 UDP 포맷과 HD 카메라 다중 조각 재조립 포맷은 위 세
  자료 어디에도 없다 (repo 는 구형 2D 라이다만 있고, 카메라는 고정 크기
  단일패킷 구조체만 있음). 이 두 개는 팀이 실측 캡처로 검증한 로직을
  그대로 이식했다.

발행:
  /ego_status              (morai_msgs/EgoVehicleStatus, 필요한 필드만)
  /gps                     (morai_msgs/GPSMessage) - NMEA 0183(GPRMC/GPGGA)
  /imu                     (sensor_msgs/Imu)
  /camera1..4/image_jpeg/compressed  (sensor_msgs/CompressedImage)
  /lidar/points             (sensor_msgs/PointCloud2) - VLP-16 디코딩 + 모션왜곡 보정
  /CollisionData           (morai_msgs/CollisionData)
  /ego_link_id             (std_msgs/String) - MGeo 링크 ID
구독:
  /ctrl_cmd                (morai_msgs/CtrlCmd) -> UDP로 변환해서 MORAI로 전송

이번 재작성에서 새로 들어간 것 (공식 자료에는 없고 이 프로젝트 고유):
  - 소스 IP 필터링: rosparam ~dest_ip 가 지정돼 있으면, 그 주소가 아닌 곳에서
    온 패킷은 버린다. 같은 LAN 위에 다른 MORAI 인스턴스가 같은 포트로 쏘는
    상황(2026-09-22 "비틀비틀" 조향의 실제 원인으로 확인됨)을 막기 위함.
    ~dest_ip 를 아예 안 주면(로컬 단일 PC 테스트) 필터를 걸지 않는다.
"""
import ctypes
import math
import queue
import socket
import struct
import threading
from collections import deque

import numpy as np
import rospy
from morai_msgs.msg import CtrlCmd, EgoVehicleStatus, GPSMessage, CollisionData, ObjectStatus
from sensor_msgs.msg import Imu, CompressedImage, PointCloud2, PointField
from geometry_msgs.msg import Vector3, Quaternion
from std_msgs.msg import Float64MultiArray, Header, String

# ---------------------------------------------------------------------------
# 네트워크 상수
# ---------------------------------------------------------------------------
# ⚠️ 시뮬이 도는 머신의 주소. 대회 환경(25_AIV_sensor.json 의 센서 hostIP/destinationIP):
#   시뮬 PC = 192.168.0.1, 알고리즘 PC = 192.168.0.10. 이 기본값을 쓰면(=rosrun을 파라미터
#   없이 그냥 실행해도) 아래 소스 IP 필터가 자동으로 이 주소 기준으로 켜진다.
#   구성이 바뀌면 rosrun/launch에서 _dest_ip:=<시뮬 PC 주소> 로 덮어쓸 것 - 그 값 기준으로
#   필터도 같이 바뀐다. 한 PC 에서 시뮬까지 같이 돌릴 때(루프백 테스트)는 _dest_ip:=127.0.0.1.
DEST_IP_DEFAULT = "192.168.0.1"

CTRL_CMD_PORT = 9093  # MORAI Network Settings 의 Host PORT 와 일치해야 함

# "Competition Vehicle Status" (대회 규정 허용 채널, pos/vel_y,z/accel_x,y,z/
# 타이어 동역학 필드가 0으로 옴) 의 실제 Destination PORT.
# MORAI Network Settings 화면에서 직접 확인한 값 = 9099.
# (과거 코드에 9109/9111 이 섞여 쓰인 적이 있었는데 둘 다 틀렸음 - 9111은
#  Ego Vehicle Status(GT, 개발용, 제출 시 실격), 9109는 예전에 잘못 적었던 값.)
EGO_INFO_RECV_PORT_DEFAULT = 9099

GPS_RECV_PORT = 2503
IMU_RECV_PORT = 2505
CAMERA_PORTS = {1: 2507, 2: 2509, 3: 2511, 4: 2513}
LIDAR_RECV_PORT = 2501
COLLISION_RECV_PORT = 9092  # 0 이면 수신 안 함

STEER_RATIO_CORRECTION = 0.7
STEER_SIGN = 1.0

VLP16_VERTICAL_ANGLES_DEG = [
    -15, 1, -13, 3, -11, 5, -9, 7, -7, 9, -5, 11, -3, 13, -1, 15
]
VLP16_VERTICAL_ANGLES_RAD = [math.radians(a) for a in VLP16_VERTICAL_ANGLES_DEG]


# ---------------------------------------------------------------------------
# ctypes 패킷 구조체 - MORAI-NetworkModule(26.R1.0) lib/define/*.py 패턴을 따름.
# _pack_ = 1 로 패딩 없이 강제(공식 repo의 Base 클래스와 동일).
# ---------------------------------------------------------------------------
class _Packed(ctypes.Structure):
    _pack_ = 1


class EgoCtrlCmdPacket(_Packed):
    """송신용. 공식 repo EgoCtrlCmd.py 에서 rear_steer 필드를 뺀 버전
    (위 모듈 docstring의 "버전 불일치" 참고 - 이 대회 시뮬레이터는 rear_steer가
    없는 구버전 프로토콜을 쓴다. data_length=23, 총 55바이트가 공식 PDF와도 일치)."""
    _fields_ = [
        ("header", ctypes.c_char * 14),      # "#MoraiCtrlCmd$"
        ("data_length", ctypes.c_int32),
        ("aux_data", ctypes.c_int32 * 3),
        ("ctrl_mode", ctypes.c_int8),
        ("gear", ctypes.c_int8),
        ("cmd_type", ctypes.c_int8),
        ("velocity", ctypes.c_float),
        ("acceleration", ctypes.c_float),
        ("accel", ctypes.c_float),
        ("brake", ctypes.c_float),
        ("front_steer", ctypes.c_float),
        ("tail", ctypes.c_char * 2),
    ]


class ImuPacket(_Packed):
    """공식 repo lib/define/IMU.py 와 완전히 동일 (오프셋 대조 완료, 불일치 없음)."""
    _fields_ = [
        ("header", ctypes.c_char * 9),       # "#IMUData$"
        ("data_length", ctypes.c_int32),
        ("aux_data", ctypes.c_int32 * 3),
        ("sec", ctypes.c_int32),
        ("nsec", ctypes.c_int32),
        ("ori_w", ctypes.c_double),
        ("ori_x", ctypes.c_double),
        ("ori_y", ctypes.c_double),
        ("ori_z", ctypes.c_double),
        ("ang_vel_x", ctypes.c_double),
        ("ang_vel_y", ctypes.c_double),
        ("ang_vel_z", ctypes.c_double),
        ("lin_acc_x", ctypes.c_double),
        ("lin_acc_y", ctypes.c_double),
        ("lin_acc_z", ctypes.c_double),
        ("tail", ctypes.c_char * 2),
    ]


class CollisionDataEntry(_Packed):
    """공식 repo CollisionData.py 의 Data 서브구조체와 동일."""
    _fields_ = [
        ("obj_type", ctypes.c_int16),
        ("obj_id", ctypes.c_int16),
        ("pos_x", ctypes.c_float),
        ("pos_y", ctypes.c_float),
        ("pos_z", ctypes.c_float),
        ("global_offset_x", ctypes.c_float),
        ("global_offset_y", ctypes.c_float),
        ("global_offset_z", ctypes.c_float),
    ]


class CollisionDataPacket(_Packed):
    """공식 repo CollisionData.py 와 완전히 동일 (오프셋 대조 완료, 불일치 없음 -
    팀이 2026-08-06 실측으로 확인했던 offset 39/28/5/181 이 그대로 official 구조체와
    일치함이 이번 재작성으로 재확인됨)."""
    _fields_ = [
        ("header", ctypes.c_char * 15),      # "#CollisionData$"
        ("data_length", ctypes.c_int32),
        ("aux_data", ctypes.c_int32 * 3),
        ("sec", ctypes.c_int32),
        ("nsec", ctypes.c_int32),
        ("data", CollisionDataEntry * 5),
        ("tail", ctypes.c_char * 2),
    ]


# EgoVehicleStatus(Competition Vehicle Status)는 위 사유로 ctypes 고정 구조체
# 대신 수동 오프셋 파싱을 쓴다 (필드 순서는 공식 repo 26.R1.0과 동일하되,
# rear_steer 이후 추가분은 이 대회 시뮬 버전엔 없다고 보고 뺐음 - link_id 뒤에
# 남는 잉여 바이트가 있어도 무시하도록 tail 위치 대신 "필요한 필드까지만" 읽는다).
_EGO_STATUS_HEADER = b"#MoraiInfo$"          # 11 bytes
_EGO_STATUS_GEAR_OFF = 36
_EGO_STATUS_POS_OFF = 77          # pos_x,y,z (float*3)
_EGO_STATUS_RPY_OFF = 89          # roll,pitch,yaw (float*3)
_EGO_STATUS_VEL_OFF = 101         # vel_x,y,z (float*3, 단위 km/h)
_EGO_STATUS_ANGVEL_OFF = 113      # ang_vel_x,y,z (float*3)
_EGO_STATUS_FRONT_STEER_OFF = 137
_EGO_STATUS_LINK_ID_OFF = 141
_EGO_STATUS_LINK_ID_LEN = 12


class _SourceFilteredReceiverMixin:
    """공식 repo의 Receiver 클래스(lib/network/UDP.py)는 recvfrom() 결과의
    출발지 주소를 아예 확인하지 않는다 - 그대로 가져오면 같은 LAN 위 다른
    MORAI 인스턴스가 같은 포트로 보낸 패킷까지 섞여 들어온다
    (2026-09-22 진단된 "비틀비틀" 조향의 실제 원인). 이 프로젝트 고유로
    추가하는 필터."""

    def _init_source_filter(self, expected_src_ip):
        self._expected_ip = expected_src_ip
        self._warned_ip = None

    def _accept(self, addr):
        if self._expected_ip is None or addr[0] == self._expected_ip:
            return True
        if addr[0] != self._warned_ip:
            self._warned_ip = addr[0]
            rospy.logwarn(
                "[udp_bridge] %s: %s 에서 온 패킷 무시함 (기대한 소스: %s) - "
                "같은 LAN에 다른 MORAI 인스턴스가 떠 있는 거 아닌지 확인할 것.",
                type(self).__name__, addr[0], self._expected_ip)
        return False


class CtrlCmdUDP:
    def __init__(self, ip, port):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.address = (ip, port)
        self._pkt = EgoCtrlCmdPacket()
        self._pkt.header = b'#MoraiCtrlCmd$'
        self._pkt.data_length = 23
        self._pkt.aux_data[:] = (0, 0, 0)
        self._pkt.tail = b'\r\n'

    def send(self, accel, brake, front_steer_rad, gear=4, mode=2, cmd_type=1,
              velocity=0.0, acceleration=0.0):
        p = self._pkt
        p.ctrl_mode = mode
        p.gear = gear
        p.cmd_type = cmd_type
        p.velocity = velocity
        p.acceleration = acceleration
        p.accel = accel
        p.brake = brake
        p.front_steer = front_steer_rad
        raw = ctypes.string_at(ctypes.addressof(p), ctypes.sizeof(p))
        self.sock.sendto(raw, self.address)


class EgoInfoReceiverUDP(_SourceFilteredReceiverMixin):
    """diag_seq=True 로 켜면 패킷의 sec/nsec(시뮬레이터가 이 상태를 계산한
    시각)을 이용해 네트워크 구간에서의 순서 역전/큰 간격을 카운트해서
    2초마다 로그로 찍는다 (2026-09-22 - 로컬/루프백에서는 재현 안 되고
    시뮬 PC와 실제 LAN으로 연결했을 때만 조향이 흔들리는 증상의 원인이
    네트워크 재정렬/유실인지 숫자로 확인하기 위한 임시 진단용)."""

    def __init__(self, ip, port, callback, expected_src_ip=None, diag_seq=False):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 * 1024 * 1024)
        self.sock.bind((ip, port))
        self._callback = callback
        self._init_source_filter(expected_src_ip)
        self._diag_seq = diag_seq
        self._diag_prev_sim_us = None
        self._diag_prev_arrival = None
        self._diag_count = 0
        self._diag_reorder = 0
        self._diag_gap = 0
        self._diag_max_gap_ms = 0.0
        self._diag_last_log = 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not rospy.is_shutdown():
            raw_data, addr = self.sock.recvfrom(65535)
            if not self._accept(addr):
                continue
            parsed = self._parse(raw_data)
            if parsed is not None:
                self._callback(parsed)

    def _run_diag(self, sec, nsec):
        now = rospy.get_time()
        sim_us = sec * 1_000_000 + nsec // 1000
        self._diag_count += 1
        if self._diag_prev_sim_us is not None:
            delta_us = sim_us - self._diag_prev_sim_us
            if delta_us < 0:
                self._diag_reorder += 1
                rospy.logwarn("[udp_bridge][diag_seq] EgoInfo 순서 역전! %.2fms 과거값이 "
                              "뒤늦게 도착함 (누적 %d회)", -delta_us / 1000.0, self._diag_reorder)
            elif delta_us / 1000.0 > 60.0:
                self._diag_gap += 1
                self._diag_max_gap_ms = max(self._diag_max_gap_ms, delta_us / 1000.0)
                rospy.logwarn("[udp_bridge][diag_seq] EgoInfo 큰 간격 %.1fms (누적 %d회)",
                              delta_us / 1000.0, self._diag_gap)
        self._diag_prev_sim_us = sim_us
        if now - self._diag_last_log > 2.0:
            self._diag_last_log = now
            rospy.loginfo("[udp_bridge][diag_seq] 수신 %d개 | 역전 %d회 | 큰간격 %d회(최대 %.1fms)",
                          self._diag_count, self._diag_reorder, self._diag_gap,
                          self._diag_max_gap_ms)

    def _parse(self, raw):
        try:
            if raw[0:11] != _EGO_STATUS_HEADER:
                return None
            if self._diag_seq:
                try:
                    sec, nsec = struct.unpack('<ii', raw[27:35])
                    self._run_diag(sec, nsec)
                except struct.error:
                    pass
            gear = struct.unpack('b', raw[_EGO_STATUS_GEAR_OFF:_EGO_STATUS_GEAR_OFF + 1])[0]
            pos = struct.unpack('<fff', raw[_EGO_STATUS_POS_OFF:_EGO_STATUS_POS_OFF + 12])
            roll, pitch, yaw = struct.unpack(
                '<fff', raw[_EGO_STATUS_RPY_OFF:_EGO_STATUS_RPY_OFF + 12])
            vel = struct.unpack('<fff', raw[_EGO_STATUS_VEL_OFF:_EGO_STATUS_VEL_OFF + 12])
            ang_vel = struct.unpack(
                '<fff', raw[_EGO_STATUS_ANGVEL_OFF:_EGO_STATUS_ANGVEL_OFF + 12])
            front_steer = struct.unpack(
                '<f', raw[_EGO_STATUS_FRONT_STEER_OFF:_EGO_STATUS_FRONT_STEER_OFF + 4])[0]
            link_id = raw[_EGO_STATUS_LINK_ID_OFF:
                          _EGO_STATUS_LINK_ID_OFF + _EGO_STATUS_LINK_ID_LEN]
            link_id = link_id.decode(errors="ignore").rstrip('\x00').strip()
            try:
                sim_sec, sim_nsec = struct.unpack('<ii', raw[27:35])
            except struct.error:
                sim_sec, sim_nsec = 0, 0
            return {
                "sim_stamp": sim_sec + sim_nsec * 1e-9,
                "gear": gear, "pos": pos, "yaw_deg": yaw,
                "vel": vel, "ang_vel_z_deg_s": ang_vel[2],
                "front_steer_deg": front_steer, "link_id": link_id,
            }
        except (struct.error, IndexError):
            return None


class GpsReceiverUDP(_SourceFilteredReceiverMixin):
    """NMEA 0183 텍스트(GPRMC/GPGGA). 공식 repo lib/define/GPS.py 와 동일한
    DDMM.MMMM -> 십진도 변환 공식을 쓴다 (표현식만 다르고 계산은 동일)."""

    def __init__(self, ip, port, callback, expected_src_ip=None):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 * 1024 * 1024)
        self.sock.bind((ip, port))
        self._callback = callback
        self._last_alt = 0.0
        self._init_source_filter(expected_src_ip)
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not rospy.is_shutdown():
            raw_data, addr = self.sock.recvfrom(65535)
            if not self._accept(addr):
                continue
            for line in raw_data.decode(errors="ignore").strip().split('\r\n'):
                self._parse_line(line.strip())

    @staticmethod
    def _nmea_to_deg(dm_str, direction):
        if not dm_str or '.' not in dm_str:
            return None
        dot = dm_str.index('.')
        deg_len = dot - 2
        deg = float(dm_str[:deg_len])
        minutes = float(dm_str[deg_len:])
        val = deg + minutes / 60.0
        if direction in ('S', 'W'):
            val = -val
        return val

    def _parse_line(self, line):
        if not line.startswith('$'):
            return
        fields = line.split(',')
        sentence = fields[0][1:]
        try:
            if sentence == 'GPRMC' and len(fields) >= 7 and fields[2] == 'A':
                lat = self._nmea_to_deg(fields[3], fields[4])
                lon = self._nmea_to_deg(fields[5], fields[6])
                if lat is not None and lon is not None:
                    self._callback(lat, lon, self._last_alt)
            elif sentence == 'GPGGA' and len(fields) >= 10:
                lat = self._nmea_to_deg(fields[2], fields[3])
                lon = self._nmea_to_deg(fields[4], fields[5])
                if fields[9]:
                    self._last_alt = float(fields[9])
                if lat is not None and lon is not None:
                    self._callback(lat, lon, self._last_alt)
        except (ValueError, IndexError):
            pass


class ImuReceiverUDP(_SourceFilteredReceiverMixin):
    """공식 repo IMU.py 구조체(ImuPacket) 그대로 사용. 실차 테스트로 축/부호
    검증 완료(정지시 linear_acceleration.z=9.81, 좌회전시 angular_velocity.z 양수
    = ENU 정합)."""

    def __init__(self, ip, port, callback, expected_src_ip=None, diag_seq=False):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 * 1024 * 1024)
        self.sock.bind((ip, port))
        self._callback = callback
        self._pkt_size = ctypes.sizeof(ImuPacket)
        self._init_source_filter(expected_src_ip)
        self._diag_seq = diag_seq
        self._diag_prev_sim_us = None
        self._diag_count = 0
        self._diag_reorder = 0
        self._diag_gap = 0
        self._diag_max_gap_ms = 0.0
        self._diag_last_log = 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not rospy.is_shutdown():
            raw_data, addr = self.sock.recvfrom(65535)
            if not self._accept(addr):
                continue
            parsed = self._parse(raw_data)
            if parsed is not None:
                self._callback(parsed)

    def _run_diag(self, sec, nsec):
        now = rospy.get_time()
        sim_us = sec * 1_000_000 + nsec // 1000
        self._diag_count += 1
        if self._diag_prev_sim_us is not None:
            delta_us = sim_us - self._diag_prev_sim_us
            if delta_us < 0:
                self._diag_reorder += 1
                rospy.logwarn("[udp_bridge][diag_seq][IMU] 순서 역전! %.2fms 과거값이 "
                              "뒤늦게 도착함 (누적 %d회)", -delta_us / 1000.0, self._diag_reorder)
            elif delta_us / 1000.0 > 60.0:
                self._diag_gap += 1
                self._diag_max_gap_ms = max(self._diag_max_gap_ms, delta_us / 1000.0)
                rospy.logwarn("[udp_bridge][diag_seq][IMU] 큰 간격 %.1fms (누적 %d회)",
                              delta_us / 1000.0, self._diag_gap)
        self._diag_prev_sim_us = sim_us
        if now - self._diag_last_log > 2.0:
            self._diag_last_log = now
            rospy.loginfo("[udp_bridge][diag_seq][IMU] 수신 %d개 | 역전 %d회 | 큰간격 %d회(최대 %.1fms)",
                          self._diag_count, self._diag_reorder, self._diag_gap,
                          self._diag_max_gap_ms)

    def _parse(self, raw_data):
        if len(raw_data) != self._pkt_size:
            return None
        pkt = ImuPacket.from_buffer_copy(raw_data)
        if pkt.header != b'#IMUData$':
            return None
        if self._diag_seq:
            self._run_diag(pkt.sec, pkt.nsec)
        return {
            "secs": pkt.sec, "nsecs": pkt.nsec,
            "quat_wxyz": (pkt.ori_w, pkt.ori_x, pkt.ori_y, pkt.ori_z),
            "angular_velocity": (pkt.ang_vel_x, pkt.ang_vel_y, pkt.ang_vel_z),
            "linear_acceleration": (pkt.lin_acc_x, pkt.lin_acc_y, pkt.lin_acc_z),
        }


class CameraReceiverUDP(_SourceFilteredReceiverMixin):
    """MORAI 공식 카메라 UDP 프로토콜 중 Timestamp 필드 포함 버전.
    ⚠️ 공식 GitHub repo(lib/define/Camera.py)는 고정크기 단일 패킷 구조체만
    정의하고 있어서 이 다중조각(Index/Size/Tail) 재조립 로직과는 안 맞는다 -
    실측(SD=조각 1개, HD=여러 개)으로 검증된 팀 원본 로직을 그대로 가져옴.

    패킷 구조 (총 65000바이트 고정):
      Header(3B)="MOR" + Timestamp(8B) + Index(4B) + Size(4B)
      + Partial JPEG Data(64979B, 앞에서 Size바이트만 유효) + Tail(2B, 마지막=b"EI")
    """

    HEADER = b'MOR'
    DATA_OFFSET = 19
    DATA_FIELD_LEN = 64979
    TAIL_LAST = b'EI'

    def __init__(self, ip, port, callback, expected_src_ip=None):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        self.sock.bind((ip, port))
        self._callback = callback
        self._chunks = {}
        self._init_source_filter(expected_src_ip)
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not rospy.is_shutdown():
            raw_data, addr = self.sock.recvfrom(70000)
            if not self._accept(addr):
                continue
            self._on_packet(raw_data)

    def _on_packet(self, data):
        if len(data) < self.DATA_OFFSET or data[0:3] != self.HEADER:
            return
        try:
            index, size = struct.unpack('<ii', data[11:19])
        except struct.error:
            return
        if size < 0 or self.DATA_OFFSET + size > len(data):
            return
        tail = data[self.DATA_OFFSET + self.DATA_FIELD_LEN:
                    self.DATA_OFFSET + self.DATA_FIELD_LEN + 2]

        if index == 0:
            self._chunks = {}
        self._chunks[index] = data[self.DATA_OFFSET:self.DATA_OFFSET + size]

        if tail == self.TAIL_LAST:
            jpeg = b''.join(self._chunks[i] for i in sorted(self._chunks))
            self._chunks = {}
            self._callback(jpeg)


class Vlp16ReceiverUDP(_SourceFilteredReceiverMixin):
    """표준 Velodyne VLP-16 UDP 데이터 패킷(공개 스펙, 1206바이트) 디코딩.
    ⚠️ 공식 MORAI repo/문서 어디에도 3D LiDAR 원본 포맷은 없다(repo 는 구형
    2D LIDAR 구조체만 있음) - 팀이 실측 캡처로 검증한 로직 그대로 이식.

    좌표축: x=전방, y=좌측, z=위 (REP-103). Velodyne 공식 raw 공식(x=오른쪽,y=앞)
    에서 x,y 스왑 + y 부호 반전해서 사용."""

    PACKET_LEN = 1206
    BLOCK_LEN = 100
    NUM_BLOCKS = 12
    FLAG = 0xEEFF
    FIRING_SEQ_US = 55.296
    CHANNEL_US = 2.304
    REORDER_DISCARD_THRESHOLD_US = 500000

    def __init__(self, ip, port, callback, expected_src_ip=None):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        self.sock.bind((ip, port))
        self._callback = callback
        self._points = []
        self._prev_azimuth = None
        self._max_timestamp_us = None
        self._blocks_since_wrap = 0
        self._recent_block_counts = deque(maxlen=8)
        self._scan_queue = queue.Queue(maxsize=3)
        self._init_source_filter(expected_src_ip)
        threading.Thread(target=self._loop, daemon=True).start()
        threading.Thread(target=self._process_loop, daemon=True).start()

    def _process_loop(self):
        while not rospy.is_shutdown():
            try:
                points = self._scan_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            self._callback(points)

    def _loop(self):
        while not rospy.is_shutdown():
            raw_data, addr = self.sock.recvfrom(65535)
            if not self._accept(addr):
                continue
            if len(raw_data) != self.PACKET_LEN:
                continue
            self._parse_packet(raw_data)

    def _parse_packet(self, data):
        timestamp_us = struct.unpack('<I', data[1200:1204])[0]

        if self._max_timestamp_us is not None:
            behind_us = self._max_timestamp_us - timestamp_us
            if 0 < behind_us < self.REORDER_DISCARD_THRESHOLD_US:
                rospy.logwarn_throttle(
                    5.0, "[Vlp16Receiver] 패킷 순서 뒤바뀜 감지(%.1fms 과거) - 버림",
                    behind_us / 1000.0)
                return
        self._max_timestamp_us = timestamp_us

        for b in range(self.NUM_BLOCKS):
            off = b * self.BLOCK_LEN
            flag = struct.unpack('<H', data[off:off + 2])[0]
            if flag != self.FLAG:
                continue
            azimuth_raw = struct.unpack('<H', data[off + 2:off + 4])[0]
            azimuth_deg = azimuth_raw / 100.0

            if self._prev_azimuth is not None and azimuth_deg < self._prev_azimuth - 300:
                if self._points:
                    typical = (sorted(self._recent_block_counts)[len(self._recent_block_counts) // 2]
                               if len(self._recent_block_counts) >= 4 else None)
                    if typical is not None and self._blocks_since_wrap > typical * 1.6:
                        rospy.logwarn_throttle(
                            2.0, "[Vlp16Receiver] 스캔 병합 의심(블록 %d개, 최근 평소 %d개) - 버림",
                            self._blocks_since_wrap, typical)
                    else:
                        self._recent_block_counts.append(self._blocks_since_wrap)
                        try:
                            self._scan_queue.put_nowait(self._points)
                        except queue.Full:
                            try:
                                self._scan_queue.get_nowait()
                            except queue.Empty:
                                pass
                            self._scan_queue.put_nowait(self._points)
                self._points = []
                self._blocks_since_wrap = 0
            self._prev_azimuth = azimuth_deg
            self._blocks_since_wrap += 1

            az_rad = math.radians(azimuth_deg)
            ch_off = off + 4
            for seq in range(2):
                firing_seq_idx = b * 2 + seq
                for ch in range(16):
                    coff = ch_off + (seq * 16 + ch) * 3
                    distance_raw = struct.unpack('<H', data[coff:coff + 2])[0]
                    reflectivity = data[coff + 2]
                    if distance_raw == 0:
                        continue
                    distance_m = distance_raw * 0.002
                    vert = VLP16_VERTICAL_ANGLES_RAD[ch]
                    x = distance_m * math.cos(vert) * math.cos(az_rad)
                    y = -distance_m * math.cos(vert) * math.sin(az_rad)
                    z = distance_m * math.sin(vert)
                    t_us = (timestamp_us + self.FIRING_SEQ_US * firing_seq_idx
                            + self.CHANNEL_US * ch)
                    self._points.append((x, y, z, float(reflectivity), t_us))


class CollisionReceiverUDP(_SourceFilteredReceiverMixin):
    """공식 repo CollisionData.py 구조체(CollisionDataPacket) 그대로 사용.
    objType==-1 은 ego 자기 자신 참고 엔트리라 항상 제외(2026-09-14 확인)."""

    def __init__(self, ip, port, callback, expected_src_ip=None):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((ip, port))
        self._callback = callback
        self._pkt_size = ctypes.sizeof(CollisionDataPacket)
        self._warned = False
        self._init_source_filter(expected_src_ip)
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not rospy.is_shutdown():
            raw, addr = self.sock.recvfrom(65535)
            if not self._accept(addr):
                continue
            parsed = self._parse(raw)
            if parsed is not None:
                self._callback(parsed)

    def _parse(self, raw):
        if not raw.startswith(b'#CollisionData$'):
            return None
        if len(raw) != self._pkt_size:
            if not self._warned:
                self._warned = True
                rospy.logwarn(
                    "[udp_bridge] CollisionData length %d != expected %d. "
                    "Not publishing.", len(raw), self._pkt_size)
            return None
        pkt = CollisionDataPacket.from_buffer_copy(raw)
        objs = []
        for e in pkt.data:
            if e.obj_type == -1:
                continue  # ego 자기 자신
            if e.obj_type == 0 and e.obj_id == 0 and e.pos_x == 0.0 and e.pos_y == 0.0:
                continue  # 안 채워진 빈 슬롯
            objs.append({
                'type': e.obj_type, 'id': e.obj_id,
                'pos': (e.pos_x, e.pos_y, e.pos_z),
                'offset': (e.global_offset_x, e.global_offset_y, e.global_offset_z),
            })
        return {'sec': pkt.sec, 'nsec': pkt.nsec, 'objects': objs}


class UdpBridge:
    def __init__(self):
        self._forward_speed_mps = 0.0
        self._yaw_rate_rad_s = 0.0

        dest_ip = rospy.get_param('~dest_ip', DEST_IP_DEFAULT)
        if not rospy.has_param('~dest_ip'):
            rospy.loginfo("[udp_bridge] dest_ip 파라미터 없음 - 팀 고정값(%s) 사용. "
                          "다른 IP 대역이면 rosrun/launch에서 "
                          "_dest_ip:=<시뮬 PC 주소> 로 덮어쓸 것.", dest_ip)
        self.ctrl = CtrlCmdUDP(dest_ip, CTRL_CMD_PORT)

        # 소스 IP 필터: 항상 켠다 (dest_ip 가 기본값이든 rosrun/launch에서 넘긴
        # 값이든 그 주소 기준). 같은 LAN 위 다른 MORAI 인스턴스가 같은 포트로
        # 쏘는 패킷 간섭(2026-09-22 "비틀비틀" 조향의 실제 원인)을 막기 위함.
        # 예외: 로컬 단일 PC(루프백)로 테스트할 때는 _dest_ip:=127.0.0.1 로
        # 넘기면 되고, 그러면 필터도 127.0.0.1 기준으로 자동으로 맞게 켜진다 -
        # 필터를 아예 끄고 싶은 경우에만 _disable_src_filter:=true 를 준다.
        src_filter_ip = None if rospy.get_param('~disable_src_filter', False) else dest_ip

        # 시작하자마자 중립(accel=0, brake=1, steer=0) 커맨드를 먼저 여러 번 쏜다.
        # MORAI는 External Control 진입 시 상태를 중립으로 리셋하지 않고 이전
        # 세션의 마지막 명령을 그대로 유지하는 것으로 확인됨 (2026-09-22).
        for _ in range(5):
            self.ctrl.send(accel=0.0, brake=1.0, front_steer_rad=0.0, cmd_type=1)
            rospy.sleep(0.05)
        rospy.loginfo("[udp_bridge] 시작 시 중립 명령 전송 완료.")

        # 2026-10-04 사용자 확인: 0.30 되감기를 빼니 파란(EKF) 박스가 시뮬 창 위치와 맞았다(0.30 일 땐 EKF 가 속도x0.27초 앞서
        # 외삽). 한 PC 환경 기준 - 두 PC(UDP/LAN)로 나눴을 때 GPS 지연이 실제로 생기면 다시 봐야 한다. 원래 값 0.30.
        self.gps_lag = rospy.Duration(rospy.get_param('~gps_lag_sec', 0.0))

        self.ego_pub = rospy.Publisher('/ego_status', EgoVehicleStatus, queue_size=1)
        # 진단: [도착 시각(알고리즘 PC), 패킷의 시뮬측 시각] (2026-10-03)
        self.simclock_ego_pub = rospy.Publisher('/sim_clock/ego', Float64MultiArray, queue_size=5)
        self.simclock_imu_pub = rospy.Publisher('/sim_clock/imu', Float64MultiArray, queue_size=5)
        self.gps_pub = rospy.Publisher('/gps', GPSMessage, queue_size=1)
        self.imu_pub = rospy.Publisher('/imu', Imu, queue_size=1)
        self.cam_pubs = {
            cam_id: rospy.Publisher(f'/camera{cam_id}/image_jpeg/compressed',
                                     CompressedImage, queue_size=1)
            for cam_id in CAMERA_PORTS
        }
        self.lidar_pub = rospy.Publisher('/lidar/points', PointCloud2, queue_size=1)
        self.collision_pub = rospy.Publisher('/CollisionData', CollisionData, queue_size=10)
        self.link_pub = rospy.Publisher('/ego_link_id', String, queue_size=1)

        rospy.Subscriber('/ctrl_cmd', CtrlCmd, self._on_ctrl_cmd)

        ego_port = int(rospy.get_param('~ego_info_port', EGO_INFO_RECV_PORT_DEFAULT))
        if ego_port != EGO_INFO_RECV_PORT_DEFAULT:
            rospy.logwarn("[udp_bridge] ego_info_port=%d (DIAGNOSTIC). "
                          "Competition build must use %d.",
                          ego_port, EGO_INFO_RECV_PORT_DEFAULT)
        diag_seq = rospy.get_param('~diag_seq', False)
        if diag_seq:
            rospy.logwarn("[udp_bridge] diag_seq=True - EgoInfo 패킷 순서역전/큰간격 "
                          "진단 로그를 2초마다 찍는다 (임시 진단용).")
        self.info_receiver = EgoInfoReceiverUDP(
            "0.0.0.0", ego_port, self._on_ego_info, expected_src_ip=src_filter_ip,
            diag_seq=diag_seq)
        self.gps_receiver = GpsReceiverUDP(
            "0.0.0.0", GPS_RECV_PORT, self._on_gps, expected_src_ip=src_filter_ip)
        self.imu_receiver = ImuReceiverUDP(
            "0.0.0.0", IMU_RECV_PORT, self._on_imu, expected_src_ip=src_filter_ip,
            diag_seq=diag_seq)
        self.cam_receivers = {
            cam_id: CameraReceiverUDP("0.0.0.0", port, self._make_camera_callback(cam_id),
                                       expected_src_ip=src_filter_ip)
            for cam_id, port in CAMERA_PORTS.items()
        }
        self.lidar_receiver = Vlp16ReceiverUDP(
            "0.0.0.0", LIDAR_RECV_PORT, self._on_lidar, expected_src_ip=src_filter_ip)
        self.collision_receiver = None
        if COLLISION_RECV_PORT:
            self.collision_receiver = CollisionReceiverUDP(
                "0.0.0.0", COLLISION_RECV_PORT, self._on_collision,
                expected_src_ip=src_filter_ip)

        rospy.loginfo("[udp_bridge] started (ego_info:%d gps:%d imu:%d cameras:%s lidar:%d "
                      "src_filter:%s)", ego_port, GPS_RECV_PORT, IMU_RECV_PORT,
                      CAMERA_PORTS, LIDAR_RECV_PORT, src_filter_ip or "off")

    def _on_collision(self, data):
        out = CollisionData()
        out.header.stamp = rospy.Time.now()
        out.header.frame_id = 'map'
        for o in data['objects']:
            os_ = ObjectStatus()
            os_.unique_id = o['id']
            os_.type = o['type']
            os_.position = Vector3(*o['pos'])
            out.collision_object.append(os_)
        if data['objects']:
            g = data['objects'][0]['offset']
            out.global_offset_x, out.global_offset_y, out.global_offset_z = g
            rospy.logwarn('[udp_bridge] COLLISION x%d at (%.2f, %.2f)',
                          len(data['objects']),
                          data['objects'][0]['pos'][0], data['objects'][0]['pos'][1])
        self.collision_pub.publish(out)

    def _on_ctrl_cmd(self, msg):
        deg = math.degrees(msg.front_steer)
        corrected_deg = STEER_SIGN * deg / STEER_RATIO_CORRECTION
        steer_rad = math.radians(corrected_deg)
        self.ctrl.send(
            accel=msg.accel, brake=msg.brake, front_steer_rad=steer_rad,
            gear=4, mode=2, cmd_type=int(msg.longlCmdType),
        )

    def _on_ego_info(self, data):
        # 진단(2026-10-03): 패킷에 실린 시뮬 쪽 시각과 도착 시각을 같이 내보낸다. 이 스탬프가 시뮬 시간을 따르는지
        # (터널에서 시뮬이 느려지면 도착 시각 대비 천천히 흐르는지) 보려는 것. 동작에는 영향 없음.
        self.simclock_ego_pub.publish(Float64MultiArray(data=[rospy.Time.now().to_sec(), data.get("sim_stamp", 0.0)]))
        out = EgoVehicleStatus()
        out.header.stamp = rospy.Time.now()
        out.position = Vector3(*data["pos"])
        out.velocity = Vector3(*data["vel"])
        out.heading = data["yaw_deg"]
        out.front_steer_angle = data["front_steer_deg"]
        self.ego_pub.publish(out)

        # vel 은 km/h 단위 (팀 localization_node.cpp 도 동일하게 /3.6 처리).
        vx, vy, _ = data["vel"]
        self._forward_speed_mps = math.hypot(vx, vy) / 3.6

        if data.get("link_id"):
            self.link_pub.publish(String(data=data["link_id"]))

    def _on_gps(self, lat, lon, alt):
        out = GPSMessage()
        out.header.stamp = rospy.Time.now() - self.gps_lag
        out.latitude = lat
        out.longitude = lon
        out.altitude = alt
        out.eastOffset = 0.0
        out.northOffset = 0.0
        out.status = 1
        self.gps_pub.publish(out)

    def _on_imu(self, data):
        # !!! 2026-09-22 버그 수정 !!! 예전엔 패킷 안의 sec/nsec(시뮬 PC 자기
        # 시스템 시계로 찍은 값)을 그대로 ROS 타임스탬프로 썼다. 로컬 1PC
        # 테스트에서는 시뮬/알고리즘이 같은 컴퓨터라 시계가 동일해서 문제가
        # 안 드러났는데, 실제로 시뮬/알고리즘 PC를 분리하면 두 시스템 시계가
        # NTP로 안 맞춰져 있어(게다가 미세하게 서로 다른 속도로 흐름 - 드리프트
        # 확인됨) IMU 타임스탬프가 GPS/EgoInfo(둘 다 rospy.Time.now() 기준)와
        # 3초 넘게 어긋난 채로 EKF에 들어갔다. EKF가 센서마다 시간 기준이
        # 제각각인 데이터를 받으면 정상적으로 융합될 수가 없고, 이게 헤딩
        # 지연/"비틀비틀"의 실제 원인으로 강하게 의심됨(diag_topic_lag.py 로
        # imu 지연이 -3335ms 로 측정, GPS/EgoInfo 는 rospy.Time.now() 기준이라
        # 문제 없었음). GPS/EgoInfo와 동일하게 "도착한 시각"(알고리즘 PC 자기
        # 시계) 기준으로 통일한다 - 시뮬 PC 시계를 믿지 않는다.
        self.simclock_imu_pub.publish(Float64MultiArray(
            data=[rospy.Time.now().to_sec(), data["secs"] + data["nsecs"] * 1e-9]))
        out = Imu()
        out.header.stamp = rospy.Time.now()
        qw, qx, qy, qz = data["quat_wxyz"]
        out.orientation = Quaternion(x=qx, y=qy, z=qz, w=qw)
        out.angular_velocity = Vector3(*data["angular_velocity"])
        out.linear_acceleration = Vector3(*data["linear_acceleration"])
        self.imu_pub.publish(out)
        self._yaw_rate_rad_s = data["angular_velocity"][2]

    def _make_camera_callback(self, cam_id):
        def _cb(jpeg_bytes):
            out = CompressedImage()
            out.header.stamp = rospy.Time.now()
            out.format = "jpeg"
            out.data = jpeg_bytes
            self.cam_pubs[cam_id].publish(out)
        return _cb

    def _on_lidar(self, points):
        header = Header()
        header.stamp = rospy.Time.now()
        header.frame_id = "lidar"

        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        arr = np.array(points, dtype=np.float64)
        xy = self._deskew_xy(arr[:, 0], arr[:, 1], arr[:, 4])
        out_arr = np.column_stack([xy, arr[:, 2], arr[:, 3]]).astype(np.float32)

        cloud = PointCloud2()
        cloud.header = header
        cloud.height = 1
        cloud.width = len(points)
        cloud.fields = fields
        cloud.is_bigendian = False
        cloud.point_step = 16
        cloud.row_step = cloud.point_step * len(points)
        cloud.is_dense = True
        cloud.data = out_arr.tobytes()
        self.lidar_pub.publish(cloud)

    def _deskew_xy(self, x, y, t_us):
        t_ref = t_us.max()
        dt = (t_ref - t_us) * 1e-6
        dtheta = self._yaw_rate_rad_s * dt
        dx = self._forward_speed_mps * dt
        cos_t, sin_t = np.cos(dtheta), np.sin(dtheta)
        x_shift = x - dx
        new_x = cos_t * x_shift + sin_t * y
        new_y = -sin_t * x_shift + cos_t * y
        return np.column_stack([new_x, new_y])


def main():
    rospy.init_node('udp_bridge')
    UdpBridge()
    rospy.spin()


if __name__ == '__main__':
    main()
