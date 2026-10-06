cmake_minimum_required(VERSION 2.8.3)
project(morai_msgs)


find_package(catkin REQUIRED COMPONENTS
  std_msgs
  geometry_msgs
  message_generation
)

 add_message_files(
   DIRECTORY msg
   FILES
   CtrlCmd.msg
   EgoVehicleStatus.msg
   EgoVehicleStatusExtended.msg
   GPSMessage.msg
   GhostMessage.msg
   ObjectStatusList.msg
   ObjectStatus.msg
   ObjectStatusExtended.msg
   ObjectStatusListExtended.msg
   TrafficLight.msg
   ERP42Info.msg
   GetTrafficLightStatus.msg
   SetTrafficLight.msg
   IntersectionControl.msg
   IntersectionStatus.msg
   CollisionData.msg
   MultiEgoSetting.msg
   IntscnTL.msg
   SensorPosControl.msg
   MoraiSimProcHandle.msg
   MoraiSimProcStatus.msg
   MoraiSrvResponse.msg
   ScenarioLoad.msg
   MoraiTLIndex.msg
   MoraiTLInfo.msg
   SaveSensorData.msg
   ReplayInfo.msg
   EventInfo.msg
   Lamps.msg
   VehicleSpec.msg
   VehicleSpecIndex.msg
   NpcGhostCmd.msg
   NpcGhostInfo.msg
   VehicleCollisionData.msg
   VehicleCollision.msg
   SyncModeAddObject.msg
   SyncModeInfo.msg
   WaitForTickResponse.msg
   SyncModeCmd.msg
   SyncModeRemoveObject.msg
   SyncModeCmdResponse.msg
   WaitForTick.msg
   MapSpec.msg
   MapSpecIndex.msg
   SyncModeCtrlCmd.msg
   SyncModeSetGear.msg
   SyncModeResultResponse.msg
   SyncModeScenarioLoad.msg
   RadarDetection.msg
   RadarDetections.msg
   PRStatus.msg
   PRCtrlCmd.msg
   PREvent.msg
   SkateboardCtrlCmd.msg
   SkateboardStatus.msg
   SkidSteer6wUGVCtrlCmd.msg
   SkidSteer6wUGVStatus.msg
   MultiPlayEventResponse.msg
   MultiPlayEventRequest.msg
   DillyCmdResponse.msg
   DillyCmd.msg
   WoowaDillyStatus.msg
   SVADC.msg
   FaultInjection_Controller.msg
   FaultInjection_Response.msg
   FaultInjection_Sensor.msg
   FaultInjection_Tire.msg
   FaultStatusInfo_Overall.msg
   FaultStatusInfo_Sensor.msg
   FaultStatusInfo_Vehicle.msg
   FaultStatusInfo.msg
   UGVServeSkidCtrlCmd.msg
   VelocityCmd.msg
   Obstacle.msg
   Obstacles.msg
   Transforms.msg
   GVDirectCmd.msg
   GVStateCmd.msg
   TOF.msg
   RobotOutput.msg
   WheelControl.msg
   RobotState.msg
   Conveyor.msg
   CMDConveyor.msg
   ExternalForce.msg
   GeoVector3Message.msg
   ShipState.msg
   ShipCtrlCmd.msg
   ManipulatorControl.msg
   # ---- autonomous_driving 팀 자체 인지 메시지 (2026-09-05 이관) ----
   # 원래 autonomous_driving/msg/ 에 있었다. MORAI 공식 메시지는 아니고 이 팀의
   # perception 파이프라인 내부 인터페이스지만, "우리 메시지끼리 모아둔다"는
   # 방침에 따라 여기로 옮겼다.
   Detection2D.msg          # camera_detection_node(YOLO) 2D 탐지 결과 하나
   Detection2DArray.msg     # camera_detection_node -> 카메라 융합 노드 인터페이스
   LidarCluster.msg         # lidar_node 클러스터링 결과 하나
   LidarClusterArray.msg    # lidar_node -> 카메라 융합 노드 인터페이스
   RecognizedObject.msg     # object_fusion_node 최종 결과 하나 (라이다+카메라 매칭)
   RecognizedObjectArray.msg
   PedestrianTrack.msg      # tracking_node -> Planning 전용 경량 보행자 트랙 하나 (2026-10-06)
   PedestrianTrackArray.msg
   # ---- 차선인지 파이프라인 (yeonsoo 브랜치에서 이식) ----
   # 원래 autonomous_driving/msg/ 에 있었다. 위와 같은 이유로 여기로 옮겨서 추가.
   LanePixels.msg           # lane_binarize -> lane_lines_publisher 픽셀 좌표 인터페이스
   LaneLine.msg             # 좌/우 차선 하나(3차 다항식 피팅 결과)
   LaneLineArray.msg        # lane_lines_publisher 최종 발행 (Planning 팀 스펙)
 )

 add_service_files(
   DIRECTORY srv
   FILES
   MoraiScenarioLoadSrv.srv
   MoraiSimProcSrv.srv
   MoraiTLInfoSrv.srv
   MoraiEventCmdSrv.srv
   MoraiVehicleSpecSrv.srv
   MoraiSyncModeCmdSrv.srv
   MoraiWaitForTickSrv.srv
   MoraiMapSpecSrv.srv
   MoraiSyncModeCtrlCmdSrv.srv
   MoraiSyncModeSetGearSrv.srv
   MoraiSyncModeSLSrv.srv
   PREventSrv.srv
   MoraiSyncModeAddObjectSrv.srv
   MoraiSyncModeRemoveObjectSrv.srv
   MultiPlayEventSrv.srv
   WoowaDillyEventCmdSrv.srv
   FaultInjectionCtrlSrv.srv
   FaultInjectionSensorSrv.srv
   FaultInjectionTireSrv.srv
 )

 generate_messages(
   DEPENDENCIES
   geometry_msgs
   std_msgs
 )

catkin_package(
  CATKIN_DEPENDS
  std_msgs
  geometry_msgs
  message_runtime
)
