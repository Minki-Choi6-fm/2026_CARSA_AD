#pragma once
// object_core.hpp : Planning 공통 객체 표현 + 1차 객체 분류 (ROS 비의존)
//
// 역할
//   1) Perception에서 넘어온 객체를 Planning 내부의 하나의 형식으로 통일한다.
//   2) Perception semantic type(0/1/2)을 보존한다.
//   3) 정적 객체는 삭제하지 않고 STATIC_OBSTACLE / STATIC_STRUCTURE 로 분류한다.
//
// 여기서는 FOLLOW / AVOID / STOP 같은 행동 판단을 하지 않는다.
// 그 판단은 객체와 주행 경로의 관계(s, d, 충돌 여부)를 계산하는 Decision 계층의 몫이다.

#include <algorithm>
#include <cmath>
#include <string>

namespace planning {

// Perception -> Planning 인터페이스의 원래 type 규약을 그대로 보존한다.
//   0 : pedestrian
//   1 : NPC / vehicle
//   2 : static obstacle
// 그 외 값은 Unknown 으로 둔다.
enum class SemanticType {
  Unknown    = -1,
  Pedestrian = 0,
  Vehicle    = 1,
  Static     = 2,
};

// Planning 내부에서 사용하는 1차 객체 분류.
//
// 주의:
//   LeadVehicle, BlockingObstacle, CrossingPedestrian 같은 것은 여기에 넣지 않는다.
//   그런 역할은 현재 경로와의 상대관계를 알아야 결정할 수 있으므로 Decision 계층에서 정한다.
enum class ObjectClass {
  Unknown = 0,
  Pedestrian,
  Vehicle,
  StaticObstacle,   // 라바콘, 박스, 정지 물체 등 개별 회피 대상으로 볼 수 있는 정적물
  StaticStructure,  // 터널벽, 가드레일, 방음벽처럼 긴 구조물/경계 후보
};

// 1차 분류 파라미터.
// 기존 object_convert.py가 '삭제 임계값'으로 쓰던 값을 일단 '분류 임계값'으로 옮긴다.
// 추후 로그를 보고 ROS param 또는 별도 config로 빼면 된다.
struct ObjectClassifyParams {
  double max_static_length = 6.5;  // [m]
  double max_static_width  = 2.8;  // [m]
  double min_radius        = 0.3;  // [m] 크기 정보가 너무 작을 때 collision fallback
};

// Planning에서 공통으로 사용할 객체 표현.
// 모든 단위는 SI로 통일한다.
//   position : [m]
//   yaw      : [rad]
//   size     : [m]
//   velocity : [m/s]
struct PlanningObject {
  int id = -1;

  // Perception이 준 원래 의미와 Planning이 만든 1차 분류를 둘 다 보존한다.
  SemanticType semantic_type = SemanticType::Unknown;
  ObjectClass object_class   = ObjectClass::Unknown;

  // 진단/로그용. 예: "car", "person", "unknown", "mock_static"
  std::string name;

  // 전역 좌표(map/odom 정합 프레임)
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;

  // 객체의 전역 방향
  double yaw = 0.0;  // [rad]

  // 크기 규약: length = 주축 길이, width = 부축 길이
  double length = 0.0;
  double width  = 0.0;
  double height = 0.0;

  // 전역 속도 성분
  double vx = 0.0;  // [m/s]
  double vy = 0.0;  // [m/s]
  double vz = 0.0;  // [m/s]

  // 크기를 신뢰하기 어려울 때 쓸 외접원 반경 fallback.
  // lattice/ACC의 기존 최소값 0.3m 정책과 맞춘다.
  double radius = 0.3;  // [m]

  double speedMps() const {
    return std::hypot(vx, vy);
  }
};

inline SemanticType semanticTypeFromInt(int type) {
  switch (type) {
    case 0: return SemanticType::Pedestrian;
    case 1: return SemanticType::Vehicle;
    case 2: return SemanticType::Static;
    default: return SemanticType::Unknown;
  }
}

// ObjectStatus로 다시 내보내거나 진단할 때 필요하면 사용할 수 있다.
inline int semanticTypeToInt(SemanticType type) {
  return static_cast<int>(type);
}

// length/width 순서가 뒤집혀 들어오는 경우에도 '긴 변/짧은 변' 기준으로 안정적으로 분류한다.
inline ObjectClass classifyObject(SemanticType semantic_type,
                                  double length,
                                  double width,
                                  const ObjectClassifyParams& p = ObjectClassifyParams()) {
  if (semantic_type == SemanticType::Pedestrian)
    return ObjectClass::Pedestrian;

  if (semantic_type == SemanticType::Vehicle)
    return ObjectClass::Vehicle;

  if (semantic_type == SemanticType::Static) {
    const double long_side  = std::max(std::fabs(length), std::fabs(width));
    const double short_side = std::min(std::fabs(length), std::fabs(width));

    // 기존에는 이 조건이면 객체 자체를 버렸다.
    // 이제는 삭제하지 않고 구조물로 보존한다.
    if (long_side > p.max_static_length || short_side > p.max_static_width)
      return ObjectClass::StaticStructure;

    return ObjectClass::StaticObstacle;
  }

  return ObjectClass::Unknown;
}

// 기존 lattice/ACC의 radius 계산 정책을 한 곳으로 모은다.
inline double fallbackRadius(double length,
                             double width,
                             const ObjectClassifyParams& p = ObjectClassifyParams()) {
  const double r = 0.5 * std::max(std::fabs(length), std::fabs(width));
  return std::max(r, p.min_radius);
}

// PlanningObject의 분류와 fallback 크기를 한 번에 갱신한다.
inline void finalizeObject(PlanningObject& obj,
                           const ObjectClassifyParams& p = ObjectClassifyParams()) {
  obj.object_class = classifyObject(obj.semantic_type, obj.length, obj.width, p);
  obj.radius = fallbackRadius(obj.length, obj.width, p);
}

inline bool isStatic(const PlanningObject& obj) {
  return obj.semantic_type == SemanticType::Static;
}

inline bool isStructure(const PlanningObject& obj) {
  return obj.object_class == ObjectClass::StaticStructure;
}

inline bool isDynamic(const PlanningObject& obj) {
  return obj.object_class == ObjectClass::Vehicle ||
         obj.object_class == ObjectClass::Pedestrian;
}

}  // namespace planning