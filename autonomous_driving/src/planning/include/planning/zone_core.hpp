// zone_core.hpp : 구간(zone)별 주행 제약 - 순수 로직 (ROS 비의존)
//
// 왜 구간이라는 개념이 필요한가
//   터널은 좌우가 통째로 뒤집힌 구간이다. 평소 코스에서 자차는 1차로를 달리고
//   왼쪽이 황색 중앙선, 오른쪽이 2차로라 회피는 오른쪽으로 간다. 터널은
//   편도 1차선이라 **오른쪽이 벽**이고, 중앙선을 넘는 것이 유일한 회피 방향이다
//   (터널 안에서만 허용되는 미션 규칙).
//
//   그런데 `lane_table` 의 right_ok=0 은 "옆 차로가 없다" 만 말하고 **경계의
//   물성**을 말하지 않는다. 코스의 75% 가 right_ok=0 이고 거기 대부분은 갓길이라
//   2m 쯤 비켜가도 된다. 그래서 road::kNudgeMax 로 표를 우회해 통과시킨다.
//   터널에서는 그 우회가 차를 벽으로 보낸다.
//
// 설계: docs/ 및 메모 tunnel-mission-design 참고
#pragma once
#include "planning/behavior_core.hpp"

namespace zone {

// 구간 판정 마진 [m].
//
// 터널 안은 GPS 음영이라 **종방향 위치 추정이 흘러간다.** 우리가 "터널 안" 이라고
// 믿는 자리가 실제로는 이만큼 밖일 수 있다. 그래서 판정 구간을 이만큼 넓혀 본다.
//
// ⚠️ 20m(드리프트 예산) + 5m(여유). **아직 실측 전의 자리값이다.**
//    `/ego_status` 속도를 적분하면 GPS 없이도 종방향 데드레커닝이 되므로(9109
//    채널도 속도는 정상) 실제 드리프트는 훨씬 작을 수 있다. 재고 나서 조일 것.
const double kZoneMargin = 25.0;

// 터널에서 왼쪽으로 나갈 수 있는 최대 오프셋 [m].
//
// 2.5m 인 이유: NPC 차량(폭 1.89m)을 비켜가려면
//   1.89/2 + CAR_HALF_WIDTH(0.95) + SAFE_MARGIN(0.5) = 2.40 m 가 필요하다.
// road::kNudgeMax(2.0) 로는 모자라고, 2.5m 면 여유 0.1m 다.
// 더 키우지 않는 이유: 2.4m 나가면 이미 대향 차로 3.5m 중 1.6m 를 쓴다.
const double kTunnelMaxLeft = 2.5;

// 터널 통과 속도 [m/s]. 10 km/h.
//
// 느릴수록 회피+복귀 기동 거리가 짧아져(10km/h 에서 21m, 22km/h 에서 32m)
// **출구 전 복귀**가 쉬워지고, 놀랐을 때 중단 거리도 짧다. 대가는 대향 차로
// 점유 시간이 길어지는 것인데, 필요 탐지거리가 105m -> 125m 로 19% 나빠질 뿐이라
// 감수한다. ⚠️ 8km/h 아래로 내리면 통과 시간이 급격히 늘어 137m 로 뛴다.
const double kTunnelSpeed = 10.0 / 3.6;

// 구간이 거는 제약. **제한만 한다** - 일반 구간에서는 아무것도 안 걸어
// 기존 동작이 그대로 남는다.
struct Rules {
  // 우측 오프셋 후보를 전면 금지한다(터널 벽). 게이트로 거르는 것으로는 못 막는다
  // - road::kNudgeMax 가 |offset| <= 2.0 을 표도 안 보고 통과시키기 때문이다.
  bool   forbid_right = false;

  // 좌측 "비켜가기" 상한 [m]. 0 이면 road::kNudgeMax 를 그대로 쓴다.
  double max_left_nudge = 0.0;

  // 이 구간의 속도 상한 [m/s]. behavior::kNoLimit 이면 제한 없음.
  double speed_limit = behavior::kNoLimit;
};

// tunnel_near : 판정 구간 안에 터널이 **하나라도** 있나 (LaneTable::spanAnyZone)
// tunnel_deep : 판정 구간이 **전부** 터널인가          (LaneTable::spanAllZone)
//
// 둘을 나누는 이유는 두 규칙의 안전한 방향이 반대이기 때문이다.
//
//   우측 금지 (any)  터널 밖에서 켜지면 -> 정적장애물 앞에서 정지. **회복 가능**
//                    터널 안에서 안 켜지면 -> 벽으로 간다. 치명적
//                    => 넓게 잡는다
//
//   중앙선 (all)     터널 밖에서 켜지면 -> 대향차와 정면. **회복 불가**
//                    터널 안에서 안 켜지면 -> 못 지나가고 선다. 회복 가능
//                    => 좁게 잡는다
//
// 같은 마진을 써도 any 는 구간보다 넓게, all 은 좁게 잡힌다. 마진 하나로 둘이
// 반대 방향으로 보수적이 되는 것이 이 설계의 요점이다.
inline Rules rulesFor(bool tunnel_near, bool tunnel_deep) {
  Rules r;

  // deep 이면 near 여야 한다(all 은 any 의 부분집합). 호출자가 두 질의에 다른
  // 마진을 쓰면 어긋날 수 있어 여기서 한 번 더 묶는다 - **좌측만 열리고 우측
  // 금지가 빠지는 조합이 가장 위험하다**(벽으로도 갈 수 있는 상태에서 중앙선을
  // 넘는다). 그 조합이 나올 수 없게 만든다.
  const bool near = tunnel_near || tunnel_deep;

  if (near) {
    r.forbid_right = true;
    r.speed_limit  = kTunnelSpeed;
  }
  if (tunnel_deep) {
    r.max_left_nudge = kTunnelMaxLeft;
  }
  return r;
}

// 이 오프셋이 구간 규칙상 허용되는가. road::isNudge 를 구간으로 감싼 것.
//
// 반환값이 false 면 후보를 아예 만들지 않는다(게이트로 거르는 것과 다르다).
inline bool offsetAllowedInZone(const Rules& r, double offset) {
  if (r.forbid_right && offset < 0.0) return false;
  return true;
}

}  // namespace zone
