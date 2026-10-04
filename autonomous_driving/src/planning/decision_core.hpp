#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "object_core.hpp"
#include "planning/acc_core.hpp"

namespace planning {

// ============================================================
// Planning 행동 판단 결과
// ============================================================

enum class DecisionAction
{
    Ignore = 0,

    // 선행 차량 추종
    Follow,

    // 정적 장애물 회피
    Avoid,

    // 보행자 등으로 인한 정지
    Stop,

    // 터널벽 / 가드레일 등
    // 행동 trigger가 아니라 경로 제약조건으로 사용
    Boundary
};


// ============================================================
// 경로 표현
// ROS와 분리하기 위해 x, y만 사용
// ============================================================

struct PathPoint
{
    double x = 0.0;
    double y = 0.0;
};


// 객체를 path에 투영한 결과
struct PathRelation
{
    bool valid = false;

    // ego 기준 종방향 거리
    // + : 전방
    // - : 후방
    double s = 0.0;

    // path 기준 횡방향 거리
    // + : 왼쪽
    // - : 오른쪽
    double d = 0.0;

    // 투영 위치의 path 방향 [rad]
    double path_yaw = 0.0;

    // 객체가 주행 corridor 안에 있는가
    bool in_corridor = false;
};


// ============================================================
// Decision 파라미터
// ============================================================

struct DecisionParams
{
    // IONIQ 5 폭 1.892 / 2
    double car_half_width = 0.95;

    // 기존 lattice와 동일
    double safety_margin = 0.5;

    // 판단 거리
    // 일단 초기값이며 이후 ROS param으로 이동 예정
    double vehicle_lookahead = 60.0;      // [m]
    double static_lookahead = 60.0;       // [m]
    double pedestrian_lookahead = 40.0;   // [m]
    double structure_lookahead = 60.0;    // [m]

    // ego 뒤쪽 작은 오차 허용
    double rear_tolerance = 2.0;           // [m]
};


// ============================================================
// 내부 Projection 결과
// ============================================================

struct ProjectionResult
{
    bool valid = false;

    // path 시작점부터 투영점까지 거리
    double s = 0.0;

    // signed lateral distance
    double d = 0.0;

    double path_yaw = 0.0;

    double distance = std::numeric_limits<double>::infinity();
};


// ============================================================
// 점 하나를 polyline path에 투영
// ============================================================

inline ProjectionResult projectToPath(
    double px,
    double py,
    const std::vector<PathPoint>& path)
{
    ProjectionResult best;

    if (path.size() < 2)
        return best;

    double cumulative_s = 0.0;

    for (std::size_t i = 0; i + 1 < path.size(); ++i)
    {
        const double ax = path[i].x;
        const double ay = path[i].y;

        const double bx = path[i + 1].x;
        const double by = path[i + 1].y;

        const double vx = bx - ax;
        const double vy = by - ay;

        const double seg_len_sq =
            vx * vx + vy * vy;

        if (seg_len_sq < 1e-12)
            continue;

        const double seg_len =
            std::sqrt(seg_len_sq);

        // 선분 위 projection parameter
        double t =
            ((px - ax) * vx +
             (py - ay) * vy) /
            seg_len_sq;

        t = std::max(
            0.0,
            std::min(1.0, t));

        const double qx =
            ax + t * vx;

        const double qy =
            ay + t * vy;

        const double dx =
            px - qx;

        const double dy =
            py - qy;

        const double dist =
            std::hypot(dx, dy);

        if (dist < best.distance)
        {
            best.valid = true;
            best.distance = dist;

            best.s =
                cumulative_s +
                t * seg_len;

            // cross(path_direction, object_vector)
            // + : path 왼쪽
            // - : path 오른쪽
            best.d =
                (vx * dy - vy * dx) /
                seg_len;

            best.path_yaw =
                std::atan2(vy, vx);
        }

        cumulative_s += seg_len;
    }

    return best;
}


// ============================================================
// 객체와 경로 관계 계산
//
// ego와 object를 모두 path에 projection한 뒤
//
// object_s - ego_s
//
// 로 실제 ego 기준 종방향 거리를 구한다.
// ============================================================

inline PathRelation computePathRelation(
    const PlanningObject& obj,
    double ego_x,
    double ego_y,
    const std::vector<PathPoint>& path,
    const DecisionParams& params = DecisionParams())
{
    PathRelation relation;

    const ProjectionResult ego_proj =
        projectToPath(
            ego_x,
            ego_y,
            path);

    const ProjectionResult obj_proj =
        projectToPath(
            obj.x,
            obj.y,
            path);

    if (!ego_proj.valid ||
        !obj_proj.valid)
    {
        return relation;
    }

    relation.valid = true;

    // ego 기준 종방향 거리
    relation.s =
        obj_proj.s -
        ego_proj.s;

    relation.d =
        obj_proj.d;

    relation.path_yaw =
        obj_proj.path_yaw;


    // 객체의 path 횡방향 반폭
    const double object_half_width =
        acc::lateralHalfExtent(
            obj.length,
            obj.width,
            obj.yaw - obj_proj.path_yaw);


    // 차량 footprint + margin + 객체 footprint
    const double corridor_limit =
        params.car_half_width +
        params.safety_margin +
        object_half_width;


    relation.in_corridor =
        std::fabs(relation.d)
        <= corridor_limit;


    return relation;
}


// ============================================================
// 객체 하나에 대한 Planning 행동 판단
// ============================================================

inline DecisionAction decideObject(
    const PlanningObject& obj,
    const PathRelation& relation,
    const DecisionParams& params = DecisionParams())
{
    if (!relation.valid)
        return DecisionAction::Ignore;


    // 너무 뒤에 있는 객체는 무시
    if (relation.s < -params.rear_tolerance)
        return DecisionAction::Ignore;


    // --------------------------------------------------------
    // Vehicle
    // --------------------------------------------------------

    if (obj.object_class ==
        ObjectClass::Vehicle)
    {
        if (relation.s <=
                params.vehicle_lookahead &&
            relation.in_corridor)
        {
            return DecisionAction::Follow;
        }

        return DecisionAction::Ignore;
    }


    // --------------------------------------------------------
    // Pedestrian
    // --------------------------------------------------------

    if (obj.object_class ==
        ObjectClass::Pedestrian)
    {
        if (relation.s <=
                params.pedestrian_lookahead &&
            relation.in_corridor)
        {
            return DecisionAction::Stop;
        }

        return DecisionAction::Ignore;
    }


    // --------------------------------------------------------
    // 일반 정적 장애물
    // --------------------------------------------------------

    if (obj.object_class ==
        ObjectClass::StaticObstacle)
    {
        if (relation.s <=
                params.static_lookahead &&
            relation.in_corridor)
        {
            return DecisionAction::Avoid;
        }

        return DecisionAction::Ignore;
    }


    // --------------------------------------------------------
    // 터널벽 / 가드레일 등
    // --------------------------------------------------------

    if (obj.object_class ==
        ObjectClass::StaticStructure)
    {
        if (relation.s <=
            params.structure_lookahead)
        {
            return DecisionAction::Boundary;
        }

        return DecisionAction::Ignore;
    }


    return DecisionAction::Ignore;
}


// ============================================================
// 디버깅용 문자열
// ============================================================

inline const char* decisionActionName(
    DecisionAction action)
{
    switch (action)
    {
        case DecisionAction::Ignore:
            return "IGNORE";

        case DecisionAction::Follow:
            return "FOLLOW";

        case DecisionAction::Avoid:
            return "AVOID";

        case DecisionAction::Stop:
            return "STOP";

        case DecisionAction::Boundary:
            return "BOUNDARY";
    }

    return "UNKNOWN";
}

} // namespace planning