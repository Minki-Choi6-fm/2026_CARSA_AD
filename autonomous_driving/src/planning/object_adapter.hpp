#pragma once

#include <cmath>
#include <vector>

#include <morai_msgs/ObjectStatus.h>
#include <morai_msgs/ObjectStatusList.h>

#include "object_core.hpp"


namespace planning {

constexpr double KMH_TO_MPS = 1.0 / 3.6;
constexpr double DEG_TO_RAD = 3.14159265358979323846 / 180.0;


// MORAI ObjectStatus 하나를 PlanningObject로 변환
inline PlanningObject fromMoraiObject(
    const morai_msgs::ObjectStatus& src,
    SemanticType semantic_type,
    const ObjectClassifyParams& params = ObjectClassifyParams())
{
    PlanningObject obj;

    obj.id = src.unique_id;

    obj.semantic_type = semantic_type;

    obj.name = src.name;

    // Position [m]
    obj.x = src.position.x;
    obj.y = src.position.y;
    obj.z = src.position.z;

    // MORAI heading [deg] -> Planning yaw [rad]
    obj.yaw = src.heading * DEG_TO_RAD;

    // size 규약
    // x = length
    // y = width
    // z = height
    obj.length = src.size.x;
    obj.width  = src.size.y;
    obj.height = src.size.z;

    // /Object_topic velocity [km/h] -> Planning [m/s]
    obj.vx = src.velocity.x * KMH_TO_MPS;
    obj.vy = src.velocity.y * KMH_TO_MPS;
    obj.vz = src.velocity.z * KMH_TO_MPS;

    // StaticObstacle / StaticStructure 등의 분류 수행
    finalizeObject(obj, params);

    return obj;
}


// ObjectStatusList 전체를 PlanningObject 배열로 변환
inline std::vector<PlanningObject> fromObjectStatusList(
    const morai_msgs::ObjectStatusList& msg,
    bool include_pedestrian = true,
    const ObjectClassifyParams& params = ObjectClassifyParams())
{
    std::vector<PlanningObject> result;

    result.reserve(
        msg.npc_list.size() +
        msg.obstacle_list.size() +
        (include_pedestrian ? msg.pedestrian_list.size() : 0)
    );


    // 차량
    for (const auto& src : msg.npc_list)
    {
        result.push_back(
            fromMoraiObject(
                src,
                SemanticType::Vehicle,
                params
            )
        );
    }


    // 정적 객체
    for (const auto& src : msg.obstacle_list)
    {
        result.push_back(
            fromMoraiObject(
                src,
                SemanticType::Static,
                params
            )
        );
    }


    // 보행자
    if (include_pedestrian)
    {
        for (const auto& src : msg.pedestrian_list)
        {
            result.push_back(
                fromMoraiObject(
                    src,
                    SemanticType::Pedestrian,
                    params
                )
            );
        }
    }


    return result;
}

}  // namespace planning