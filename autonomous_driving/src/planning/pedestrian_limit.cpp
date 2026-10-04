#include <ros/ros.h>

#include <nav_msgs/Path.h>
#include <nav_msgs/Odometry.h>
#include <std_msgs/Float64.h>
#include <morai_msgs/ObjectStatusList.h>

#include <vector>
#include <limits>

#include "planning/behavior_core.hpp"
#include "object_adapter.hpp"
#include "decision_core.hpp"


class PedestrianLimitNode
{
public:
    PedestrianLimitNode()
    {
        ros::NodeHandle nh;
        ros::NodeHandle pnh("~");

        pnh.param<double>(
            "pedestrian_lookahead",
            decision_params_.pedestrian_lookahead,
            40.0);

        pnh.param<double>(
            "car_half_width",
            decision_params_.car_half_width,
            0.95);

        pnh.param<double>(
            "safety_margin",
            decision_params_.safety_margin,
            0.5);

        pnh.param<double>(
            "lattice_timeout",
            lattice_timeout_,
            0.2);


        sub_local_path_ =
            nh.subscribe(
                "/local_path",
                1,
                &PedestrianLimitNode::localPathCb,
                this);

        sub_lattice_path_ =
            nh.subscribe(
                "/lattice_path",
                1,
                &PedestrianLimitNode::latticePathCb,
                this);

        sub_obj_ =
            nh.subscribe(
                "/Object_topic",
                1,
                &PedestrianLimitNode::objectCb,
                this);

        sub_odom_ =
            nh.subscribe(
                "/odom",
                1,
                &PedestrianLimitNode::odomCb,
                this);


        pub_limit_ =
            nh.advertise<std_msgs::Float64>(
                "/speed_limit/pedestrian",
                1);


        timer_ =
            nh.createTimer(
                ros::Duration(1.0 / 30.0),
                &PedestrianLimitNode::run,
                this);


        ROS_INFO("[pedestrian_limit] started");
    }


private:

    ros::Subscriber sub_local_path_;
    ros::Subscriber sub_lattice_path_;
    ros::Subscriber sub_obj_;
    ros::Subscriber sub_odom_;

    ros::Publisher pub_limit_;

    ros::Timer timer_;


    nav_msgs::Path local_path_;
    nav_msgs::Path lattice_path_;

    morai_msgs::ObjectStatusList objs_;
    nav_msgs::Odometry odom_;


    bool has_local_path_ = false;
    bool has_lattice_path_ = false;
    bool has_obj_ = false;
    bool has_odom_ = false;


    ros::Time lattice_rx_time_;

    double lattice_timeout_ = 0.2;

    planning::DecisionParams decision_params_;


    // ------------------------------------------------------
    // Callback
    // ------------------------------------------------------

    void localPathCb(
        const nav_msgs::Path::ConstPtr& msg)
    {
        local_path_ = *msg;
        has_local_path_ = true;
    }


    void latticePathCb(
        const nav_msgs::Path::ConstPtr& msg)
    {
        lattice_path_ = *msg;

        has_lattice_path_ = true;

        lattice_rx_time_ =
            ros::Time::now();
    }


    void objectCb(
        const morai_msgs::ObjectStatusList::ConstPtr& msg)
    {
        objs_ = *msg;
        has_obj_ = true;
    }


    void odomCb(
        const nav_msgs::Odometry::ConstPtr& msg)
    {
        odom_ = *msg;
        has_odom_ = true;
    }


    // ------------------------------------------------------
    // 실제 차량이 따라가는 path 선택
    // ------------------------------------------------------

    const nav_msgs::Path& selectPath() const
    {
        const bool lattice_fresh =
            has_lattice_path_ &&
            lattice_path_.poses.size() >= 2 &&
            (ros::Time::now() -
             lattice_rx_time_).toSec()
                <= lattice_timeout_;

        if (lattice_fresh)
            return lattice_path_;

        return local_path_;
    }


    // ------------------------------------------------------
    // nav_msgs::Path -> Decision path
    // ------------------------------------------------------

    std::vector<planning::PathPoint>
    convertPath(
        const nav_msgs::Path& path) const
    {
        std::vector<planning::PathPoint> result;

        result.reserve(
            path.poses.size());

        for (const auto& pose : path.poses)
        {
            planning::PathPoint p;

            p.x =
                pose.pose.position.x;

            p.y =
                pose.pose.position.y;

            result.push_back(p);
        }

        return result;
    }


    // ------------------------------------------------------
    // Main
    // ------------------------------------------------------

    void run(const ros::TimerEvent&)
    {
        std_msgs::Float64 out;

        // 기본 = 보행자 제한 없음
        out.data =
            behavior::kNoLimit;


        if (!has_local_path_ ||
            !has_obj_ ||
            !has_odom_)
        {
            pub_limit_.publish(out);
            return;
        }


        const nav_msgs::Path& src_path =
            selectPath();

        if (src_path.poses.size() < 2)
        {
            pub_limit_.publish(out);
            return;
        }


        const auto path =
            convertPath(src_path);


        const auto objects =
            planning::fromObjectStatusList(
                objs_,
                true);


        const double ego_x =
            odom_.pose.pose.position.x;

        const double ego_y =
            odom_.pose.pose.position.y;


        double closest_stop_s =
            std::numeric_limits<double>::infinity();

        int stop_object_id = -1;


        for (const auto& obj : objects)
        {
            // 보행자가 아니면 굳이 계산할 필요 없음
            if (obj.object_class !=
                planning::ObjectClass::Pedestrian)
            {
                continue;
            }


            const planning::PathRelation relation =
                planning::computePathRelation(
                    obj,
                    ego_x,
                    ego_y,
                    path,
                    decision_params_);


            const planning::DecisionAction action =
                planning::decideObject(
                    obj,
                    relation,
                    decision_params_);


            if (action !=
                planning::DecisionAction::Stop)
            {
                continue;
            }


            if (relation.s <
                closest_stop_s)
            {
                closest_stop_s =
                    relation.s;

                stop_object_id =
                    obj.id;
            }
        }


        // STOP 대상 보행자가 존재
        if (stop_object_id >= 0)
        {
            out.data = 0.0;

            ROS_WARN_THROTTLE(
                0.5,
                "[pedestrian_limit] STOP "
                "pedestrian id=%d s=%.2fm",
                stop_object_id,
                closest_stop_s);
        }


        pub_limit_.publish(out);
    }
};


int main(
    int argc,
    char** argv)
{
    ros::init(
        argc,
        argv,
        "pedestrian_limit");

    PedestrianLimitNode node;

    ros::spin();

    return 0;
}