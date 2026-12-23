"""Gazebo helipad scene + board landing-zone app in the loop, through ROS 2.

    ros2 launch launch/landing_sim.launch.py                    # Gazebo GUI + GCS window
    ros2 launch launch/landing_sim.launch.py gz_gui:=false      # Gazebo server only
    ros2 launch launch/landing_sim.launch.py board_ip:=192.168.1.2

Then on the board:  cd ~/lz_sim && make sim-gazebo
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = "/usr/bin/python3"   # the ROS Python (not a pyenv shim)
MODEL = "landing_test_quadrotor"


def generate_launch_description():
    board_ip = LaunchConfiguration("board_ip")
    gz_gui = LaunchConfiguration("gz_gui")
    display = LaunchConfiguration("display")
    world = os.path.join(PKG, "worlds", "landing_sim_ros.sdf")

    bridge = Node(
        package="ros_gz_bridge", executable="parameter_bridge", name="lz_gz_bridge", output="screen",
        arguments=[
            "/drone/down_camera/image@sensor_msgs/msg/Image[gz.msgs.Image",
            f"/model/{MODEL}/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry",
            f"/model/{MODEL}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
        ])

    return LaunchDescription([
        DeclareLaunchArgument("board_ip", default_value="192.168.1.2"),
        DeclareLaunchArgument("gz_gui", default_value="true"),
        DeclareLaunchArgument("video_port", default_value="5600", description="board UDP port for the camera video"),
        DeclareLaunchArgument("codec", default_value="jpeg",
                              description="video to the board: jpeg (board has no H.264 decoder) or h264"),
        DeclareLaunchArgument("display", default_value="true", description="GCS window"),
        DeclareLaunchArgument("snapshot_path", default_value="none"),
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH",
                               os.path.join(PKG, "models") + ":" + os.environ.get("GZ_SIM_RESOURCE_PATH", "")),
        # -r: run immediately
        ExecuteProcess(cmd=["gz", "sim", "-r", "-v", "2", world], output="screen", condition=IfCondition(gz_gui)),
        ExecuteProcess(cmd=["gz", "sim", "-r", "-s", "-v", "2", "--headless-rendering", world], output="screen",
                       condition=UnlessCondition(gz_gui)),
        bridge,
        ExecuteProcess(cmd=[PY, os.path.join(PKG, "scripts", "gazebo_ros_to_udp.py"), "--ros-args",
                            "-p", ["destination_ip:=", board_ip],
                            "-p", ["codec:=", LaunchConfiguration("codec")],
                            "-p", ["destination_port:=", LaunchConfiguration("video_port")]], output="screen"),
        ExecuteProcess(cmd=[PY, os.path.join(PKG, "scripts", "lz_sim_autopilot.py"), "--ros-args",
                            "-p", ["board_ip:=", board_ip],
                            "-p", ["display:=", display],
                            "-p", ["snapshot_path:=", LaunchConfiguration("snapshot_path")]],
                       output="screen"),
    ])
