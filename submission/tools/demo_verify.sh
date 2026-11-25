#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source simulation/install_interfaces/setup.bash
export ROS_DOMAIN_ID=89
exec > >(tee submission/evidence/demo_ros_terminal.log) 2>&1
printf 'WEEK 2 IO | REAL SIMULATION | allow_fire=false\n'
printf 'Open -> Read (keyboard) -> Write (STOP) -> Close\n'
pwd
git branch --show-current
while [[ ! -f /tmp/week2_demo_ready ]]; do sleep 1; done
printf '\n[1/4 OPEN] $ ros2 node list\n'
ros2 node list
printf '\n$ ros2 topic list (IO topics)\n'
ros2 topic list | rg 'image_raw|vision_receive_data|vision_send_data'
printf '\n[2/4 READ] Live camera + keyboard gimbal motion\n'
printf 'Simulator: F5 disables auto-aim; arrows move gimbal. No Space.\n'
sleep 15
printf '\n[3/4 WRITE] $ ros2 topic echo /vision_send_data --once\n'
timeout 15 ros2 topic echo /vision_send_data --once
printf 'Expected: target_state=0, target_distance=0, frame=gimbal_link\n'
sleep 8
printf '\n[4/4 CLOSE] Press q in camera; independent subscriber verifies STOP + silence\n'
/usr/bin/python3 submission/tools/check_close.py q submission/evidence/close_q.json
printf '\n$ ros2 node list (training_io should be absent)\n'
ros2 node list
printf '\nPASS: final STOP; no messages after exit; publisher count=0.\n'
printf 'See training terminal: IO closed / Training-exit=0\n'
touch /tmp/week2_demo_verified
