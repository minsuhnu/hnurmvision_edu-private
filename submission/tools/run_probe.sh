#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source /opt/ros/humble/setup.bash
source simulation/install_interfaces/setup.bash
cmake -S submission/tools -B build/week2_probe -DCMAKE_BUILD_TYPE=Release
cmake --build build/week2_probe --target week2_io_probe -j2
export ROS_DOMAIN_ID=90
exec build/week2_probe/week2_io_probe
