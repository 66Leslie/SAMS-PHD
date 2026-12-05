#!/usr/bin/env bash
set -e

source /opt/ros/noetic/setup.bash

if [ -f /opt/sphd/devel/setup.bash ]; then
  source /opt/sphd/devel/setup.bash
fi

export SPHD_ROOT="${SPHD_ROOT:-/workspace/SPHD}"
export ROS_WORKSPACE="${ROS_WORKSPACE:-${SPHD_ROOT}/LLM_PHDmix/ros_ws}"
export ROS_HOME="${ROS_HOME:-/opt/sphd/ros_home}"

exec "$@"
