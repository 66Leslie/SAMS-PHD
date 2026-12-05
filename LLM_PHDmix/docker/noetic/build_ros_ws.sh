#!/usr/bin/env bash
set -euo pipefail

source /opt/ros/noetic/setup.bash

SPHD_ROOT="${SPHD_ROOT:-/workspace/SPHD}"
ROS_WORKSPACE="${ROS_WORKSPACE:-${SPHD_ROOT}/LLM_PHDmix/ros_ws}"
BUILD_SPACE="${CATKIN_BUILD_SPACE:-/opt/sphd/build}"
DEVEL_SPACE="${CATKIN_DEVEL_SPACE:-/opt/sphd/devel}"
INSTALL_SPACE="${CATKIN_INSTALL_SPACE:-/opt/sphd/install}"
LOG_SPACE="${CATKIN_LOG_SPACE:-/opt/sphd/logs}"

if [ ! -d "${ROS_WORKSPACE}/src" ]; then
  echo "ROS workspace not found: ${ROS_WORKSPACE}" >&2
  exit 1
fi

mkdir -p "${BUILD_SPACE}" "${DEVEL_SPACE}" "${INSTALL_SPACE}" "${LOG_SPACE}" "${ROS_HOME:-/opt/sphd/ros_home}"

cd "${ROS_WORKSPACE}"

catkin config \
  --workspace "${ROS_WORKSPACE}" \
  --extend /opt/ros/noetic \
  --build-space "${BUILD_SPACE}" \
  --devel-space "${DEVEL_SPACE}" \
  --install-space "${INSTALL_SPACE}" \
  --log-space "${LOG_SPACE}" \
  --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo

catkin build \
  phd_msgs \
  maps \
  phd_sensor \
  phd_filter \
  mot17_tools
