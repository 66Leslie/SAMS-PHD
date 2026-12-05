#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

"${SCRIPT_DIR}/run_container.sh" bash "${ROS_WORKSPACE:-/workspace/SPHD/LLM_PHDmix/ros_ws}/../docker/noetic/build_ros_ws.sh"
