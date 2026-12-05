#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLM_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SPHD_ROOT="$(cd "${LLM_ROOT}/.." && pwd)"
HOST_UID="${SUDO_UID:-$(id -u)}"
HOST_GID="${SUDO_GID:-$(id -g)}"

DOCKER_TTY_ARGS=( )
if [ -t 0 ] && [ -t 1 ]; then
  DOCKER_TTY_ARGS=(-it)
fi

DOCKER_NAME_ARGS=( )
if [ -n "${SPHD_CONTAINER_NAME:-}" ]; then
  DOCKER_NAME_ARGS=(--name "${SPHD_CONTAINER_NAME}")
fi

DOCKER_EXTRA_ENV_ARGS=( )
if [ -n "${DASHSCOPE_API_KEY:-}" ]; then
  DOCKER_EXTRA_ENV_ARGS+=(-e DASHSCOPE_API_KEY)
fi

# Optionally expose an external CV workspace read-only.  The factory-video
# tracking demo uses this to replay the original video and ByteTrack labels
# without copying generated artifacts into the SPHD repository.
DOCKER_EXTRA_VOLUME_ARGS=( )
if [ -n "${SPHD_CV_ROOT:-}" ]; then
  if [ ! -d "${SPHD_CV_ROOT}" ]; then
    echo "SPHD_CV_ROOT is not a directory: ${SPHD_CV_ROOT}" >&2
    exit 1
  fi
  DOCKER_EXTRA_VOLUME_ARGS=(-v "${SPHD_CV_ROOT}:/workspace/cv:ro")
fi

docker run --rm "${DOCKER_TTY_ARGS[@]}" \
  "${DOCKER_NAME_ARGS[@]}" \
  "${DOCKER_EXTRA_ENV_ARGS[@]}" \
  "${DOCKER_EXTRA_VOLUME_ARGS[@]}" \
  --network host \
  -u "${HOST_UID}:${HOST_GID}" \
  -e DISPLAY="${DISPLAY:-:0}" \
  -e HOME="/tmp" \
  -e XDG_CONFIG_HOME="/tmp/.config" \
  -e ROS_MASTER_URI="${ROS_MASTER_URI:-http://127.0.0.1:11311}" \
  -e ROS_IP="127.0.0.1" \
  -e QT_X11_NO_MITSHM="1" \
  -e DISABLE_ROS1_EOL_WARNINGS="1" \
  -e SPHD_ROOT="/workspace/SPHD" \
  -v "${SPHD_ROOT}:/workspace/SPHD" \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v sphd_ros_build:/opt/sphd/build \
  -v sphd_ros_devel:/opt/sphd/devel \
  -v sphd_ros_install:/opt/sphd/install \
  -v sphd_ros_logs:/opt/sphd/logs \
  -v sphd_ros_home:/opt/sphd/ros_home \
  sphd:noetic \
  "$@"
