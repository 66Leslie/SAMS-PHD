FROM osrf/ros:noetic-desktop-full

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash-completion \
    build-essential \
    git \
    less \
    libeigen3-dev \
    python3-catkin-tools \
    python3-matplotlib \
    python3-numpy \
    python3-opencv \
    python3-pil \
    python3-requests \
    python3-scipy \
    python3-yaml \
    ros-noetic-map-server \
    x11-apps \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /opt/sphd/build /opt/sphd/devel /opt/sphd/install /opt/sphd/logs /opt/sphd/ros_home \
    && chmod -R 0777 /opt/sphd

ENV SPHD_ROOT=/workspace/SPHD
ENV ROS_WORKSPACE=/workspace/SPHD/LLM_PHDmix/ros_ws
ENV CATKIN_BUILD_SPACE=/opt/sphd/build
ENV CATKIN_DEVEL_SPACE=/opt/sphd/devel
ENV CATKIN_INSTALL_SPACE=/opt/sphd/install
ENV CATKIN_LOG_SPACE=/opt/sphd/logs
ENV ROS_HOME=/opt/sphd/ros_home
ENV QT_X11_NO_MITSHM=1

COPY docker/noetic/entrypoint.sh /ros_entrypoint_sphd.sh
COPY docker/noetic/build_ros_ws.sh /usr/local/bin/build_ros_ws.sh

RUN chmod +x /ros_entrypoint_sphd.sh /usr/local/bin/build_ros_ws.sh

WORKDIR /workspace/SPHD/LLM_PHDmix

ENTRYPOINT ["/ros_entrypoint_sphd.sh"]
CMD ["bash"]
