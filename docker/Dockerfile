FROM osrf/ros:jazzy-desktop-full-noble

# Python + rendering dependencies
RUN apt-get update && apt-get install -y \
    libgl1 libgl1-mesa-dri libglew-dev libglfw3-dev \
    python3-venv \
    python3-pip \
    git \
    jq \
    && rm -rf /var/lib/apt/lists/*

# Python virtual environment
WORKDIR /ros2_ws/core
COPY --from=ghcr.io/prefix-dev/pixi:latest /usr/local/bin/pixi /usr/local/bin/pixi
COPY pyproject.toml pixi.lock ./
COPY scripts/* scripts/
RUN pixi install --all --frozen && pixi run fetch-robot-descriptions

# ros2_control framework
RUN apt-get update && apt-get install -y \
    ros-jazzy-ros2-control \
    ros-jazzy-ros2-controllers \
    ros-jazzy-controller-manager \
    ros-jazzy-hardware-interface \
    ros-jazzy-joint-state-broadcaster \
    ros-jazzy-joint-trajectory-controller \
    ros-jazzy-ros2-control-cmake \
    ros-jazzy-ur-robot-driver \
    && rm -rf /var/lib/apt/lists/*

# ros2_control mujoco binding, caveat: main tracks the latest ROS release, it will break in th future.
RUN mkdir -p /ros2_ws/core/thirdparty && \
    cd /ros2_ws/core/thirdparty && \
    git clone https://github.com/ros-controls/mujoco_ros2_control.git -b main && \
    git clone https://github.com/pal-robotics/mujoco_vendor.git -b master && \
    cd /ros2_ws && \
    . /opt/ros/jazzy/setup.sh && \
    colcon build --symlink-install --packages-up-to mujoco_ros2_control

# Utils
RUN apt-get update && apt-get install -y \
    iputils-ping \
    redis-tools \
    libabsl-dev \
    ros-jazzy-foxglove-bridge \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /ros2_ws/core

# Setup bashrc for interactive shells
RUN echo 'source /opt/ros/jazzy/setup.bash' >> /root/.bashrc && \
    echo '[ -f /ros2_ws/install/setup.bash ] && source /ros2_ws/install/setup.bash' >> /root/.bashrc && \
    sed -i 's/#force_color_prompt=yes/force_color_prompt=yes/' /root/.bashrc

COPY ./docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT [ "/entrypoint.sh" ]
CMD ["bash"]
