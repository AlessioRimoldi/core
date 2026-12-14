cmake_minimum_required(VERSION 3.8)
project(snooker_perception)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

# Install the Python package into the ament prefix so it's importable after `source install/setup.bash`.
ament_python_install_package(snooker_perception)

install(DIRECTORY config DESTINATION share/${PROJECT_NAME})

ament_package()
