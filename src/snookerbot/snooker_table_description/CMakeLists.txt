cmake_minimum_required(VERSION 3.8)
project(snooker_table_description)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config urdf usd meshes DESTINATION share/${PROJECT_NAME})

ament_package()
