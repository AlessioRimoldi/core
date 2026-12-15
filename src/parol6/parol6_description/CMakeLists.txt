cmake_minimum_required(VERSION 3.8)
project(parol6_description)

find_package(ament_cmake REQUIRED)

# Upstream model fetched by `pixi run fetch-robot-descriptions` (pinned rev in scripts/)
set(PAROL6_UPSTREAM_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../thirdparty/robot_descriptions/parol6/urdf/parol6_description"
    CACHE PATH "Path to the upstream Source-Robotics parol6_description")
get_filename_component(PAROL6_UPSTREAM_DIR "${PAROL6_UPSTREAM_DIR}" ABSOLUTE)

if(NOT EXISTS "${PAROL6_UPSTREAM_DIR}/meshes")
  message(FATAL_ERROR "Upstream PAROL6 model not found at ${PAROL6_UPSTREAM_DIR}.\n"
                      "Run: pixi run fetch-robot-descriptions")
endif()

# Our own config (gains, rl_config)
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})

# Upstream model: URDFs and meshes side by side so relative mesh paths keep working
file(GLOB PAROL6_URDFS "${PAROL6_UPSTREAM_DIR}/*.urdf")
install(FILES ${PAROL6_URDFS} DESTINATION share/${PROJECT_NAME})
install(DIRECTORY "${PAROL6_UPSTREAM_DIR}/meshes" DESTINATION share/${PROJECT_NAME})
install(
  FILES "${PAROL6_UPSTREAM_DIR}/LICENSE"
  DESTINATION share/${PROJECT_NAME}
  RENAME LICENSE.upstream)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
