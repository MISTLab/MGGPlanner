cmake_minimum_required(VERSION 3.8)
project(mgg_core)

# Default to Release.
#
# catkin took the build type from the workspace (the ROS 1 image runs
# "catkin config -DCMAKE_BUILD_TYPE=Release"); colcon has no equivalent, so a
# plain "colcon build" produces an unoptimised binary. That is not a small
# difference here: the planner is Eigen-heavy, and measured on the dynamic time
# warping inner loop of the direction penalty, -O0 costs 199 ns per cell
# against 4.8 ns with -O2, a factor of 41. An unoptimised planner misses its
# planning cycle by an order of magnitude.
#
# An explicit -DCMAKE_BUILD_TYPE still wins.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(Boost REQUIRED)  # Boost.Graph, header-only
find_package(mgg_kdtree REQUIRED)

# Deliberately no ROS dependency: that is what makes the core testable and
# deployable on its own. Grows as the algorithm moves across from
# planner_common.
add_library(${PROJECT_NAME}
  src/graph.cpp
  src/sensor_params.cpp
  src/graph_manager.cpp
  src/graph_merge.cpp
  src/params.cpp
  src/distance_transform.cpp
  src/ground_projection.cpp
  src/ground_layer.cpp
  src/plan_profile.cpp
  src/graph_expansion.cpp
  src/grid_graph.cpp
  src/local_route.cpp
  src/local_path.cpp
  src/local_planner.cpp
  src/aerial_local_planner.cpp
  src/flown_graph.cpp
  src/passed_views.cpp
  src/rolling_ground_search.cpp
  src/coverage_grid.cpp
  src/coverage_skeleton.cpp
  src/recent_track.cpp
  src/driven_poses.cpp
  src/gain.cpp
  src/trajectory.cpp
  src/path_selection.cpp
  src/path_smoother.cpp
  src/path_turns.cpp
  src/no_go_zones.cpp
  src/trail_route.cpp
  src/departure.cpp
  src/global_graph.cpp
  src/frontier_clusters.cpp
  src/tour_solver.cpp
  src/tour_costs.cpp
  src/tour_planner.cpp
  src/fleet_types.cpp
  src/fleet_auction.cpp
  src/fleet_claims.cpp
  src/fleet_coordinator.cpp
  src/random_sampler.cpp
  src/dirty_region.cpp
  src/certification_cache.cpp
  src/log.cpp)
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${Boost_INCLUDE_DIRS})
target_link_libraries(${PROJECT_NAME} Eigen3::Eigen mgg_kdtree::mgg_kdtree)

install(DIRECTORY include/ DESTINATION include)
install(TARGETS ${PROJECT_NAME} EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)

ament_export_targets(export_${PROJECT_NAME} HAS_LIBRARY_TARGET)
ament_export_dependencies(Eigen3 Boost mgg_kdtree)
ament_export_include_directories(include)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_local_path test/test_local_path.cpp)
  target_link_libraries(test_local_path ${PROJECT_NAME})
  ament_add_gtest(test_local_planner test/test_local_planner.cpp)
  target_link_libraries(test_local_planner ${PROJECT_NAME})
  target_compile_definitions(test_local_planner PRIVATE
    MGG_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/data")
  ament_add_gtest(test_coverage_skeleton test/test_coverage_skeleton.cpp)
  target_link_libraries(test_coverage_skeleton ${PROJECT_NAME})
  ament_add_gtest(test_coverage_grid test/test_coverage_grid.cpp)
  target_link_libraries(test_coverage_grid ${PROJECT_NAME})
  ament_add_gtest(test_rolling_ground_search test/test_rolling_ground_search.cpp)
  target_link_libraries(test_rolling_ground_search ${PROJECT_NAME})
  ament_add_gtest(test_recent_track test/test_recent_track.cpp)
  target_link_libraries(test_recent_track ${PROJECT_NAME})
  ament_add_gtest(test_driven_poses test/test_driven_poses.cpp)
  target_link_libraries(test_driven_poses ${PROJECT_NAME})

  ament_add_gtest(test_graph test/test_graph.cpp)
  target_link_libraries(test_graph ${PROJECT_NAME})
  ament_add_gtest(test_sensor_params test/test_sensor_params.cpp)
  target_link_libraries(test_sensor_params ${PROJECT_NAME})
  ament_add_gtest(test_graph_base test/test_graph_base.cpp)
  target_link_libraries(test_graph_base ${PROJECT_NAME})
  ament_add_gtest(test_graph_manager test/test_graph_manager.cpp)
  target_link_libraries(test_graph_manager ${PROJECT_NAME})
  ament_add_gtest(test_graph_merge test/test_graph_merge.cpp)
  target_link_libraries(test_graph_merge ${PROJECT_NAME})
  ament_add_gtest(test_params test/test_params.cpp)
  target_link_libraries(test_params ${PROJECT_NAME})
  ament_add_gtest(test_ground_layer test/test_ground_layer.cpp)
  target_link_libraries(test_ground_layer ${PROJECT_NAME})
  target_compile_definitions(test_ground_layer PRIVATE
    MGG_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/data")
  ament_add_gtest(test_ground_projection test/test_ground_projection.cpp)
  target_link_libraries(test_ground_projection ${PROJECT_NAME})
  ament_add_gtest(test_footprint_plane test/test_footprint_plane.cpp)
  target_link_libraries(test_footprint_plane ${PROJECT_NAME})
  target_compile_definitions(test_footprint_plane PRIVATE
    MGG_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/data")
  ament_add_gtest(test_clearance test/test_clearance.cpp)
  target_link_libraries(test_clearance ${PROJECT_NAME})
  ament_add_gtest(test_grid_graph test/test_grid_graph.cpp)
  target_link_libraries(test_grid_graph ${PROJECT_NAME})
  ament_add_gtest(test_gain test/test_gain.cpp)
  target_link_libraries(test_gain ${PROJECT_NAME})
  ament_add_gtest(test_trajectory test/test_trajectory.cpp)
  target_link_libraries(test_trajectory ${PROJECT_NAME})
  ament_add_gtest(test_path_selection test/test_path_selection.cpp)
  target_link_libraries(test_path_selection ${PROJECT_NAME})
  ament_add_gtest(test_path_smoother test/test_path_smoother.cpp)
  target_link_libraries(test_path_smoother ${PROJECT_NAME})
  ament_add_gtest(test_no_go_zones test/test_no_go_zones.cpp)
  target_link_libraries(test_no_go_zones ${PROJECT_NAME})
  ament_add_gtest(test_trail_route test/test_trail_route.cpp)
  target_link_libraries(test_trail_route ${PROJECT_NAME})
  ament_add_gtest(test_path_turns test/test_path_turns.cpp)
  target_link_libraries(test_path_turns ${PROJECT_NAME})
  ament_add_gtest(test_reverse_exit test/test_reverse_exit.cpp)
  target_link_libraries(test_reverse_exit ${PROJECT_NAME})
  ament_add_gtest(test_departure test/test_departure.cpp)
  target_link_libraries(test_departure ${PROJECT_NAME})
  ament_add_gtest(test_global_graph test/test_global_graph.cpp)
  target_link_libraries(test_global_graph ${PROJECT_NAME})
  ament_add_gtest(test_tour_params test/test_tour_params.cpp)
  target_link_libraries(test_tour_params ${PROJECT_NAME})
  ament_add_gtest(test_frontier_clusters test/test_frontier_clusters.cpp)
  target_link_libraries(test_frontier_clusters ${PROJECT_NAME})
  ament_add_gtest(test_tour_solver test/test_tour_solver.cpp)
  target_link_libraries(test_tour_solver ${PROJECT_NAME})
  ament_add_gtest(test_tour_costs test/test_tour_costs.cpp)
  target_link_libraries(test_tour_costs ${PROJECT_NAME})
  ament_add_gtest(test_tour_planner test/test_tour_planner.cpp)
  target_link_libraries(test_tour_planner ${PROJECT_NAME})
  ament_add_gtest(test_fleet_types test/test_fleet_types.cpp)
  target_link_libraries(test_fleet_types ${PROJECT_NAME})
  ament_add_gtest(test_fleet_auction test/test_fleet_auction.cpp)
  target_link_libraries(test_fleet_auction ${PROJECT_NAME})
  ament_add_gtest(test_fleet_claims test/test_fleet_claims.cpp)
  target_link_libraries(test_fleet_claims ${PROJECT_NAME})
  ament_add_gtest(test_fleet_coordinator test/test_fleet_coordinator.cpp)
  target_link_libraries(test_fleet_coordinator ${PROJECT_NAME})
  ament_add_gtest(test_dirty_region test/test_dirty_region.cpp)
  target_link_libraries(test_dirty_region ${PROJECT_NAME})
  ament_add_gtest(test_certification_cache test/test_certification_cache.cpp)
  target_link_libraries(test_certification_cache ${PROJECT_NAME})
  ament_add_gtest(test_flown_graph test/test_flown_graph.cpp)
  target_link_libraries(test_flown_graph ${PROJECT_NAME})
  ament_add_gtest(test_passed_views test/test_passed_views.cpp)
  target_link_libraries(test_passed_views ${PROJECT_NAME})
endif()

ament_package()
