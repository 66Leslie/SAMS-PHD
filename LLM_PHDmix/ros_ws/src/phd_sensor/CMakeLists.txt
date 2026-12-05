cmake_minimum_required(VERSION 2.8.3)
project(phd_sensor)

# set default build type
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

set(CMAKE_CXX_FLAGS "-std=c++11 ${CMAKE_CXX_FLAGS}")

find_package(catkin REQUIRED COMPONENTS geometry_msgs nav_msgs
                    roscpp tf phd_msgs)
find_package(Eigen3 REQUIRED)
find_package(Boost REQUIRED)

catkin_package(
  INCLUDE_DIRS include
  LIBRARIES
  CATKIN_DEPENDS geometry_msgs nav_msgs roscpp tf phd_msgs
  DEPENDS EIGEN3
)

include_directories(
  include 
  ${Boost_INCLUDE_DIR} 
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
)
