cmake_minimum_required(VERSION 2.8.3)
project(maps)

find_package(catkin REQUIRED)
catkin_package()

install(DIRECTORY empty_40x22_5 empty_40x30
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
