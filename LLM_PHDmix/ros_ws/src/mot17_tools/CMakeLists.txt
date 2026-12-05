cmake_minimum_required(VERSION 2.8.3)
project(mot17_tools)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  geometry_msgs
  sensor_msgs
  phd_msgs
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/bytetrack_ospa_eval.py
  scripts/filter_det_byteframe.py
  scripts/generate_multiclass_det_from_gt.py
  scripts/mode_entropy_monitor.py
  scripts/mot17_detection_frontend.py
  scripts/mot17_detection_frontend_multiclass.py
  scripts/mot17_publisher.py
  scripts/mot17_publisher_multiclass.py
  scripts/ocsort_ospa_eval.py
  scripts/prepare_seq_map.py
  scripts/posterior_adaptive_multimodel_controller.py
  scripts/sdd_to_mot.py
  scripts/sphd_baseline_yaml_sensitivity.py
  scripts/sphd_p2_exp6_runner.py
  scripts/synthetic_vlm_responder.py
  scripts/vlm_api_ping.py
  scripts/vlm_decision_replay.py
  scripts/vlm_multimodel_param_adapter.py
  scripts/vlm_mode_transition_adapter.py
  scripts/vlm_motion_model_selector.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
