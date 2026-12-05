#ifndef PHD_FILTER_HPP
#define PHD_FILTER_HPP

#include <algorithm>  // max, shuffle
#include <chrono>
#include <cmath>     // hypot, isnan, etc.
#include <cstdint>
#include <iomanip>
#include <memory>			// shared_ptr
#include <string>
#include <vector>
#include <bits/stdc++.h> 
#include <fstream>

#include <boost/scoped_ptr.hpp>

#include <ros/ros.h>
#include <ros/console.h>
#include <xmlrpcpp/XmlRpcValue.h>
#include <std_msgs/Int32.h>
#include <std_msgs/String.h>
#include <tf/transform_datatypes.h>
#include <visualization_msgs/Marker.h>

#include "phd_msgs/ParticleArray.h"
#include "phd_msgs/TargetArray.h"
#include "phd_msgs/MotionParams.h"
#include "phd_msgs/SetModeTransition.h"
#include "phd_msgs/SetModeMotionParams.h"
#include "phd_msgs/SetMotionParams.h"
#include "phd_msgs/SetMotionModel.h"
#include "geometry_msgs/Point.h"
#include "geometry_msgs/PointStamped.h"
#include <phd_sensor/sensor_sim.hpp>

#include <motion_model/motion_predictor.hpp>

#include <grid_map/grid_map.hpp>

#include "resampler.hpp"
#include "OSPA.hpp"

// Data structure for OSPA calculation
class Pos2d{

public:
  
  Pos2d(double x, double y): x_(x), y_(y){}
  ~Pos2d(){}

  double operator-(const Pos2d& other){
    double dx = x_ - other.x_;
    double dy = y_ - other.y_;
    return sqrt(dx*dx + dy*dy);
  }
  
private:

  double x_;
  double y_;

};

namespace phd {


template <class Measurement, class MeasurementSet>
class PHDFilter {
public:
  struct Params {
    int resample_method;      // Method of resampling
                              // 0 = standard
                              // 1 = low variance
    int resample_every_n;     // resample every n steps
    int num_particles_max;    // Maximum number of particles in the filter
    int num_particles_birth;  // Number of birth particles per time step
    int num_particles_birth_per_measurement;
    std::map<std::string, int> num_particles_birth_per_measurement_by_type;
    double frac_birth_measurement;
    double num_targets;       // initial number of targets per type
    double origin_x;          // x value of map origin
    double width;             // width of environment
    double origin_y;          // y value of map origin
    double height;            // height of environment
    double grid_res;          // resolution of particle grid
    double max_value;         // value to saturate PHD particle weight
    std::string map_frame;    // map frame
    double dt;                // duration of prediction time step
    bool defer_predict_until_first_measurement; // if true, don't predict before first measurement update
    bool measurement_driven_predict; // if true, run predict synchronously in measurement callback
    double measurement_dt;    // nominal time per measurement frame; <=0 means use stamp delta
    int measurement_predict_max_steps; // clamp to avoid extreme predict bursts on timing spikes
    bool rebuild_predictor_on_first_measurement; // normalize startup path across baseline/VLM runs
    bool telemetry_enabled;   // publish online adaptation telemetry as JSON
    double telemetry_support_threshold; // explained-ratio threshold for non-clutter-like measurements
    std::string ospa_filename;// path to save ospa.txt
      double ospa_cutoff;      // OSPA cutoff (c)
      double ospa_order;       // OSPA order (p)
      double ospa_peak_threshold; // local-maximum acceptance threshold
      int rng_seed;            // deterministic RNG seed (0 = legacy default)
      std::string timing_filename; // optional CSV path for per-frame runtime profiling
	  };

  struct InternalEvent {
    int index = -1;
    uint32_t frame = 0;
    std::string type;
    bool has_model = false;
    int model_id = -1;
    bool has_params = false;
    phd_msgs::MotionParams params;
  };

  struct TypeTelemetry {
    int particle_count = 0;
    double total_weight = 0.0;
    std::map<int, int> mode_particle_count;
    std::map<int, double> mode_weight;
  };

  struct ParticleTelemetrySnapshot {
    int particle_count = 0;
    double total_weight = 0.0;
    std::map<std::string, TypeTelemetry> by_type;
  };

  struct IntervalTelemetry {
    uint32_t frame = 0;
    int predict_steps = 0;
    std::map<std::string, int> predict_removed_count_by_type;
    std::map<std::string, double> predict_removed_weight_by_type;
    std::map<std::string, int> prior_birth_count_by_type;
    std::map<std::string, double> prior_birth_weight_by_type;
    std::map<std::string, int> measurement_count_by_type;
    std::map<std::string, int> measurement_supported_count_by_type;
    std::map<std::string, int> measurement_clutter_like_count_by_type;
    std::map<std::string, double> measurement_explained_ratio_sum_by_type;
    std::map<std::string, int> measurement_birth_count_by_type;
    std::map<std::string, double> measurement_birth_weight_by_type;
    ParticleTelemetrySnapshot pre_update;
    ParticleTelemetrySnapshot post_update;
  };

	  // Constructor
	  PHDFilter(const Params& p, SensorSim<Measurement, MeasurementSet>* sensor,
	      MotionPredictor* motion_predictor, Resampler* resampler) :
	      p_(p), n_(), pn_("~"), map_(NULL), sensor_(sensor),
	      motion_predictor_(motion_predictor), resampler_(resampler),
	      t_now_(0), t_last_(0), last_measurement_seq_(0), last_ospa_frame_(0), resample_count_(0),
	      internal_switch_enabled_(false), internal_next_event_idx_(0), prediction_timer_started_(false),
        predictor_rebuilt_on_first_measurement_(false),
        pending_rebuild_for_pre_measurement_switch_(false) {
	    phd_.header.frame_id = p_.map_frame;

    double num_particles = floor(p_.width / p_.grid_res) * floor(p_.height / p.grid_res);
    //ROS_WARN("Width %f, Res %f, Number of particle is %f", p_.width, p_.grid_res, num_particles);  
    for (double x = p_.origin_x; x < p_.origin_x + p_.width; x += p_.grid_res) {
      for (double y = p_.origin_y; y < p_.origin_y + p_.height; y += p_.grid_res) {
        phd_msgs::Particle p;
        p.pose.position.x = x;
        p.pose.position.y = y;
        p.w = p_.num_targets / num_particles;
        for (const auto& t : sensor_->getSensor()->getParams().confusion_matrix) {
					p.type = t.first;
					phd_.particles.push_back(p);
				}
      }
    }
    //ROS_INFO("PHD NUM = %lu", phd_.particles.size());
    // Keep offline replay deterministic even if other code touches global rand().
    std::mt19937 initial_particle_rng(static_cast<uint32_t>(p_.rng_seed));
    std::shuffle(phd_.particles.begin(), phd_.particles.end(), initial_particle_rng);

    // Initialize PHD grids and publishers
    for (const auto& t : sensor_->getSensor()->getParams().confusion_matrix) {
			phd_grid_[t.first] = std::shared_ptr<GridMap>(new GridMap(p_.origin_x, p_.width, p_.origin_y, p_.height, p_.grid_res, p_.max_value));
			phd_grid_[t.first]->setFrameId(p_.map_frame);
			
			phd_grid_pub_[t.first] = n_.advertise<nav_msgs::OccupancyGrid>("phd_grid_"+t.first, 1, true);
			ROS_INFO("PHD Filter:: Created grid map for type %s", t.first.c_str());
		}
		setPHDGrid();

    // Large queues improve determinism for offline playback: OSPA can be slower than the publisher rate.
    measurement_sub_ = n_.subscribe("measurements", 1000, &PHDFilter::measurementCallback, this);
    phd_pub_ = n_.advertise<phd_msgs::ParticleArray>("phd", 1, true);
    peak_marker_pub_ = pn_.advertise<visualization_msgs::Marker>("peak_markers", 1, true);
    marker_pub_ = pn_.advertise<visualization_msgs::Marker>("markers", 1, true);
    processed_frame_pub_ = pn_.advertise<std_msgs::Int32>("processed_frame", 50, false);
    if (p_.telemetry_enabled) {
      telemetry_pub_ = pn_.advertise<std_msgs::String>("telemetry", 50, false);
    }
	    //target_sub_ = n_.subscribe("target_fov", 2000, &PHDFilter::OSPA, this);  // use only when dynamic targets inside fov
	    target_sub_ = n_.subscribe("target_array", 2000, &PHDFilter::OSPA, this);
    click_sub_ = n_.subscribe("clicked_point", 1, &PHDFilter::click, this);
    set_motion_params_srv_ = pn_.advertiseService("set_motion_params", &PHDFilter::setMotionParams, this);
    set_mode_motion_params_srv_ = pn_.advertiseService("set_mode_motion_params", &PHDFilter::setModeMotionParams, this);
    set_motion_model_srv_ = pn_.advertiseService("set_motion_model", &PHDFilter::setMotionModel, this);
    set_mode_transition_srv_ = pn_.advertiseService("set_mode_transition", &PHDFilter::setModeTransition, this);

    if (p_.dt > 0.0 && !p_.measurement_driven_predict) {
        const bool autostart = !p_.defer_predict_until_first_measurement;
      prediction_timer_ = pn_.createTimer(
          ros::Duration(p.dt), &PHDFilter::predict, this, false, autostart);
        prediction_timer_started_ = autostart;
        if (p_.defer_predict_until_first_measurement) {
          ROS_INFO("PHDFilter: defer predict until first measurement is enabled");
        }
    } else if (p_.measurement_driven_predict) {
      ROS_INFO("PHDFilter: measurement-driven predict is enabled (timer predict disabled)");
    }

    initInternalSwitch();
    
	    //std::ofstream save_ospa(path);
	    save_ospa.open(p_.ospa_filename);
	    if (p_.ospa_filename.empty()) {
	      ROS_WARN("No ospa_filename set; OSPA logs will be disabled.");
	    } else if (!save_ospa.is_open()) {
	      ROS_WARN("Failed to create OSPA log file at %s", p_.ospa_filename.c_str());
	    } else {
	      save_ospa << "# columns: time_sec frame ospa_all";
	      const auto& type_names = sensor_->getSensor()->getParams().target_types;
	      for (const auto& t : type_names) {
	        save_ospa << " ospa_" << t;
	      }
        // Extra debug columns (not plotted by tools/plot_ospa_with_events.py).
        save_ospa << " est_n gt_n ospa_d ospa_c cutoff order peak_threshold";
        for (const auto& t : type_names) {
          save_ospa << " est_n_" << t << " gt_n_" << t << " ospa_d_" << t << " ospa_c_" << t;
        }
	      save_ospa << "\n";
	    }

      if (!p_.timing_filename.empty()) {
        save_timing_.open(p_.timing_filename);
        if (!save_timing_.is_open()) {
          ROS_WARN("Failed to create timing log file at %s", p_.timing_filename.c_str());
        } else {
          save_timing_ << "frame,num_particles_pre,num_particles_post,predict_steps,predict_ms,update_ms,pub_ms,ospa_ms,total_ms\n";
        }
      }
	  }

  // Destructor
  ~PHDFilter() { }

  // ROSInit
  // Return a pointer to a new PHDFilter constructed from ROS parameters
	  static PHDFilter* ROSInit(const ros::NodeHandle& n) {
	    PHDFilter::Params p;

    n.param("resample_method", p.resample_method, 0);
    n.param("resample_every_n", p.resample_every_n, 1);
    n.param("num_particles_max", p.num_particles_max, 10000);
    n.param("num_particles_birth", p.num_particles_birth, 100);
    n.param("num_particles_birth_per_measurement", p.num_particles_birth_per_measurement, 20);
    XmlRpc::XmlRpcValue birth_per_type;
    if (n.getParam("num_particles_birth_per_measurement_by_type", birth_per_type) &&
        birth_per_type.getType() == XmlRpc::XmlRpcValue::TypeStruct) {
      for (auto it = birth_per_type.begin(); it != birth_per_type.end(); ++it) {
        try {
          const std::string key = static_cast<std::string>(it->first);
          if (it->second.getType() == XmlRpc::XmlRpcValue::TypeInt) {
            p.num_particles_birth_per_measurement_by_type[key] = static_cast<int>(it->second);
          } else if (it->second.getType() == XmlRpc::XmlRpcValue::TypeDouble) {
            p.num_particles_birth_per_measurement_by_type[key] =
                static_cast<int>(std::round(static_cast<double>(it->second)));
          }
        } catch (...) {
        }
      }
    }
    n.param("frac_birth_measurement", p.frac_birth_measurement, 0.0);
    n.param("num_targets", p.num_targets, 1.0);
    n.param("origin_x", p.origin_x, 0.0);
    n.param("origin_y", p.origin_y, 0.0);
    n.param("width", p.width, 10.0);
    n.param("height", p.height, 10.0);
    n.param("grid_res", p.grid_res, 0.1);
    n.param("max_value", p.max_value, 1.0);
    n.param("map_frame", p.map_frame, std::string("/map"));
	    n.param("motion/dt", p.dt, -1.0);
	        n.param("defer_predict_until_first_measurement", p.defer_predict_until_first_measurement, false);
    n.param("measurement_driven_predict", p.measurement_driven_predict, false);
    n.param("measurement_dt", p.measurement_dt, -1.0);
    n.param("measurement_predict_max_steps", p.measurement_predict_max_steps, 10);
    n.param("rebuild_predictor_on_first_measurement", p.rebuild_predictor_on_first_measurement, false);
    n.param("telemetry_enabled", p.telemetry_enabled, true);
    n.param("telemetry_support_threshold", p.telemetry_support_threshold, 0.5);
    n.param("ospa_filename", p.ospa_filename, std::string(""));
    n.param("ospa_cutoff", p.ospa_cutoff, 10.0);
    n.param("ospa_order", p.ospa_order, 1.0);
    n.param("ospa_peak_threshold", p.ospa_peak_threshold, 1e-5);
    n.param("rng_seed", p.rng_seed, 0);
    n.param("timing_filename", p.timing_filename, std::string(""));

    const unsigned int sensor_seed =
        (p.rng_seed == 0) ? 0u : (static_cast<unsigned int>(p.rng_seed) * 1009u + 17u);
    const unsigned int motion_seed =
        (p.rng_seed == 0) ? 0u : (static_cast<unsigned int>(p.rng_seed) * 1009u + 37u);
    const unsigned int resampler_seed =
        (p.rng_seed == 0) ? 0u : (static_cast<unsigned int>(p.rng_seed) * 1009u + 73u);

    SensorSim<Measurement, MeasurementSet>* sensor =
      SensorSim<Measurement, MeasurementSet>::ROSInit(ros::NodeHandle(n, "sensor"), sensor_seed);
    MotionPredictor* motion_predictor = MotionPredictor::ROSInit(ros::NodeHandle(n, "motion"), motion_seed);

    Resampler* resampler;
    switch (p.resample_method) {
      case 0:
        resampler = ResamplerNull::ROSInit(ros::NodeHandle(n, "resampler"), resampler_seed);
        break;

      case 1:
        resampler = ResamplerStandard::ROSInit(ros::NodeHandle(n, "resampler"), resampler_seed);
        break;

      case 2:
        resampler = ResamplerLowVar::ROSInit(ros::NodeHandle(n, "resampler"), resampler_seed);
        break;

      default:
        ROS_ERROR("Resampling method not defined");
    }

    PHDFilter* filter = new PHDFilter(p, sensor, motion_predictor, resampler);
    return filter;
  }

  // getSensor
  Sensor<Measurement>* getSensor(void) { return sensor_->getSensor(); }

  // pubParticles
  // Publish the particle representation of the PHD
  void pubParticles(void) {
    phd_.header.stamp = ros::Time::now();

    phd_pub_.publish(phd_);

    setPHDGrid();
    for (const auto& pub : phd_grid_pub_) {
			pub.second.publish(phd_grid_[pub.first]->occGrid());
		}
  }

  // pubVis
  // Publish the visualization of particle representation of the PHD
  void pubMarkers(void) {
    visualization_msgs::Marker m;

    m.header.stamp = ros::Time::now();
    m.header.frame_id = p_.map_frame;
    m.ns = "phd";
    m.id = 0;
    m.type = visualization_msgs::Marker::POINTS;
    m.action = visualization_msgs::Marker::ADD;

    m.scale.x = m.scale.y = p_.grid_res;

    for (int i = 0; i < phd_.particles.size(); ++i) {
      const phd_msgs::Particle& p = phd_.particles[i];
      m.points.push_back(p.pose.position);

      std_msgs::ColorRGBA c;
      //~ c.r = c.g = c.b = 1.0 - std::min((double) p.w, p_.max_value) / p_.max_value;
      c.r = 1.0;
      c.b = c.g = 1.0 - std::min((double) p.w, p_.max_value) / p_.max_value;
      c.a = 0.3;
      m.colors.push_back(c);
    }

    phd_.header.stamp = ros::Time::now();
    phd_.header.frame_id = p_.map_frame;

    marker_pub_.publish(m);
  }

  void computePeaks(std::vector<Pos2d>* maxima_out,
                    std::vector<std::vector<Pos2d>>* type_array_out,
                    bool publish_marker) {
    int rows = floor(p_.width / p_.grid_res), cols = floor(p_.height / p_.grid_res);
    const std::vector<std::string>& type_name = sensor_->getSensor()->getParams().target_types;
    int type_num = type_name.size();

    std::vector<std::vector<weight_type>> particle(rows);
    for (int i = 0; i < rows; i++) {
      particle[i].resize(cols);
    }

    std::vector<std::vector<std::vector<weight_type>>> particle_t(type_num);
    for (int i = 0; i < type_num; i++) {
      particle_t[i].resize(rows);
      for (int j = 0; j < rows; j++) {
        particle_t[i][j].resize(cols);
      }
    }

    int ind_x, ind_y;
    std::vector<Pos2d> maxima;
    std::vector<std::vector<Pos2d>> type_array(type_num);
    for (int i = 0; i < phd_.particles.size(); i++) {
      ind_x = (phd_.particles[i].pose.position.x - p_.origin_x) / p_.grid_res;
      ind_y = (phd_.particles[i].pose.position.y - p_.origin_y) / p_.grid_res;
      if (ind_x < 0 || ind_x >= rows || ind_y < 0 || ind_y >= cols) {
        continue;
      }
      particle[ind_x][ind_y].weight += phd_.particles[i].w;

      for (int j = 0; j < type_num; j++) {
        particle_t[j][ind_x][ind_y].type = type_name[j];
        if (phd_.particles[i].type == type_name[j]) {
          particle_t[j][ind_x][ind_y].weight += phd_.particles[i].w;
        }
      }
    }

    visualization_msgs::Marker m;
    if (publish_marker) {
      m.header.stamp = ros::Time::now();
      m.header.frame_id = p_.map_frame;
      m.ns = "peak";
      m.id = 1;
      m.type = visualization_msgs::Marker::POINTS;
      m.action = visualization_msgs::Marker::ADD;
      m.scale.x = m.scale.y = p_.grid_res;
    }

    const double THRESHOLD = p_.ospa_peak_threshold;
    for (int row = 0; row < rows; row++) {
      for (int col = 0; col < cols; col++) {
        int cnt_high = 0;
        int cnt_valid = 0;
        for (int i = -2; i < 3; i++) {
          for (int j = -2; j < 3; j++) {
            if (row + i >= 0 && row + i < rows && col + j >= 0 && col + j < cols) {
              cnt_high += particle[row + i][col + j].weight < particle[row][col].weight
                          && particle[row][col].weight > THRESHOLD ? 1 : 0;
              ++cnt_valid;
            }
          }
        }
        if (cnt_high == cnt_valid - 1) {
          double x = p_.origin_x + row * p_.grid_res;
          double y = p_.origin_y + col * p_.grid_res;
          Pos2d pos_(x, y);
          maxima.push_back(pos_);
        }

        for (int k = 0; k < type_num; k++) {
          int cnt_high_t = 0;
          int cnt_valid_t = 0;
          for (int i = -2; i < 3; i++) {
            for (int j = -2; j < 3; j++) {
              if (row + i >= 0 && row + i < rows && col + j >= 0 && col + j < cols) {
                cnt_high_t += particle_t[k][row + i][col + j].weight < particle_t[k][row][col].weight
                              && particle_t[k][row][col].weight > THRESHOLD ? 1 : 0;
                ++cnt_valid_t;
              }
            }
          }
          if (cnt_high_t == cnt_valid_t - 1) {
            double x = p_.origin_x + row * p_.grid_res;
            double y = p_.origin_y + col * p_.grid_res;
            Pos2d pos_(x, y);
            type_array[k].push_back(pos_);

            if (publish_marker) {
              geometry_msgs::Point p;
              p.x = x;
              p.y = y;
              std_msgs::ColorRGBA c;
              if (k == 0) {
                c.r = 1.0;
                c.g = 0.0;
                c.b = 0.0;
              } else if (k == 1) {
                c.r = 0.0;
                c.g = 1.0;
                c.b = 0.0;
              } else if (k == 2) {
                c.r = 0.0;
                c.g = 0.0;
                c.b = 1.0;
              } else {
                c.r = 0.0;
                c.g = 0.0;
                c.b = 0.0;
              }
              c.a = 1.0;
              m.points.push_back(p);
              m.colors.push_back(c);
            }
          }
        }
      }
    }

    if (publish_marker) {
      peak_marker_pub_.publish(m);
    }
    if (maxima_out != nullptr) {
      *maxima_out = std::move(maxima);
    }
    if (type_array_out != nullptr) {
      *type_array_out = std::move(type_array);
    }
  }

  void pubPeakMarkers(void) {
    computePeaks(nullptr, nullptr, true);
  }

  // update
  // Wrapper for generic update function
  // Must be implemented in class specializations
  virtual void update(const MeasurementSet& Z);

  // setMap
  // Set an occupancy grid map to use
  void setMap(const nav_msgs::OccupancyGrid& grid) {
    if (map_.get() != NULL) {
      ROS_WARN("PHDFilter: Map already set, resetting map");
    }
    map_.reset(new GridMap(grid));
  }

  // trimToMap
  // Removes all particles outside of map
  void trimToMap(bool keep_total_weight = true) {
    if (map_.get() == NULL) {
      ROS_ERROR("PHDFilter: Map not set");
      return;
    }

    // Find initial weight
    double w0 = 0.0;
    if (keep_total_weight) {
      for (int i = 0; i < phd_.particles.size(); ++i) {
        w0 += phd_.particles[i].w;
      }
    }

    // Remove particles outside map
    std::vector<phd_msgs::Particle>::iterator it = phd_.particles.begin();
    double w1 = 0.0;
    while (it != phd_.particles.end()) {
      if (!insideMap(it->pose.position.x, it->pose.position.y)) {
        it = phd_.particles.erase(it);
      } else {
        w1 += it->w;
        ++it;
      }
    }

    // Reweight particles, if necessary
    if (keep_total_weight) {
      for (int i = 0; i < phd_.particles.size(); ++i) {
        phd_.particles[i].w *= w0 / w1;
      }
    }
  }

private:
  bool insideMap(double x, double y) {
    if (map_.get() == NULL) {
      return true;
    } else {
      int xi, yi;
      map_->getSubscript(x, y, &xi, &yi);
      return (map_->valid(xi, yi) && map_->get(xi, yi) == 0);
    }
  }

  void setPHDGrid(void) {
		for (const auto& g : phd_grid_) {
			g.second->fill(0.0);
		}
		for (int i = 0; i < phd_.particles.size(); ++i) {
			const phd_msgs::Particle& p = phd_.particles[i];
			int xi, yi;
			if (phd_grid_.count(p.type) > 0) {
				phd_grid_[p.type]->getSubscript(p.pose.position.x, p.pose.position.y, &xi, &yi);
				if (phd_grid_[p.type]->valid(xi, yi)) {
					phd_grid_[p.type]->set(xi, yi, phd_grid_[p.type]->get(xi, yi) + p.w);
				}
			}
		}
  }

  static void appendJsonStringIntMap(std::ostringstream& oss,
                                     const std::map<std::string, int>& values) {
    oss << "{";
    bool first = true;
    for (const auto& kv : values) {
      if (!first) oss << ",";
      first = false;
      oss << "\"" << jsonEscape(kv.first) << "\":" << kv.second;
    }
    oss << "}";
  }

  static void appendJsonStringDoubleMap(std::ostringstream& oss,
                                        const std::map<std::string, double>& values) {
    oss << "{";
    bool first = true;
    for (const auto& kv : values) {
      if (!first) oss << ",";
      first = false;
      oss << "\"" << jsonEscape(kv.first) << "\":" << kv.second;
    }
    oss << "}";
  }

  static void appendJsonIntIntMap(std::ostringstream& oss,
                                  const std::map<int, int>& values) {
    oss << "{";
    bool first = true;
    for (const auto& kv : values) {
      if (!first) oss << ",";
      first = false;
      oss << "\"" << kv.first << "\":" << kv.second;
    }
    oss << "}";
  }

  static void appendJsonIntDoubleMap(std::ostringstream& oss,
                                     const std::map<int, double>& values) {
    oss << "{";
    bool first = true;
    for (const auto& kv : values) {
      if (!first) oss << ",";
      first = false;
      oss << "\"" << kv.first << "\":" << kv.second;
    }
    oss << "}";
  }

  static void appendParticleSnapshotJson(std::ostringstream& oss,
                                         const ParticleTelemetrySnapshot& snapshot) {
    oss << "{";
    oss << "\"particle_count\":" << snapshot.particle_count;
    oss << ",\"total_weight\":" << snapshot.total_weight;
    oss << ",\"by_type\":{";
    bool first_type = true;
    for (const auto& kv : snapshot.by_type) {
      if (!first_type) oss << ",";
      first_type = false;
      oss << "\"" << jsonEscape(kv.first) << "\":{";
      oss << "\"particle_count\":" << kv.second.particle_count;
      oss << ",\"total_weight\":" << kv.second.total_weight;
      oss << ",\"mode_particle_count\":";
      appendJsonIntIntMap(oss, kv.second.mode_particle_count);
      oss << ",\"mode_weight\":";
      appendJsonIntDoubleMap(oss, kv.second.mode_weight);
      oss << "}";
    }
    oss << "}}";
  }

  ParticleTelemetrySnapshot captureParticleSnapshot() const {
    ParticleTelemetrySnapshot snapshot;
    snapshot.particle_count = static_cast<int>(phd_.particles.size());
    for (const auto& particle : phd_.particles) {
      snapshot.total_weight += particle.w;
      TypeTelemetry& type_stats = snapshot.by_type[particle.type];
      type_stats.particle_count += 1;
      type_stats.total_weight += particle.w;
      type_stats.mode_particle_count[particle.motion_model_id] += 1;
      type_stats.mode_weight[particle.motion_model_id] += particle.w;
    }
    return snapshot;
  }

  static void accumulateSnapshotDelta(const ParticleTelemetrySnapshot& before,
                                      const ParticleTelemetrySnapshot& after,
                                      std::map<std::string, int>* count_delta,
                                      std::map<std::string, double>* weight_delta) {
    if (!count_delta || !weight_delta) return;
    std::set<std::string> all_types;
    for (const auto& kv : before.by_type) all_types.insert(kv.first);
    for (const auto& kv : after.by_type) all_types.insert(kv.first);
    for (const auto& type : all_types) {
      int before_count = 0;
      double before_weight = 0.0;
      auto before_it = before.by_type.find(type);
      if (before_it != before.by_type.end()) {
        before_count = before_it->second.particle_count;
        before_weight = before_it->second.total_weight;
      }
      int after_count = 0;
      double after_weight = 0.0;
      auto after_it = after.by_type.find(type);
      if (after_it != after.by_type.end()) {
        after_count = after_it->second.particle_count;
        after_weight = after_it->second.total_weight;
      }
      const int removed_count = std::max(0, before_count - after_count);
      const double removed_weight = std::max(0.0, before_weight - after_weight);
      if (removed_count > 0) {
        (*count_delta)[type] += removed_count;
      }
      if (removed_weight > 0.0) {
        (*weight_delta)[type] += removed_weight;
      }
    }
  }

  void accumulateBirthTelemetry(const phd_msgs::ParticleArray& pa,
                                std::map<std::string, int>* count_map,
                                std::map<std::string, double>* weight_map) {
    if (!count_map || !weight_map) return;
    for (const auto& particle : pa.particles) {
      (*count_map)[particle.type] += 1;
      (*weight_map)[particle.type] += particle.w;
    }
  }

  void publishTelemetry() {
    if (!p_.telemetry_enabled) return;
    if (!telemetry_pub_) return;

    std::map<std::string, double> mean_explained_ratio_by_type;
    for (const auto& kv : telemetry_.measurement_count_by_type) {
      const int count = kv.second;
      if (count <= 0) continue;
      mean_explained_ratio_by_type[kv.first] =
          telemetry_.measurement_explained_ratio_sum_by_type[kv.first] /
          static_cast<double>(count);
    }

    std::ostringstream payload;
    payload << std::fixed << std::setprecision(9);
    payload << "{";
    payload << "\"frame\":" << telemetry_.frame;
    payload << ",\"predict_steps\":" << telemetry_.predict_steps;
    payload << ",\"predict_removed_count_by_type\":";
    appendJsonStringIntMap(payload, telemetry_.predict_removed_count_by_type);
    payload << ",\"predict_removed_weight_by_type\":";
    appendJsonStringDoubleMap(payload, telemetry_.predict_removed_weight_by_type);
    payload << ",\"prior_birth_count_by_type\":";
    appendJsonStringIntMap(payload, telemetry_.prior_birth_count_by_type);
    payload << ",\"prior_birth_weight_by_type\":";
    appendJsonStringDoubleMap(payload, telemetry_.prior_birth_weight_by_type);
    payload << ",\"measurement_count_by_type\":";
    appendJsonStringIntMap(payload, telemetry_.measurement_count_by_type);
    payload << ",\"measurement_supported_count_by_type\":";
    appendJsonStringIntMap(payload, telemetry_.measurement_supported_count_by_type);
    payload << ",\"measurement_clutter_like_count_by_type\":";
    appendJsonStringIntMap(payload, telemetry_.measurement_clutter_like_count_by_type);
    payload << ",\"measurement_mean_explained_ratio_by_type\":";
    appendJsonStringDoubleMap(payload, mean_explained_ratio_by_type);
    payload << ",\"measurement_birth_count_by_type\":";
    appendJsonStringIntMap(payload, telemetry_.measurement_birth_count_by_type);
    payload << ",\"measurement_birth_weight_by_type\":";
    appendJsonStringDoubleMap(payload, telemetry_.measurement_birth_weight_by_type);
    payload << ",\"pre_update\":";
    appendParticleSnapshotJson(payload, telemetry_.pre_update);
    payload << ",\"post_update\":";
    appendParticleSnapshotJson(payload, telemetry_.post_update);
    payload << "}";

    std_msgs::String msg;
    msg.data = payload.str();
    telemetry_pub_.publish(msg);
  }

  void resetTelemetry() {
    telemetry_ = IntervalTelemetry();
  }

  unsigned int motionSeed() const {
    return (p_.rng_seed == 0) ? 0u : (static_cast<unsigned int>(p_.rng_seed) * 1009u + 37u);
  }

  // measurementCallback
  // Callback function for incoming measurement sets
	  void measurementCallback(const MeasurementSet& Z) {
      const auto t_cb_start = std::chrono::steady_clock::now();
	    ROS_ASSERT(Z.pose.header.frame_id == p_.map_frame);
      const uint32_t prev_measurement_seq = last_measurement_seq_;
	    t_last_ = t_now_;
	    t_now_ = Z.pose.header.stamp;
	    last_measurement_seq_ = static_cast<uint32_t>(Z.pose.header.seq);

      // Offline loop playback reuses frame indices (e.g., ...1050 -> 1).
      // Reset OSPA/peak frame gating so peak_markers continue updating each loop.
      if (prev_measurement_seq != 0 && last_measurement_seq_ < prev_measurement_seq) {
        ROS_INFO("PHDFilter: frame sequence reset detected (%u -> %u), resetting OSPA gate",
                 prev_measurement_seq, last_measurement_seq_);
        last_ospa_frame_ = 0;
        pending_targets_.clear();
      }

      if (pending_rebuild_for_pre_measurement_switch_) {
        motion_predictor_.reset(MotionPredictor::ROSInit(ros::NodeHandle(pn_, "motion"), motionSeed()));
        if (!motion_predictor_) {
          ROS_ERROR("PHDFilter: failed deferred MotionPredictor rebuild on first measurement");
          ros::shutdown();
          return;
        }
        pending_rebuild_for_pre_measurement_switch_ = false;
        predictor_rebuilt_on_first_measurement_ = true;
        ROS_INFO("PHDFilter: applied deferred motion-model switch at first measurement frame=%u",
                 last_measurement_seq_);
      } else if (p_.rebuild_predictor_on_first_measurement && !predictor_rebuilt_on_first_measurement_) {
        motion_predictor_.reset(MotionPredictor::ROSInit(ros::NodeHandle(pn_, "motion"), motionSeed()));
        if (!motion_predictor_) {
          ROS_ERROR("PHDFilter: failed to rebuild MotionPredictor on first measurement");
          ros::shutdown();
          return;
        }
        predictor_rebuilt_on_first_measurement_ = true;
        ROS_INFO("PHDFilter: rebuilt MotionPredictor on first measurement frame=%u", last_measurement_seq_);
      }

	    maybeApplyInternalEvents(last_measurement_seq_);

      const auto t_pred_start = std::chrono::steady_clock::now();
      int ran_predict_steps = 0;
      // Deterministic mode: perform prediction synchronously based on measurement dt,
      // avoiding timer phase drift introduced by gate/service latency.
      if (p_.measurement_driven_predict && p_.dt > 0.0 && prev_measurement_seq != 0) {
        const uint32_t frame_delta_u =
            (last_measurement_seq_ > prev_measurement_seq) ? (last_measurement_seq_ - prev_measurement_seq) : 1u;
        const int frame_delta = static_cast<int>(frame_delta_u);
        const double dt_meas = (t_now_ - t_last_).toSec();
        const double dt_ref = (p_.measurement_dt > 0.0) ? (frame_delta * p_.measurement_dt) : dt_meas;
        int predict_steps = static_cast<int>(floor((dt_ref / p_.dt) + 0.5));
        if (predict_steps < 1) {
          predict_steps = 1;
        }
        const int max_steps = (p_.measurement_predict_max_steps > 0) ? p_.measurement_predict_max_steps : 10;
        if (predict_steps > max_steps) {
          ROS_WARN_THROTTLE(2.0,
                            "measurement-driven predict clamped steps=%d->%d (frame_delta=%d, dt_ref=%.6f, dt_meas=%.6f, dt=%.6f)",
                            predict_steps, max_steps, frame_delta, dt_ref, dt_meas, p_.dt);
          predict_steps = max_steps;
        }
        ran_predict_steps = predict_steps;
        for (int i = 0; i < predict_steps; ++i) {
          predictStep();
        }
      }
      const auto t_pred_end = std::chrono::steady_clock::now();

      telemetry_.frame = last_measurement_seq_;
      telemetry_.pre_update = captureParticleSnapshot();
      const size_t n_particles_pre = phd_.particles.size();
      const auto t_upd_start = std::chrono::steady_clock::now();
	    update(Z);
      const auto t_upd_end = std::chrono::steady_clock::now();
      const size_t n_particles_post = phd_.particles.size();
      const auto t_pub_start = std::chrono::steady_clock::now();
	    pubParticles();
	    pubMarkers();
      pubPeakMarkers();
      const auto t_pub_end = std::chrono::steady_clock::now();
      const auto t_ospa_start = std::chrono::steady_clock::now();
      maybeComputeOSPAForFrame(last_measurement_seq_);
      const auto t_ospa_end = std::chrono::steady_clock::now();
      std_msgs::Int32 processed_frame_msg;
      processed_frame_msg.data = static_cast<int32_t>(last_measurement_seq_);
      processed_frame_pub_.publish(processed_frame_msg);
      publishTelemetry();
      resetTelemetry();

      if (save_timing_.is_open()) {
        const auto t_cb_end = std::chrono::steady_clock::now();
        const double pred_ms = std::chrono::duration<double, std::milli>(t_pred_end - t_pred_start).count();
        const double upd_ms = std::chrono::duration<double, std::milli>(t_upd_end - t_upd_start).count();
        const double pub_ms = std::chrono::duration<double, std::milli>(t_pub_end - t_pub_start).count();
        const double ospa_ms = std::chrono::duration<double, std::milli>(t_ospa_end - t_ospa_start).count();
        const double total_ms = std::chrono::duration<double, std::milli>(t_cb_end - t_cb_start).count();
        save_timing_ << last_measurement_seq_ << ','
                     << n_particles_pre << ','
                     << n_particles_post << ','
                     << ran_predict_steps << ','
                     << std::fixed << std::setprecision(4)
                     << pred_ms << ','
                     << upd_ms << ','
                     << pub_ms << ','
                     << ospa_ms << ','
                     << total_ms << '\n';
      }

        if (!p_.measurement_driven_predict &&
            p_.dt > 0.0 &&
            p_.defer_predict_until_first_measurement &&
            !prediction_timer_started_) {
          prediction_timer_.start();
          prediction_timer_started_ = true;
          ROS_INFO("PHDFilter: prediction timer started after first measurement frame=%u", last_measurement_seq_);
        }
  }

  void predictStep(void) {
    const ParticleTelemetrySnapshot before_predict = captureParticleSnapshot();
    motion_predictor_->predict(&phd_);
    const ParticleTelemetrySnapshot after_predict = captureParticleSnapshot();
    telemetry_.predict_steps += 1;
    accumulateSnapshotDelta(
        before_predict,
        after_predict,
        &telemetry_.predict_removed_count_by_type,
        &telemetry_.predict_removed_weight_by_type);

    if (p_.num_particles_birth > 0) {
      phd_msgs::ParticleArray phd_new;
      motion_predictor_->birthParticles(&phd_new, p_.num_particles_birth);
      accumulateBirthTelemetry(
          phd_new,
          &telemetry_.prior_birth_count_by_type,
          &telemetry_.prior_birth_weight_by_type);
      // Add birth particles to PHD
      for (const auto& p : phd_new.particles) {
        phd_.particles.push_back(p);
      }
    }
  }

  void predict(const ros::TimerEvent& event) {
    predictStep();

    pubParticles();
    pubMarkers();
    pubPeakMarkers();
  }

  // update
  // PHD update function
  void update(const geometry_msgs::Pose& pose, const std::vector<Measurement>& Z) {
    int nZ = Z.size();
    int nX = phd_.particles.size();

    // Get transformation from map frame to measurement frame
    tf::Pose transform;
    tf::poseMsgToTF(pose, transform);
    transform = transform.inverse();

    // Pre-compute terms
    double *p_det;                  // detection likelihood
    p_det = new double[nX];
    double **psi = new double*[nX]; // psi(x, z) = p_d(x) * p(z | x)
    for (int i = 0; i < nX; ++i) {
      psi[i] = new double[nZ];
    }

    int footprintCount = 0;
    int *footprintIndices;          // cells in sensor footprint
    footprintIndices = new int[nX];
    double *clutter;
    clutter = new double[nZ];
    double denominator[nZ]; // denominator(z) = kappa(z) + sum_x psi(x, z)
    for (int i = 0; i < nX; ++i) {
      // Get pose of particle in sensor frame
      const phd_msgs::Particle& p = phd_.particles[i];
      if (insideMap(p.pose.position.x, p.pose.position.y)) {
        tf::Pose x_tf;
        poseMsgToTF(p.pose, x_tf);
        x_tf = transform * x_tf;
        
        phd_msgs::Target t;
        poseTFToMsg(x_tf, t.pose);
        t.type = p.type;

        p_det[i] = sensor_->getSensor()->detProb(t);
        if (p_det[i] > 0.0) {
          footprintIndices[footprintCount++] = i;
        }

        for (int j = 0; j < nZ; ++j) {
          psi[i][j] = 0.0;
        }
      }
    }
    for (int zi = 0; zi < nZ; ++zi) {
      clutter[zi] = sensor_->getSensor()->clutterLikelihood(Z[zi]) + EPS;
      denominator[zi] = clutter[zi];
      if (std::isnan(denominator[zi])) {
        ROS_ERROR("Denominator is nan, shutting down");
        ros::shutdown();
      }
    }

    for (int i = 0; i < footprintCount; ++i) {
      const int& ind = footprintIndices[i];
      // Get pose of particle in sensor frame
      const phd_msgs::Particle& p = phd_.particles[ind];
      tf::Pose x_tf;
      tf::poseMsgToTF(p.pose, x_tf);
      x_tf = transform * x_tf;
        
			phd_msgs::Target t;
			poseTFToMsg(x_tf, t.pose);
			t.type = p.type;

      for (int zi = 0; zi < nZ; ++zi) {
        double p_z = sensor_->getSensor()->measurementLikelihood(Z[zi], t);
        psi[ind][zi] = p_det[ind] * p_z;
        if (std::isnan(psi[ind][zi])) {
          ROS_ERROR("Psi is nan, shutting down, p_z = %.3f, p_det = %.3f", p_z, p_det[ind]);
          ros::shutdown();
        }
        denominator[zi] += psi[ind][zi] * p.w;
      }
    }

    for (int zi = 0; zi < nZ; ++zi) {
      const std::string measurement_type = Z[zi].type;
      telemetry_.measurement_count_by_type[measurement_type] += 1;
      if (denominator[zi] <= EPS) {
        telemetry_.measurement_clutter_like_count_by_type[measurement_type] += 1;
        continue;
      }
      double explained_ratio = 1.0 - (clutter[zi] / denominator[zi]);
      explained_ratio = std::max(0.0, std::min(1.0, explained_ratio));
      telemetry_.measurement_explained_ratio_sum_by_type[measurement_type] += explained_ratio;
      if (explained_ratio >= p_.telemetry_support_threshold) {
        telemetry_.measurement_supported_count_by_type[measurement_type] += 1;
      } else {
        telemetry_.measurement_clutter_like_count_by_type[measurement_type] += 1;
      }
    }

    // Update PHD
    for (int i = 0; i < footprintCount; ++i) {
      const int& ind = footprintIndices[i];
      phd_msgs::Particle& p = phd_.particles[ind];

      double w = 1.0 - p_det[ind];
      for (int zi = 0; zi < nZ; ++zi) {
        w += psi[ind][zi] / denominator[zi];        
      }
      p.w *= w;
      if (p.w < EPS) p.w = EPS;
      if (std::isnan(p.w)) {
        ROS_ERROR("PHD is nan, shutting down");
        ros::shutdown();
      }
    }

    // Clean up
    delete[] p_det;
    delete[] footprintIndices;
    delete[] clutter;
    for (int i = 0; i < nX; ++i) {
      delete[] psi[i];
    }
    delete[] psi;

    // Add new particles around measurements
    if (t_last_.toSec() != 0 && Z.size() > 0 &&
        p_.num_particles_birth_per_measurement > 0 &&
        p_.frac_birth_measurement > 0.0) {
      phd_msgs::ParticleArray phd_new;
      phd_new.particles.clear();
      for (int j = 0; j < Z.size(); ++j) {
        int birth_count = p_.num_particles_birth_per_measurement;
        auto bt = p_.num_particles_birth_per_measurement_by_type.find(Z[j].type);
        if (bt != p_.num_particles_birth_per_measurement_by_type.end()) {
          birth_count = bt->second;
        }
        if (birth_count <= 0) {
          continue;
        }
        const size_t before = phd_new.particles.size();
        motion_predictor_->birthParticlesForType(&phd_new, Z[j].type, birth_count);
        const size_t after = phd_new.particles.size();
        const size_t new_count = (after >= before) ? (after - before) : 0;
        if (new_count == 0) {
          ROS_WARN_THROTTLE(2.0, "birthParticles added 0 particles for measurement births (type=%s)", Z[j].type.c_str());
          continue;
        }
        for (size_t i = 0; i < new_count; ++i) {
          // Add noise to each measurement and convert to a pose
          Measurement z = sensor_->addNoiseToMeasurement(Z[j]);
          phd_new.particles[before + i].pose = sensor_->drawTargetFromMeasurement(z, pose).pose;
        }
      }

      // Update weight and add new particles to PHD
      const double dt_birth = (p_.measurement_driven_predict && p_.measurement_dt > 0.0)
                                  ? p_.measurement_dt
                                  : (t_now_ - t_last_).toSec();
      const double dt_birth_safe = (dt_birth > 0.0) ? dt_birth : p_.dt;
      for (int i = 0; i < phd_new.particles.size(); ++i) {
        phd_new.particles[i].w *= p_.frac_birth_measurement *
					dt_birth_safe / p_.dt;
		if (phd_new.particles[i].w < EPS) {
			phd_new.particles[i].w = EPS;
		}
        telemetry_.measurement_birth_count_by_type[phd_new.particles[i].type] += 1;
        telemetry_.measurement_birth_weight_by_type[phd_new.particles[i].type] +=
            phd_new.particles[i].w;
        phd_.particles.push_back(phd_new.particles[i]);
      }
    }

    if ((++resample_count_) % p_.resample_every_n == 0) {
      resampler_->resample(&phd_, p_.num_particles_max);
    }

    telemetry_.post_update = captureParticleSnapshot();

  }
  
    // Find local maxima and calculate OSPA  
    ros::Time time = ros::Time::now(); 
	class weight_type
    {
	public:
		weight_type():weight(0.0), type(""){}
		
		~weight_type(){}

		double weight;
		std::string type;
	};
	
	void OSPA(const phd_msgs::TargetArray& tar)
	{
      // OSPA is an evaluation callback on a separate topic. Publish/transport can reorder
      // `/target_array` vs `/measurements`, so we buffer GT by frame and compute only once
      // we have processed the corresponding measurement update.
      const uint32_t frame = frameFromTargets(tar);
      if (frame == 0) {
        return;
      }
      pending_targets_[frame] = tar;
      // Keep bounded memory in case consumers lag behind the publisher.
      while (pending_targets_.size() > 200) {
        pending_targets_.erase(pending_targets_.begin());
      }
      maybeComputeOSPAForFrame(frame);
	}

  uint32_t frameFromTargets(const phd_msgs::TargetArray& tar) const {
    if (!tar.array.empty() && tar.array[0].header.seq != 0) {
      return static_cast<uint32_t>(tar.array[0].header.seq);
    }
    // Fallback: `TargetArray` has no header; best-effort alignment.
    return last_measurement_seq_;
  }

  void maybeComputeOSPAForFrame(uint32_t frame) {
    if (frame == 0) {
      return;
    }
    if (frame != last_measurement_seq_) {
      return;  // wait until the filter has processed this frame's measurements
    }
    if (frame <= last_ospa_frame_) {
      return;  // already computed
    }
    const auto it = pending_targets_.find(frame);
    if (it == pending_targets_.end()) {
      return;
    }
    OSPAImpl(it->second, frame);
    pending_targets_.erase(it);
    // Drop any older GT we will never use.
    for (auto jt = pending_targets_.begin(); jt != pending_targets_.end();) {
      if (jt->first < frame) {
        jt = pending_targets_.erase(jt);
      } else {
        break;
      }
    }
    last_ospa_frame_ = frame;
  }

	void OSPAImpl(const phd_msgs::TargetArray& tar, uint32_t frame)
	{		
		const std::vector<std::string>& type_name = sensor_->getSensor()->getParams().target_types;     // type names
		int type_num = type_name.size();
		std::vector<Pos2d> maxima;			// all local maxima		
		std::vector<std::vector<Pos2d>> type_array(type_num);   // local maxima of each type
		computePeaks(&maxima, &type_array, false);
		ROS_INFO("Estimation number is %lu", maxima.size());  // for debugging
			
		// OSPA calculating fuction. https://github.com/kykleung/RFS-SLAM	
		double cutoff = p_.ospa_cutoff;
		double order = p_.ospa_order;
		std::vector<Pos2d> target_set;
		std::vector<std::vector<Pos2d>> tar_type(type_num);
		for (int i = 0; i < tar.array.size(); i++)
		{
			if(tar.array[i].pose.position.x > p_.origin_x && 
			tar.array[i].pose.position.x < p_.origin_x + p_.width &&
			tar.array[i].pose.position.y > p_.origin_y &&
			tar.array[i].pose.position.y < p_.origin_y + p_.height) 
			{
				Pos2d tar_pos_(tar.array[i].pose.position.x, tar.array[i].pose.position.y);
				target_set.push_back(tar_pos_);
				for (int j = 0; j < type_num; j++)
				{
					if(tar.array[i].type == type_name[j]) tar_type[j].push_back(tar_pos_);					
				}				
			}
		}
		ROS_INFO("Target number is %lu", target_set.size());       // for debugging

		std::vector<double> e(type_num+1);
		double e_d = 0.0, e_c = 0.0;
		if (maxima.empty() && target_set.empty()) {
			e[0] = 0.0;
		} else {
			rfs::OSPA<Pos2d> ospa(maxima, target_set, cutoff, order);
			e[0] = ospa.calcError(&e_d, &e_c, true);
		}
		/*ospa.reportSoln();
		std::cout << "OSPA error:        " << e << std::endl;
	    std::cout << "distance error:    " << e_d << std::endl;
		std::cout << "cardinality error: " << e_c << std::endl;*/
		ROS_INFO("OSPA is %f",e[0]);    
					
      std::vector<double> e_d_type(type_num, 0.0);
      std::vector<double> e_c_type(type_num, 0.0);
			for(int i = 0; i < type_num; i++)
			{
	        double e_d_t = 0.0, e_c_t = 0.0;
				if (type_array[i].empty() && tar_type[i].empty()) {
					e[i+1] = 0.0;
				} else {
					rfs::OSPA<Pos2d> ospa_type(type_array[i], tar_type[i], cutoff, order);
					e[i+1] = ospa_type.calcError(&e_d_t, &e_c_t, true);
				}
        e_d_type[i] = e_d_t;
        e_c_type[i] = e_c_t;
				ROS_INFO("OSPA of %s is %f", type_name[i].c_str(), e[i+1]);    
			}
			if (save_ospa.is_open()) {
				save_ospa << std::fixed << std::setprecision(9) << ros::Time::now().toSec() << ' ' << frame;
				for (size_t k = 0; k < e.size(); ++k) {
					save_ospa << ' ' << e[k];
				}
	        save_ospa << ' ' << maxima.size()
	                  << ' ' << target_set.size()
	                  << ' ' << e_d
	                  << ' ' << e_c
	                  << ' ' << cutoff
	                  << ' ' << order
	                  << ' ' << p_.ospa_peak_threshold;
          for (int i = 0; i < type_num; ++i) {
            save_ospa << ' ' << type_array[i].size()
                      << ' ' << tar_type[i].size()
                      << ' ' << e_d_type[i]
                      << ' ' << e_c_type[i];
          }
				save_ospa << '\n';
			}
		
	}

	// Show PHD weight at clicked point on rviz
	void click(const geometry_msgs::PointStamped& pt)
	{
		//~ double click = 0.0;
		std::string s = "";
		for (int i = 0; i < phd_.particles.size(); i++)
		{
			if (fabs(pt.point.x - phd_.particles[i].pose.position.x + p_.grid_res/2.0) < p_.grid_res/2.0 && 
			fabs(pt.point.y - phd_.particles[i].pose.position.y + p_.grid_res/2.0) < p_.grid_res/2.0)
			{
				//~ click += phd_.particles[i].w;
				s += '\n' + " type: " + phd_.particles[i].type + " w: " + std::to_string(phd_.particles[i].w);				
			}			
		}
		ROS_WARN("Weight %s", s.c_str());
		ros::Duration(3.0).sleep();
	}

  bool setMotionParams(phd_msgs::SetMotionParams::Request& req,
                       phd_msgs::SetMotionParams::Response& res) {
    if (!motion_predictor_) {
      res.success = false;
      res.message = "MotionPredictor not initialized";
      return true;
    }

    phd_msgs::MotionParams params;
    params.type = req.type;
    params.cov_xx = req.cov_xx;
    params.cov_xy = req.cov_xy;
    params.cov_yy = req.cov_yy;
    params.survival_prob = req.survival_prob;
    params.survival_dist = req.survival_dist;
    params.birth_rate = req.birth_rate;
    params.cov_vxvx = req.cov_vxvx;
    params.cov_vxvy = req.cov_vxvy;
    params.cov_vyvy = req.cov_vyvy;

    bool ok = motion_predictor_->updateMotionParams(req.type, params);
    res.success = ok;
    res.message = ok ? "updated" : "failed to update (invalid type or params)";
    return true;
  }

  bool setModeMotionParams(phd_msgs::SetModeMotionParams::Request& req,
                           phd_msgs::SetModeMotionParams::Response& res) {
    if (!motion_predictor_) {
      res.success = false;
      res.message = "MotionPredictor not initialized";
      return true;
    }

    phd_msgs::MotionParams params;
    params.type = req.type;
    params.cov_xx = req.cov_xx;
    params.cov_xy = req.cov_xy;
    params.cov_yy = req.cov_yy;
    params.survival_prob = req.survival_prob;
    params.survival_dist = req.survival_dist;
    params.birth_rate = req.birth_rate;
    params.cov_vxvx = req.cov_vxvx;
    params.cov_vxvy = req.cov_vxvy;
    params.cov_vyvy = req.cov_vyvy;

    const bool ok = motion_predictor_->updateModeMotionParams(
        req.type, req.model_id, params);
    if (ok) {
      const std::string ns = "motion/" + req.type + "/mode_" + std::to_string(req.model_id);
      ros::NodeHandle mode_nh(pn_, ns);
      mode_nh.setParam("cov_xx", req.cov_xx);
      mode_nh.setParam("cov_xy", req.cov_xy);
      mode_nh.setParam("cov_yy", req.cov_yy);
      mode_nh.setParam("survival_prob", req.survival_prob);
      mode_nh.setParam("survival_dist", req.survival_dist);
      mode_nh.setParam("birth_rate", req.birth_rate);
      mode_nh.setParam("cov_vxvx", req.cov_vxvx);
      mode_nh.setParam("cov_vxvy", req.cov_vxvy);
      mode_nh.setParam("cov_vyvy", req.cov_vyvy);
    }
    res.success = ok;
    res.message = ok ? "updated" : "failed to update mode params";
    return true;
  }

  bool setMotionModel(phd_msgs::SetMotionModel::Request& req,
                      phd_msgs::SetMotionModel::Response& res) {
    if (req.model_id < 0 || req.model_id > 2) {
      res.success = false;
      res.message = "model_id must be 0 (static), 1 (GRW), or 2 (const-vel)";
      return true;
    }

    std::map<std::string, int> models_param;
    pn_.getParam("motion/motion_models", models_param);
    if (models_param.empty()) {
      ROS_WARN("set_motion_model: motion_models param was empty, creating new map");
    }
    const auto current_it = models_param.find(req.type);
    if (current_it != models_param.end() && current_it->second == req.model_id) {
      res.success = true;
      res.message = "motion model unchanged";
      return true;
    }

    // Get current motion_models map, update the entry, and write back.
    models_param[req.type] = req.model_id;
    pn_.setParam("motion/motion_models", models_param);

    // Deterministic startup path: if this arrives before the first measurement,
    // defer predictor rebuild to measurementCallback so baseline and VLM runs
    // rebuild at the same frame boundary.
    if (last_measurement_seq_ == 0) {
      pending_rebuild_for_pre_measurement_switch_ = true;
      predictor_rebuilt_on_first_measurement_ = false;
      res.success = true;
      res.message = "motion model switched";
      return true;
    }

    // Rebuild the predictor to pick up the new model.
    motion_predictor_.reset(MotionPredictor::ROSInit(ros::NodeHandle(pn_, "motion"), motionSeed()));
    if (!motion_predictor_) {
      res.success = false;
      res.message = "failed to rebuild MotionPredictor";
      return true;
    }

    res.success = true;
    res.message = "motion model switched";
    return true;
  }

  bool setModeTransition(phd_msgs::SetModeTransition::Request& req,
                        phd_msgs::SetModeTransition::Response& res) {
    if (!motion_predictor_) {
      res.success = false;
      res.message = "MotionPredictor not initialized";
      return true;
    }
    const bool ok = motion_predictor_->updateModeTransition(
        req.type, req.mode_priors, req.transition_matrix);
    if (ok) {
      ros::NodeHandle multimode_nh(pn_, "motion/multimode/" + req.type);
      multimode_nh.setParam("mode_priors", req.mode_priors);
      multimode_nh.setParam("transition_matrix", req.transition_matrix);
    }
    res.success = ok;
    res.message = ok ? "updated" : "failed to update mode transition";
    return true;
  }

  void initInternalSwitch() {
    pn_.param("internal_switch/enabled", internal_switch_enabled_, false);
    pn_.param("internal_switch/type", internal_default_type_, std::string("person"));
    pn_.param("internal_switch/log_csv", internal_log_csv_, std::string(""));

    if (!internal_log_csv_.empty()) {
      internal_log_.open(internal_log_csv_, std::ios::out | std::ios::trunc);
      if (!internal_log_.is_open()) {
        ROS_WARN("Failed to open internal_switch log at %s", internal_log_csv_.c_str());
      } else {
        internal_log_ << "time_sec,frame,event_index,action,payload_json,success,message\n";
      }
    }

    loadInternalEventsFromParams();
    if (!internal_switch_enabled_) {
      if (!internal_log_csv_.empty()) {
        ROS_WARN("internal_switch is disabled (internal_switch/enabled=false); events will NOT be applied.");
      }
      return;
    }
    if (internal_events_.empty()) {
      ROS_WARN("internal_switch enabled but 0 events loaded. Expected param: ~internal_switch/events (list).");
      ROS_WARN("Hint: ensure your launch loads scenario YAML under ns=phd_filter/internal_switch or set ~internal_switch/events manually.");
    } else {
      ROS_INFO("internal_switch enabled with %zu events (default type=%s)", internal_events_.size(), internal_default_type_.c_str());
    }
  }

  static bool getXmlRpcStructValue(const XmlRpc::XmlRpcValue& v, const std::string& key, XmlRpc::XmlRpcValue* out) {
    if (v.getType() != XmlRpc::XmlRpcValue::TypeStruct) return false;
    if (!v.hasMember(key)) return false;
    *out = v[key];
    return true;
  }

  static bool getXmlRpcInt(const XmlRpc::XmlRpcValue& v, const std::string& key, int* out) {
    XmlRpc::XmlRpcValue tmp;
    if (!getXmlRpcStructValue(v, key, &tmp)) return false;
    if (tmp.getType() == XmlRpc::XmlRpcValue::TypeInt) {
      *out = static_cast<int>(tmp);
      return true;
    }
    if (tmp.getType() == XmlRpc::XmlRpcValue::TypeDouble) {
      *out = static_cast<int>(static_cast<double>(tmp));
      return true;
    }
    return false;
  }

  static bool getXmlRpcDouble(const XmlRpc::XmlRpcValue& v, const std::string& key, double* out) {
    XmlRpc::XmlRpcValue tmp;
    if (!getXmlRpcStructValue(v, key, &tmp)) return false;
    if (tmp.getType() == XmlRpc::XmlRpcValue::TypeDouble) {
      *out = static_cast<double>(tmp);
      return true;
    }
    if (tmp.getType() == XmlRpc::XmlRpcValue::TypeInt) {
      *out = static_cast<int>(tmp);
      return true;
    }
    return false;
  }

  static bool getXmlRpcString(const XmlRpc::XmlRpcValue& v, const std::string& key, std::string* out) {
    XmlRpc::XmlRpcValue tmp;
    if (!getXmlRpcStructValue(v, key, &tmp)) return false;
    if (tmp.getType() != XmlRpc::XmlRpcValue::TypeString) return false;
    *out = static_cast<std::string>(tmp);
    return true;
  }

  static std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
      switch (c) {
        case '\\': out += "\\\\"; break;
        case '"': out += "\\\""; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default: out += c; break;
      }
    }
    return out;
  }

  static std::string csvEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
      if (c == '"') {
        out += "\"\"";
      } else {
        out += c;
      }
    }
    return out;
  }

  void logInternalEvent(uint32_t frame, int event_index, const std::string& action, const std::string& payload_json, bool ok, const std::string& msg) {
    if (!internal_log_.is_open()) return;
    internal_log_ << std::fixed << std::setprecision(9) << ros::Time::now().toSec() << ','
                  << frame << ','
                  << event_index << ','
                  << action << ','
                  << '"' << csvEscape(payload_json) << '"' << ','
                  << (ok ? "1" : "0") << ','
                  << '"' << csvEscape(msg) << '"'
                  << '\n';
    internal_log_.flush();
  }

  bool applyMotionModelInternal(const std::string& type, int model_id, std::string* message) {
    if (model_id < 0 || model_id > 2) {
      if (message) *message = "invalid model_id";
      return false;
    }
    std::map<std::string, int> models_param;
    pn_.getParam("motion/motion_models", models_param);
    models_param[type] = model_id;
    pn_.setParam("motion/motion_models", models_param);
    motion_predictor_.reset(MotionPredictor::ROSInit(ros::NodeHandle(pn_, "motion"), motionSeed()));
    if (!motion_predictor_) {
      if (message) *message = "failed to rebuild MotionPredictor";
      return false;
    }
    if (message) *message = "motion model switched";
    return true;
  }

  void persistMotionParamsToParamServer(const phd_msgs::MotionParams& params) {
    ros::NodeHandle type_nh(pn_, "motion/" + params.type);
    type_nh.setParam("cov_xx", params.cov_xx);
    type_nh.setParam("cov_xy", params.cov_xy);
    type_nh.setParam("cov_yy", params.cov_yy);
    type_nh.setParam("survival_prob", params.survival_prob);
    type_nh.setParam("survival_dist", params.survival_dist);
    type_nh.setParam("birth_rate", params.birth_rate);
    type_nh.setParam("cov_vxvx", params.cov_vxvx);
    type_nh.setParam("cov_vxvy", params.cov_vxvy);
    type_nh.setParam("cov_vyvy", params.cov_vyvy);
  }

  bool parseMotionParamsFromXmlRpc(const XmlRpc::XmlRpcValue& m, phd_msgs::MotionParams* out, const phd_msgs::MotionParams& defaults) {
    if (!out) return false;
    *out = defaults;
    if (m.getType() != XmlRpc::XmlRpcValue::TypeStruct) return false;

    std::string type;
    if (getXmlRpcString(m, "type", &type)) {
      out->type = type;
    }
    getXmlRpcDouble(m, "cov_xx", &out->cov_xx);
    getXmlRpcDouble(m, "cov_xy", &out->cov_xy);
    getXmlRpcDouble(m, "cov_yy", &out->cov_yy);
    getXmlRpcDouble(m, "survival_prob", &out->survival_prob);
    getXmlRpcDouble(m, "survival_dist", &out->survival_dist);
    getXmlRpcDouble(m, "birth_rate", &out->birth_rate);
    getXmlRpcDouble(m, "cov_vxvx", &out->cov_vxvx);
    getXmlRpcDouble(m, "cov_vxvy", &out->cov_vxvy);
    getXmlRpcDouble(m, "cov_vyvy", &out->cov_vyvy);
    return true;
  }

  phd_msgs::MotionParams loadDefaultsMotionParams() {
    phd_msgs::MotionParams d;
    d.type = internal_default_type_;
    d.cov_xx = d.cov_xy = d.cov_yy = 0.0;
    d.survival_prob = d.survival_dist = 0.0;
    d.birth_rate = 0.0;
    d.cov_vxvx = d.cov_vxvy = d.cov_vyvy = 0.0;

    XmlRpc::XmlRpcValue defaults;
    if (!pn_.getParam("internal_switch/defaults", defaults)) {
      return d;
    }
    if (defaults.getType() != XmlRpc::XmlRpcValue::TypeStruct) {
      ROS_WARN("internal_switch/defaults must be a mapping");
      return d;
    }
    parseMotionParamsFromXmlRpc(defaults, &d, d);
    if (d.type.empty()) d.type = internal_default_type_;
    return d;
  }

  void loadInternalEventsFromParams() {
    internal_events_.clear();
    internal_next_event_idx_ = 0;

    XmlRpc::XmlRpcValue events;
    if (!pn_.getParam("internal_switch/events", events)) {
      return;
    }
    if (events.getType() != XmlRpc::XmlRpcValue::TypeArray) {
      ROS_WARN("internal_switch/events must be a list");
      return;
    }

    const phd_msgs::MotionParams defaults = loadDefaultsMotionParams();
    for (int i = 0; i < events.size(); ++i) {
      const auto& ev = events[i];
      if (ev.getType() != XmlRpc::XmlRpcValue::TypeStruct) {
        ROS_WARN("internal_switch/events[%d] must be a mapping", i);
        continue;
      }

      int frame_i = 0;
      if (!getXmlRpcInt(ev, "frame", &frame_i) || frame_i < 0) {
        // We only support frame-trigger for internal switching.
        continue;
      }

      InternalEvent e;
      e.index = i;
      e.frame = static_cast<uint32_t>(frame_i);
      e.type = internal_default_type_;
      getXmlRpcString(ev, "type", &e.type);

      int model_id = -1;
      if (getXmlRpcInt(ev, "set_motion_model", &model_id) || getXmlRpcInt(ev, "model_id", &model_id)) {
        e.has_model = true;
        e.model_id = model_id;
      }

      XmlRpc::XmlRpcValue params_map;
      if (getXmlRpcStructValue(ev, "set_motion_params", &params_map) || getXmlRpcStructValue(ev, "params", &params_map)) {
        e.has_params = parseMotionParamsFromXmlRpc(params_map, &e.params, defaults);
        if (e.has_params && e.params.type.empty()) {
          e.params.type = e.type.empty() ? internal_default_type_ : e.type;
        }
      }

      // If event didn't specify a type, fall back to defaults.
      if (e.type.empty()) e.type = internal_default_type_;
      if (e.has_params && e.params.type.empty()) e.params.type = e.type;

      if (!e.has_model && !e.has_params) {
        continue;
      }
      internal_events_.push_back(e);
    }

    std::sort(internal_events_.begin(), internal_events_.end(), [](const InternalEvent& a, const InternalEvent& b) {
      return a.frame < b.frame;
    });
  }

  void maybeApplyInternalEvents(uint32_t frame) {
    if (!internal_switch_enabled_) return;
    if (internal_next_event_idx_ >= internal_events_.size()) return;

    while (internal_next_event_idx_ < internal_events_.size() &&
           internal_events_[internal_next_event_idx_].frame <= frame) {
      const InternalEvent& e = internal_events_[internal_next_event_idx_];

      if (e.has_model) {
        std::string msg;
        const bool ok = applyMotionModelInternal(e.type, e.model_id, &msg);
        std::ostringstream payload;
        payload << "{\"type\":\"" << jsonEscape(e.type) << "\",\"model_id\":" << e.model_id << ",\"event_frame\":" << e.frame << "}";
        logInternalEvent(frame, e.index, "set_motion_model", payload.str(), ok, msg);
        if (!ok) {
          ROS_WARN("internal_switch: failed set_motion_model (type=%s model_id=%d) at frame=%u (event_frame=%u): %s",
                   e.type.c_str(), e.model_id, frame, e.frame, msg.c_str());
        } else {
          ROS_INFO("internal_switch: set_motion_model (type=%s model_id=%d) at frame=%u (event_frame=%u)",
                   e.type.c_str(), e.model_id, frame, e.frame);
        }
      }

      if (e.has_params) {
        bool ok = false;
        std::string msg = "updated";
        if (!motion_predictor_) {
          ok = false;
          msg = "MotionPredictor not initialized";
        } else {
          ok = motion_predictor_->updateMotionParams(e.params.type, e.params);
          msg = ok ? "updated" : "failed to update (invalid type or params)";
          if (ok) {
            persistMotionParamsToParamServer(e.params);
          }
        }
        std::ostringstream payload;
        payload << "{\"type\":\"" << jsonEscape(e.params.type) << "\""
                << ",\"cov_xx\":" << e.params.cov_xx
                << ",\"cov_xy\":" << e.params.cov_xy
                << ",\"cov_yy\":" << e.params.cov_yy
                << ",\"survival_prob\":" << e.params.survival_prob
                << ",\"survival_dist\":" << e.params.survival_dist
                << ",\"birth_rate\":" << e.params.birth_rate
                << ",\"cov_vxvx\":" << e.params.cov_vxvx
                << ",\"cov_vxvy\":" << e.params.cov_vxvy
                << ",\"cov_vyvy\":" << e.params.cov_vyvy
                << ",\"event_frame\":" << e.frame << "}";
        logInternalEvent(frame, e.index, "set_motion_params", payload.str(), ok, msg);
        if (!ok) {
          ROS_WARN("internal_switch: failed set_motion_params (type=%s) at frame=%u (event_frame=%u): %s",
                   e.params.type.c_str(), frame, e.frame, msg.c_str());
        } else {
          ROS_INFO("internal_switch: set_motion_params (type=%s) at frame=%u (event_frame=%u)",
                   e.params.type.c_str(), frame, e.frame);
        }
      }

      ++internal_next_event_idx_;
    }
  }

  // Class members
  Params p_;
  boost::scoped_ptr< SensorSim<Measurement, MeasurementSet> > sensor_;
  boost::scoped_ptr<MotionPredictor> motion_predictor_;
  phd_msgs::ParticleArray phd_;
  boost::scoped_ptr<GridMap> map_;
  std::map<std::string, std::shared_ptr<GridMap> > phd_grid_;
	  boost::scoped_ptr<Resampler> resampler_;
	  ros::Time t_now_, t_last_;
	  uint32_t last_measurement_seq_;
    uint32_t last_ospa_frame_;
    std::map<uint32_t, phd_msgs::TargetArray> pending_targets_;

	  ros::NodeHandle n_, pn_;
	  ros::Subscriber measurement_sub_, target_sub_, click_sub_;
	  ros::Publisher phd_pub_, marker_pub_, peak_marker_pub_, processed_frame_pub_, telemetry_pub_;
  std::map<std::string, ros::Publisher> phd_grid_pub_;
  ros::Timer prediction_timer_;
  bool prediction_timer_started_;
  bool predictor_rebuilt_on_first_measurement_;
  bool pending_rebuild_for_pre_measurement_switch_;
  ros::ServiceServer set_motion_params_srv_;
  ros::ServiceServer set_mode_motion_params_srv_;
  ros::ServiceServer set_motion_model_srv_;
  ros::ServiceServer set_mode_transition_srv_;
  int resample_count_;

  std::ofstream save_ospa;
  std::ofstream save_timing_;

  // Internal frame-based switching (deterministic offline experiments).
  bool internal_switch_enabled_;
  std::string internal_default_type_;
  std::string internal_log_csv_;
  std::ofstream internal_log_;
  std::vector<InternalEvent> internal_events_;
  size_t internal_next_event_idx_;
  IntervalTelemetry telemetry_;
};

} // end namespace

#endif
