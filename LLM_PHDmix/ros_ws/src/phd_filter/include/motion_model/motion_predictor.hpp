#ifndef MOTION_PREDICTOR_HPP
#define MOTION_PREDICTOR_HPP

#include <map>
#include <string>
#include <vector>

#include <boost/scoped_ptr.hpp>
#include <boost/random.hpp>

#include <phd_msgs/ParticleArray.h>
#include <phd_msgs/MotionParams.h>

#include <motion_model/static_motion_model.hpp>
#include <motion_model/grw_motion_model.hpp>
#include <motion_model/const_vel_motion_model.hpp>

namespace phd {

class MotionPredictor {
public:
  struct MultiModeTypeParams {
    std::vector<int> model_ids;
    std::vector<double> mode_priors;
    std::vector<double> transition_matrix;
  };

  struct Params {
    std::map<std::string, int> motion_models;
    std::map<std::string, MultiModeTypeParams> multimode_types;
    unsigned int rng_seed = 0;
      // type of motion model
      // 0 = static (default)
      // 1 = Gaussian random walk
      // 2 = Constant velocity
  };

  // Constructor
  MotionPredictor(
      const Params& p,
      std::map<std::string, MotionModel*> motion_models,
      std::map<std::string, std::map<int, MotionModel*> > multimode_motion_models);

  // Destructor
  ~MotionPredictor() { }

  const Params& getParams(void) { return p_; }

  // ROSInit
  // Return a pointer to a new PHDFilter constructed from ROS parameters
  static MotionPredictor* ROSInit(const ros::NodeHandle& n, unsigned int default_seed = 0);

  // predict
  // PHD prediction function
  void predict(phd_msgs::ParticleArray* phd, int num_particles_birth = -1);

  // updateParticle
  // Update an individual particle
  bool updateParticle(phd_msgs::Particle* p);

  // birthParticles
  // Draw particles from birth PHD
  void birthParticles(phd_msgs::ParticleArray* pa, int num_particles = -1);
  // Draw particles from birth PHD for one semantic type only.
  void birthParticlesForType(phd_msgs::ParticleArray* pa, const std::string& type, int num_particles = -1);

  MotionModel* getMotionModel(const std::string& s) { return models_[s].model.get(); }
  bool updateMotionParams(const std::string& type, const phd_msgs::MotionParams& params);
  bool updateModeMotionParams(const std::string& type,
                              int model_id,
                              const phd_msgs::MotionParams& params);
  bool updateModeTransition(const std::string& type,
                           const std::vector<double>& mode_priors,
                           const std::vector<double>& transition_matrix);

private:
  typedef boost::mt19937 RANDType;
  typedef boost::poisson_distribution<> Poisson;
  typedef boost::uniform_01<> Uniform;
  
  struct MotionModelGen {
    boost::scoped_ptr<MotionModel> model;
    boost::scoped_ptr<Poisson> poisson;
    boost::scoped_ptr<boost::variate_generator<RANDType, Poisson > > poisson_generator;
  };

  struct MultiModeTypeConfig {
    std::vector<int> model_ids;
    std::vector<double> mode_priors;
    std::vector<double> transition_matrix;
    std::map<int, MotionModelGen> models;
  };

  void initGenerator(MotionModelGen* gen);
  bool multiModeEnabledForType(const std::string& type) const;
  const MultiModeTypeConfig* findMultiModeConfig(const std::string& type) const;
  MultiModeTypeConfig* findMultiModeConfig(const std::string& type);
  int sampleDiscrete(const std::vector<double>& probs);
  int sampleNextMode(const MultiModeTypeConfig& cfg, int current_model_id);
  double birthRateForType(const std::string& type) const;
  bool updateParticleMultiMode(phd_msgs::Particle* p, MultiModeTypeConfig* cfg);
  void birthParticlesForMultiModeType(phd_msgs::ParticleArray* pa,
                                const std::string& type,
                                MultiModeTypeConfig* cfg,
                                int num_particles = -1);
  static std::vector<double> normalizeProbs(const std::vector<double>& probs, size_t expected_size);

  // Class members
  Params p_;
  std::map<std::string, MotionModelGen> models_;
  std::map<std::string, MultiModeTypeConfig> multimode_types_;

  RANDType rand_;
  Uniform uniform_;
  boost::variate_generator<RANDType, Uniform > uniform_generator_;
};

} // end namespace

#endif
