#ifndef STATIC_MOTION_MODEL_HPP
#define STATIC_MOTION_MODEL_HPP

#include <boost/random.hpp>

#include "motion_model.hpp"
#include "birth_region_support.hpp"

namespace phd {

class StaticMotionModel : public MotionModel {
public:
  struct Params {
    double survival_prob;
    double birth_rate;
    double origin_x;
    double origin_y;
    double width;
    double height;
    std::vector<BirthRegion> birth_regions;
    unsigned int rng_seed = 0;
  };

  StaticMotionModel(const Params& p) : p_(p), rand_(p.rng_seed), uniform_generator_(rand_, uniform_) { }

  static StaticMotionModel* ROSInit(const ros::NodeHandle& n, unsigned int default_seed = 0) {
    StaticMotionModel::Params p;
    int seed = static_cast<int>(default_seed);
    n.param("rng_seed", seed, seed);
    p.rng_seed = static_cast<unsigned int>(seed);
    n.param("survival_prob", p.survival_prob, 1.0);
    if (p.survival_prob < 0.0) {
      ROS_ERROR("StaticMotionModel: survival_prob must be in [0,1]");
      p.survival_prob = 0.0;
    } else if (p.survival_prob > 1.0) {
      ROS_ERROR("StaticMotionModel: survival_prob must be in [0,1]");
      p.survival_prob = 1.0;
    }
    n.param("birth_rate", p.birth_rate, 0.0);
    n.param("origin_x", p.origin_x, 0.0);
    n.param("origin_y", p.origin_y, 0.0);
    n.param("width", p.width, 10.0);
    n.param("height", p.height, 10.0);
    p.birth_regions = loadBirthRegions(n, p.origin_x, p.origin_y, p.width, p.height);
    StaticMotionModel* motion_model = new StaticMotionModel(p);
    return motion_model;
  }

  virtual double survivalProb(const phd_msgs::Particle& x) const {
    const bool inside = p_.origin_x <= x.pose.position.x &&
                        x.pose.position.x <= p_.origin_x + p_.width &&
                        p_.origin_y <= x.pose.position.y &&
                        x.pose.position.y <= p_.origin_y + p_.height;
    return inside ? p_.survival_prob : 0.0;
  }

  virtual double transitionLikelihood(const phd_msgs::Particle& x,
                                      const phd_msgs::Particle& y) const {
    if (x.pose.position.x == y.pose.position.x &&
        x.pose.position.y == y.pose.position.y &&
        x.pose.position.z == y.pose.position.z) {
      return 1.0;
    } else {
      return 0.0;
    }
  }

  virtual bool particleMotion(const phd_msgs::Particle& x,
                              phd_msgs::Particle* y) {
    *y = x;
    return true;
  }

  virtual double birthPHD(const phd_msgs::Particle& x) const {
    const double density = birthSpatialDensity(p_.birth_regions, x.pose.position.x, x.pose.position.y);
    if (density <= 0.0) {
      return 0.0;
    }
    return p_.birth_rate * density;
  }

  virtual double birthRate(void) const {
    return p_.birth_rate;
  }

  virtual void particleBirth(phd_msgs::Particle* x) {
    if (x == NULL) {
      return;
    }
    sampleBirthPosition(p_.birth_regions, &uniform_generator_, &x->pose.position.x, &x->pose.position.y);
    x->pose.position.z = 0.0;
    x->pose.orientation.w = 1.0;
  }

  virtual bool updateParams(const phd_msgs::MotionParams& params) {
    if (params.survival_prob < 0.0 || params.survival_prob > 1.0) {
      return false;
    }
    p_.survival_prob = params.survival_prob;
    p_.birth_rate = params.birth_rate;
    return true;
  }

private:
  typedef boost::mt19937 RANDType;
  Params p_;
  RANDType rand_;
  boost::uniform_real<> uniform_;
  boost::variate_generator<RANDType, boost::uniform_real<> > uniform_generator_;

};

} // end namespace

#endif
