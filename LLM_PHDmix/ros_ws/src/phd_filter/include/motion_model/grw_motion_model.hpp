#ifndef GRW_MOTION_MODEL_HPP
#define GRW_MOTION_MODEL_HPP

#include <boost/random.hpp>
#include <boost/generator_iterator.hpp>
#include <boost/math/distributions/normal.hpp>

#include <algorithm>
#include <Eigen/Dense>
#include <unsupported/Eigen/MatrixFunctions>  // matrix sqrt

#include <tf/transform_datatypes.h>

#include "motion_model.hpp"
#include "birth_region_support.hpp"

namespace phd {

// Gaussian Random Walk
class GRWMotionModel : public MotionModel {
public:
  struct Params {
    Eigen::Matrix2d cov;          // motion model covariance
    Eigen::Matrix2d cov_sqrt;     // sqrt of motion model covariance
    Eigen::Matrix2d birth_cov;      // birth-process covariance (decoupled from prediction)
    Eigen::Matrix2d birth_cov_sqrt; // sqrt of birth covariance
    double survival_prob;         // probability of target survival
    double survival_dist;         // distance from boundary of maximum survival
    double birth_rate;            // expected number of new targets
    double origin_x;              // origin of environment
    double origin_y;              // origin of environment
    double width;                 // width of environment
    double height;                // height of environment
    std::vector<BirthRegion> birth_regions;
    unsigned int rng_seed = 0;
  };

  GRWMotionModel(const Params& p) : p_(p), rand_(p.rng_seed), uniform_generator_(rand_, uniform_),
    gaussian_generator_(rand_, gaussian_) { }

  static GRWMotionModel* ROSInit(const ros::NodeHandle& n, unsigned int default_seed = 0) {
    GRWMotionModel::Params p;
    int seed = static_cast<int>(default_seed);
    n.param("rng_seed", seed, seed);
    p.rng_seed = static_cast<unsigned int>(seed);

    double cov_xx, cov_xy, cov_yy;
    n.param("cov_xx", cov_xx, 1.0);
    n.param("cov_xy", cov_xy, 0.0);
    n.param("cov_yy", cov_yy, 1.0);

    p.cov(0,0) = cov_xx;
    p.cov(0,1) = p.cov(1,0) = cov_xy;
    p.cov(1,1) = cov_yy;

    if (p.cov.determinant() <= 0.0) {
      ROS_ERROR("GRWMotionModel: Covariance must be positive definite");
    }

    p.cov_sqrt = p.cov.sqrt();

    // Birth covariance defaults to prediction covariance for backward compatibility.
    double birth_cov_xx, birth_cov_xy, birth_cov_yy;
    n.param("birth_cov_xx", birth_cov_xx, cov_xx);
    n.param("birth_cov_xy", birth_cov_xy, cov_xy);
    n.param("birth_cov_yy", birth_cov_yy, cov_yy);

    p.birth_cov(0,0) = birth_cov_xx;
    p.birth_cov(0,1) = p.birth_cov(1,0) = birth_cov_xy;
    p.birth_cov(1,1) = birth_cov_yy;

    if (p.birth_cov.determinant() <= 0.0) {
      ROS_ERROR("GRWMotionModel: Birth covariance must be positive definite");
    }

    p.birth_cov_sqrt = p.birth_cov.sqrt();

    n.param("survival_prob", p.survival_prob, 1.0);
    if (p.survival_prob < 0.0) {
      ROS_ERROR("Survival probability must be in the range [0, 1]");
      p.survival_prob = 0.0;
    } else if (p.survival_prob > 1.0) {
      ROS_ERROR("Survival probability must be in the range [0, 1]");
      p.survival_prob = 1.0;
    }
    n.param("survival_dist", p.survival_dist, 1.0);

    n.param("birth_rate", p.birth_rate, 0.0);

    n.param("origin_x", p.origin_x, 0.0);
    n.param("origin_y", p.origin_y, 0.0);
    n.param("width", p.width, 10.0);
    n.param("height", p.height, 10.0);
    p.birth_regions = loadBirthRegions(n, p.origin_x, p.origin_y, p.width, p.height);

    GRWMotionModel* motion_model = new GRWMotionModel(p);
    return motion_model;
  }

  virtual double survivalProb(const phd_msgs::Particle& x) const {
    // Compute signed distance to the edge of the environment
    double dist = std::min( std::min(x.pose.position.x - p_.origin_x,
                                     p_.origin_x + p_.width - x.pose.position.x),
                            std::min(x.pose.position.y - p_.origin_y,
                                     p_.origin_y + p_.height - x.pose.position.y));

    if (dist < 0.0) {
      // Outisde of environment
      return 0.0;
    } else {
      return p_.survival_prob * std::min(1.0, dist / p_.survival_dist);
    }
  }

  virtual double transitionLikelihood(const phd_msgs::Particle& x,
                                      const phd_msgs::Particle& y) const {
    bool equal = true;
    if (x.pose.position.x == y.pose.position.x &&
        x.pose.position.y == y.pose.position.y) {
      return 1.0;
    } else {
      return 0.0;
    }
  }

  virtual bool particleMotion(const phd_msgs::Particle& x,
                              phd_msgs::Particle* y) {
    // Check if particle survives
    if (uniform_generator_() < survivalProb(x)) {
      // Preserve fields we don't explicitly model (e.g. type, velocity).
      *y = x;

      // Perturb particle position
      Eigen::Vector2d pos;
      pos(0) = gaussian_generator_();
      pos(1) = gaussian_generator_();
      pos = p_.cov_sqrt * pos;

      y->pose.position.x = x.pose.position.x + pos(0);
      y->pose.position.y = x.pose.position.y + pos(1);

      return true;
    } else {
      // Particle dies, so return false
      y = NULL;
      return false;
    }
  }

  virtual double birthPHD(const phd_msgs::Particle& x) const {
    const double density = birthSpatialDensity(p_.birth_regions, x.pose.position.x, x.pose.position.y);
    return density > 0.0 ? birthRate() * density : 0.0;
  }

  virtual double birthRate(void) const {
    return p_.birth_rate;
  }

  virtual void particleBirth(phd_msgs::Particle* x) {
    if (birthRate() > 0.0) {
      Eigen::Vector2d pos;
      pos(0) = gaussian_generator_();
      pos(1) = gaussian_generator_();
      pos = p_.birth_cov_sqrt * pos;

      double base_x = p_.origin_x;
      double base_y = p_.origin_y;
      sampleBirthPosition(p_.birth_regions, &uniform_generator_, &base_x, &base_y);
      x->pose.position.x = base_x + pos(0);
      x->pose.position.y = base_y + pos(1);

      // Keep births inside environment bounds.
      x->pose.position.x = std::max(p_.origin_x, std::min(p_.origin_x + p_.width, x->pose.position.x));
      x->pose.position.y = std::max(p_.origin_y, std::min(p_.origin_y + p_.height, x->pose.position.y));
      x->pose.orientation = tf::createQuaternionMsgFromYaw(2.0 * M_PI * uniform_generator_());
    } else {
      x = NULL;
    }
  }

  virtual bool updateParams(const phd_msgs::MotionParams& params) {
    Eigen::Matrix2d cov;
    cov(0,0) = params.cov_xx;
    cov(0,1) = cov(1,0) = params.cov_xy;
    cov(1,1) = params.cov_yy;

    if (cov.determinant() <= 0.0) {
      ROS_WARN("GRWMotionModel: update rejected, covariance not PD");
      return false;
    }

    p_.cov = cov;
    p_.cov_sqrt = p_.cov.sqrt();

    p_.survival_prob = std::max(0.0, std::min(1.0, params.survival_prob));
    p_.survival_dist = params.survival_dist;
    p_.birth_rate = params.birth_rate;
    return true;
  }

private:
  typedef boost::mt19937 RANDType;
  typedef boost::uniform_01<> Uniform;
  typedef boost::normal_distribution<> Gaussian;

  // Class members
  Params p_;

  RANDType rand_;
  Uniform uniform_;
  Gaussian gaussian_;
  boost::variate_generator<RANDType, Uniform > uniform_generator_;
  boost::variate_generator<RANDType, Gaussian > gaussian_generator_;
};

} // end namespace

#endif
