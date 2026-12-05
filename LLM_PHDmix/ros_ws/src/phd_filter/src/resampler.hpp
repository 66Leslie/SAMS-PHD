#ifndef RESAMPLER_HPP
#define RESAMPLER_HPP

#include <boost/random.hpp>
#include <boost/generator_iterator.hpp>

#include <ros/ros.h>
#include <phd_msgs/ParticleArray.h>

namespace phd {

class Resampler {
protected:
  // Class members
  typedef boost::mt19937 RANDType;
  typedef boost::uniform_01<> Uniform;
  typedef boost::normal_distribution<> Gaussian;

  RANDType rand_;
  Uniform uniform_;
  boost::variate_generator<RANDType, Uniform > uniform_generator_;

public:
  // Constructor
  explicit Resampler(unsigned int rng_seed = 0) : rand_(rng_seed), uniform_generator_(rand_, uniform_) { }

  // resample
  virtual void resample(phd_msgs::ParticleArray* p,
    size_t num_particles_max = std::numeric_limits<size_t>::max()) = 0;
};


class ResamplerNull : public Resampler {
public:
  explicit ResamplerNull(unsigned int rng_seed = 0) : Resampler(rng_seed) { }
  static ResamplerNull* ROSInit(const ros::NodeHandle& n, unsigned int default_seed = 0) {
    int seed = static_cast<int>(default_seed);
    n.param("rng_seed", seed, seed);
    ResamplerNull* resampler = new ResamplerNull(static_cast<unsigned int>(seed));
    return resampler;
  }

  void resample(phd_msgs::ParticleArray* p,
      size_t num_particles_max = std::numeric_limits<size_t>::max()) {
  }
};


class ResamplerStandard : public Resampler {
public:
  explicit ResamplerStandard(unsigned int rng_seed = 0) : Resampler(rng_seed) { }
  static ResamplerStandard* ROSInit(const ros::NodeHandle& n, unsigned int default_seed = 0) {
    int seed = static_cast<int>(default_seed);
    n.param("rng_seed", seed, seed);
    ResamplerStandard* resampler = new ResamplerStandard(static_cast<unsigned int>(seed));
    return resampler;
  }

  void resample(phd_msgs::ParticleArray* p,
      size_t num_particles_max = std::numeric_limits<size_t>::max()) {
    std::vector<phd_msgs::Particle> p_in(p->particles);
    p->particles.clear();
    if (p_in.empty() || num_particles_max == 0) {
      return;
    }

    double w_total = 0.0;
    for (size_t i = 0; i < p_in.size(); ++i) {
      w_total += p_in[i].w;
    }
    if (w_total <= 0.0) {
      return;
    }

    // Draw samples
    std::list<double> samples;
    size_t n = std::min(p_in.size(), num_particles_max);
    if (n == 0) {
      return;
    }
    for (size_t i = 0; i < n; ++i) {
      samples.push_back(w_total * uniform_generator_());
    }
    samples.sort();

    // Find sample indices
    std::vector<phd_msgs::Particle>::const_iterator it = p_in.begin();
    double c = it->w;
    while (!samples.empty()) {
      while (samples.front() > c) {
        ++it;
        if (it == p_in.end()) {
          break;
        }
        c += it->w;
      }
      if (it == p_in.end()) {
        break;
      }
      p->particles.push_back(*it);
      p->particles.back().w = w_total / static_cast<double>(n);
      samples.pop_front();
    }
  }
};


class ResamplerLowVar : public Resampler {
public:
  explicit ResamplerLowVar(unsigned int rng_seed = 0) : Resampler(rng_seed) { }
  static ResamplerLowVar* ROSInit(const ros::NodeHandle& n, unsigned int default_seed = 0) {
    int seed = static_cast<int>(default_seed);
    n.param("rng_seed", seed, seed);
    ResamplerLowVar* resampler = new ResamplerLowVar(static_cast<unsigned int>(seed));
    return resampler;
  }

  void resample(phd_msgs::ParticleArray* p,
      size_t num_particles_max = std::numeric_limits<size_t>::max()) {
    std::vector<phd_msgs::Particle> p_in(p->particles);
    p->particles.clear();
    if (p_in.empty() || num_particles_max == 0) {
      return;
    }

    double w_total = 0.0;
    for (size_t i = 0; i < p_in.size(); ++i) {
      w_total += p_in[i].w;
    }
    if (w_total <= 0.0) {
      return;
    }

    // Draw sample
    size_t n = std::min(p_in.size(), num_particles_max);
    if (n == 0) {
      return;
    }
    double step = w_total / static_cast<double>(n);
    double r = uniform_generator_() * step;

    // Find sample indices
    std::vector<phd_msgs::Particle>::const_iterator it = p_in.begin();
    double c = it->w;
    for (size_t i = 0; i < n; ++i) {
      while (r > c) {
        ++it;
        if (it == p_in.end()) {
          break;
        }
        c += it->w;
      }
      if (it == p_in.end()) {
        break;
      }
      p->particles.push_back(*it);
      p->particles.back().w = w_total / static_cast<double>(n);

      r += step;
    }
  }
};

} // end namespace

#endif
