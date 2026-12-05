#include <algorithm>
#include <cmath>
#include <numeric>
#include <sstream>
#include <vector>

#include <xmlrpcpp/XmlRpcValue.h>

#include <motion_model/motion_predictor.hpp>

namespace {

double xmlRpcNumber(const XmlRpc::XmlRpcValue& value, double fallback) {
  if (value.getType() == XmlRpc::XmlRpcValue::TypeDouble) {
    return static_cast<double>(value);
  }
  if (value.getType() == XmlRpc::XmlRpcValue::TypeInt) {
    return static_cast<int>(value);
  }
  return fallback;
}

bool xmlRpcBool(const XmlRpc::XmlRpcValue& value, bool fallback) {
  if (value.getType() == XmlRpc::XmlRpcValue::TypeBoolean) {
    return static_cast<bool>(value);
  }
  if (value.getType() == XmlRpc::XmlRpcValue::TypeInt) {
    return static_cast<int>(value) != 0;
  }
  return fallback;
}

std::vector<int> xmlRpcIntArray(const XmlRpc::XmlRpcValue& value) {
  std::vector<int> out;
  if (value.getType() != XmlRpc::XmlRpcValue::TypeArray) {
    return out;
  }
  out.reserve(value.size());
  for (int i = 0; i < value.size(); ++i) {
    if (value[i].getType() == XmlRpc::XmlRpcValue::TypeInt) {
      out.push_back(static_cast<int>(value[i]));
    } else if (value[i].getType() == XmlRpc::XmlRpcValue::TypeDouble) {
      out.push_back(static_cast<int>(std::round(static_cast<double>(value[i]))));
    }
  }
  return out;
}

std::vector<double> xmlRpcDoubleArray(const XmlRpc::XmlRpcValue& value) {
  std::vector<double> out;
  if (value.getType() != XmlRpc::XmlRpcValue::TypeArray) {
    return out;
  }
  out.reserve(value.size());
  for (int i = 0; i < value.size(); ++i) {
    out.push_back(xmlRpcNumber(value[i], 0.0));
  }
  return out;
}

std::vector<double> normalizeProbVector(const std::vector<double>& probs, size_t expected_size) {
  std::vector<double> out = probs;
  if (expected_size == 0) {
    return {};
  }
  if (out.size() != expected_size) {
    out.assign(expected_size, 1.0 / static_cast<double>(expected_size));
    return out;
  }
  double sum = 0.0;
  for (double& v : out) {
    if (!std::isfinite(v) || v < 0.0) {
      v = 0.0;
    }
    sum += v;
  }
  if (sum <= 0.0) {
    out.assign(expected_size, 1.0 / static_cast<double>(expected_size));
    return out;
  }
  for (double& v : out) {
    v /= sum;
  }
  return out;
}

phd::MotionModel* createMotionModel(int model_id, const ros::NodeHandle& nh, unsigned int rng_seed = 0) {
  switch (model_id) {
    case 0:
      return phd::StaticMotionModel::ROSInit(nh, rng_seed);
    case 1:
      return phd::GRWMotionModel::ROSInit(nh, rng_seed);
    case 2:
      return phd::ConstVelMotionModel::ROSInit(nh, rng_seed);
    default:
      ROS_WARN("MotionPredictor: unknown model_id=%d, falling back to static", model_id);
      return phd::StaticMotionModel::ROSInit(nh, rng_seed);
  }
}

std::vector<double> normalizeTransitionRows(const std::vector<double>& values, size_t rows) {
  std::vector<double> out(rows * rows, 0.0);
  if (rows == 0) {
    return out;
  }
  if (values.size() != rows * rows) {
    for (size_t i = 0; i < rows; ++i) {
      out[i * rows + i] = 1.0;
    }
    return out;
  }
  for (size_t r = 0; r < rows; ++r) {
    std::vector<double> row(values.begin() + static_cast<long>(r * rows),
                            values.begin() + static_cast<long>((r + 1) * rows));
    row = normalizeProbVector(row, rows);
    for (size_t c = 0; c < rows; ++c) {
      out[r * rows + c] = row[c];
    }
  }
  return out;
}

}  // namespace

namespace phd {

MotionPredictor::MotionPredictor(
    const Params& p,
    std::map<std::string, MotionModel*> motion_models,
    std::map<std::string, std::map<int, MotionModel*> > multimode_motion_models)
    : p_(p), rand_(p.rng_seed), uniform_(), uniform_generator_(rand_, uniform_) {
  for (const auto& m : p.motion_models) {
    models_[m.first].model.reset(motion_models[m.first]);
    initGenerator(&models_[m.first]);
  }

  for (const auto& kv : p.multimode_types) {
    MultiModeTypeConfig cfg;
    cfg.model_ids = kv.second.model_ids;
    cfg.mode_priors = normalizeProbs(kv.second.mode_priors, cfg.model_ids.size());
    cfg.transition_matrix = normalizeTransitionRows(kv.second.transition_matrix, cfg.model_ids.size());
    const auto mm_it = multimode_motion_models.find(kv.first);
    if (mm_it != multimode_motion_models.end()) {
      for (const auto& mm : mm_it->second) {
        cfg.models[mm.first].model.reset(mm.second);
        initGenerator(&cfg.models[mm.first]);
      }
    }
    multimode_types_[kv.first] = std::move(cfg);
  }
}

void MotionPredictor::initGenerator(MotionModelGen* gen) {
  if (!gen || !gen->model) {
    return;
  }
  if (gen->model->birthRate() > 0.0) {
    gen->poisson.reset(new Poisson(gen->model->birthRate()));
    gen->poisson_generator.reset(
        new boost::variate_generator<RANDType, Poisson >(rand_, *(gen->poisson)));
  } else {
    gen->poisson.reset();
    gen->poisson_generator.reset();
  }
}

bool MotionPredictor::multiModeEnabledForType(const std::string& type) const {
  const auto it = multimode_types_.find(type);
  return it != multimode_types_.end() && !it->second.model_ids.empty();
}

const MotionPredictor::MultiModeTypeConfig* MotionPredictor::findMultiModeConfig(const std::string& type) const {
  const auto it = multimode_types_.find(type);
  return it == multimode_types_.end() ? nullptr : &it->second;
}

MotionPredictor::MultiModeTypeConfig* MotionPredictor::findMultiModeConfig(const std::string& type) {
  const auto it = multimode_types_.find(type);
  return it == multimode_types_.end() ? nullptr : &it->second;
}

std::vector<double> MotionPredictor::normalizeProbs(const std::vector<double>& probs, size_t expected_size) {
  std::vector<double> out = probs;
  if (expected_size == 0) {
    return {};
  }
  if (out.size() != expected_size) {
    out.assign(expected_size, 1.0 / static_cast<double>(expected_size));
    return out;
  }
  double sum = 0.0;
  for (double& v : out) {
    if (!std::isfinite(v) || v < 0.0) {
      v = 0.0;
    }
    sum += v;
  }
  if (sum <= 0.0) {
    out.assign(expected_size, 1.0 / static_cast<double>(expected_size));
    return out;
  }
  for (double& v : out) {
    v /= sum;
  }
  return out;
}

int MotionPredictor::sampleDiscrete(const std::vector<double>& probs) {
  if (probs.empty()) {
    return -1;
  }
  const double u = uniform_generator_();
  double cdf = 0.0;
  for (size_t i = 0; i < probs.size(); ++i) {
    cdf += probs[i];
    if (u <= cdf || i + 1 == probs.size()) {
      return static_cast<int>(i);
    }
  }
  return static_cast<int>(probs.size() - 1);
}

int MotionPredictor::sampleNextMode(const MultiModeTypeConfig& cfg, int current_model_id) {
  if (cfg.model_ids.empty()) {
    return -1;
  }
  auto it = std::find(cfg.model_ids.begin(), cfg.model_ids.end(), current_model_id);
  if (it == cfg.model_ids.end()) {
    const int idx = sampleDiscrete(cfg.mode_priors);
    return cfg.model_ids[std::max(0, idx)];
  }
  const size_t row = static_cast<size_t>(std::distance(cfg.model_ids.begin(), it));
  std::vector<double> probs(
      cfg.transition_matrix.begin() + static_cast<long>(row * cfg.model_ids.size()),
      cfg.transition_matrix.begin() + static_cast<long>((row + 1) * cfg.model_ids.size()));
  const int idx = sampleDiscrete(probs);
  return cfg.model_ids[std::max(0, idx)];
}

double MotionPredictor::birthRateForType(const std::string& type) const {
  const auto* cfg = findMultiModeConfig(type);
  if (cfg) {
    double total = 0.0;
    for (size_t i = 0; i < cfg->model_ids.size(); ++i) {
      const auto mm_it = cfg->models.find(cfg->model_ids[i]);
      if (mm_it == cfg->models.end() || !mm_it->second.model) {
        continue;
      }
      total += cfg->mode_priors[i] * mm_it->second.model->birthRate();
    }
    return total;
  }
  const auto it = models_.find(type);
  if (it == models_.end() || !it->second.model) {
    return 0.0;
  }
  return it->second.model->birthRate();
}

bool MotionPredictor::updateParticleMultiMode(phd_msgs::Particle* p, MultiModeTypeConfig* cfg) {
  if (!p || !cfg) {
    return false;
  }
  const int next_model_id = sampleNextMode(*cfg, p->motion_model_id);
  const auto it = cfg->models.find(next_model_id);
  if (it == cfg->models.end() || !it->second.model) {
    ROS_ERROR("MotionPredictor: no multi-mode motion model for type '%s' model_id=%d", p->type.c_str(), next_model_id);
    return false;
  }
  phd_msgs::Particle p_out;
  const bool survival = it->second.model->particleMotion(*p, &p_out);
  if (survival) {
    p_out.type = p->type;
    p_out.motion_model_id = next_model_id;
    *p = p_out;
  }
  return survival;
}

void MotionPredictor::birthParticlesForMultiModeType(phd_msgs::ParticleArray* pa,
                                               const std::string& type,
                                               MultiModeTypeConfig* cfg,
                                               int num_particles /* = -1 */) {
  if (!pa || !cfg || cfg->model_ids.empty()) {
    return;
  }
  const double total_birth_rate = birthRateForType(type);
  if (total_birth_rate <= 0.0) {
    return;
  }

  int n = 0;
  if (num_particles == -1) {
    n = static_cast<int>(std::round(total_birth_rate));
  } else {
    n = std::max(0, num_particles);
  }
  if (n <= 0) {
    return;
  }

  const std::vector<double> priors = normalizeProbs(cfg->mode_priors, cfg->model_ids.size());
  for (int i = 0; i < n; ++i) {
    const int idx = sampleDiscrete(priors);
    if (idx < 0 || static_cast<size_t>(idx) >= cfg->model_ids.size()) {
      continue;
    }
    const int model_id = cfg->model_ids[static_cast<size_t>(idx)];
    auto mm_it = cfg->models.find(model_id);
    if (mm_it == cfg->models.end() || !mm_it->second.model) {
      continue;
    }
    phd_msgs::Particle p;
    mm_it->second.model->particleBirth(&p);
    p.type = type;
    p.motion_model_id = model_id;
    p.w = total_birth_rate / static_cast<double>(n);
    pa->particles.push_back(p);
  }
}

// ROSInit
// Return a pointer to a new PHDFilter constructed from ROS parameters
MotionPredictor* MotionPredictor::ROSInit(const ros::NodeHandle& n, unsigned int default_seed) {
  MotionPredictor::Params p;
  int seed = static_cast<int>(default_seed);
  n.param("rng_seed", seed, seed);
  p.rng_seed = static_cast<unsigned int>(seed);
  unsigned int sub_idx = 1;
  auto nextSubSeed = [&]() -> unsigned int {
    if (p.rng_seed == 0u) {
      return 0u;
    }
    return p.rng_seed * 1009u + (sub_idx++);
  };

  n.getParam("motion_models", p.motion_models);
  if (p.motion_models.empty()) {
    ROS_WARN("MotionPredictor: no motion_models param found, defaulting to {person: GRW}");
    p.motion_models["person"] = 1;
  }

  std::map<std::string, MotionModel*> motion_models;
  for (const auto& m : p.motion_models) {
    motion_models[m.first] = createMotionModel(m.second, ros::NodeHandle(n, m.first), nextSubSeed());
  }

  std::map<std::string, std::map<int, MotionModel*> > multimode_motion_models;
  XmlRpc::XmlRpcValue multimode_cfg;
  if (n.getParam("multimode", multimode_cfg) && multimode_cfg.getType() == XmlRpc::XmlRpcValue::TypeStruct) {
    for (auto it = multimode_cfg.begin(); it != multimode_cfg.end(); ++it) {
      const std::string type = static_cast<std::string>(it->first);
      const auto& cfg_xml = it->second;
      if (cfg_xml.getType() != XmlRpc::XmlRpcValue::TypeStruct) {
        continue;
      }
      if (cfg_xml.hasMember("enabled") && !xmlRpcBool(cfg_xml["enabled"], true)) {
        continue;
      }

      std::vector<int> model_ids;
      std::vector<double> mode_priors;
      std::vector<double> transition_matrix;
      if (cfg_xml.hasMember("model_ids")) {
        model_ids = xmlRpcIntArray(cfg_xml["model_ids"]);
      }
      if (cfg_xml.hasMember("mode_priors")) {
        mode_priors = xmlRpcDoubleArray(cfg_xml["mode_priors"]);
      }
      if (cfg_xml.hasMember("transition_matrix")) {
        transition_matrix = xmlRpcDoubleArray(cfg_xml["transition_matrix"]);
      }
      if (model_ids.empty()) {
        ROS_WARN("MotionPredictor: multimode/%s enabled but model_ids empty; skipping", type.c_str());
        continue;
      }

      MultiModeTypeParams params;
      params.model_ids = model_ids;
      params.mode_priors = mode_priors;
      params.transition_matrix = transition_matrix;
      p.multimode_types[type] = params;

      for (int model_id : model_ids) {
        std::ostringstream ns_name;
        ns_name << type << "/mode_" << model_id;
        ros::NodeHandle mode_nh(n, ns_name.str());
        ros::NodeHandle fallback_nh(n, type);
        const bool has_mode_specific =
            mode_nh.hasParam("motion_model") || mode_nh.hasParam("cov_xx") || mode_nh.hasParam("birth_rate");
        multimode_motion_models[type][model_id] =
            createMotionModel(model_id, has_mode_specific ? mode_nh : fallback_nh, nextSubSeed());
      }
      ROS_INFO("MotionPredictor: multi-mode enabled for type=%s with %zu modes", type.c_str(), model_ids.size());
    }
  }

  MotionPredictor* motion_predictor = new MotionPredictor(p, motion_models, multimode_motion_models);
  return motion_predictor;
}

// predict
// PHD prediction function
void MotionPredictor::predict(phd_msgs::ParticleArray* phd,
                              int num_particles_birth /* = -1 */) {
  std::vector<phd_msgs::Particle>::iterator it = phd->particles.begin();
  while (it != phd->particles.end()) {
    bool survival = false;
    if (multiModeEnabledForType(it->type)) {
      MultiModeTypeConfig* cfg = findMultiModeConfig(it->type);
      survival = updateParticleMultiMode(&(*it), cfg);
    } else {
      survival = updateParticle(&(*it));
    }
    if (survival) {
      ++it;
    } else {
      it = phd->particles.erase(it);
    }
  }

  if (num_particles_birth > 0) {
    birthParticles(phd, num_particles_birth);
  }
}

// updateParticle
// Update an individual particle
bool MotionPredictor::updateParticle(phd_msgs::Particle* p) {
  if (p->type.empty() && models_.size() == 1) {
    p->type = models_.begin()->first;
  }
  auto it = models_.find(p->type);
  if (it == models_.end() || !it->second.model) {
    ROS_ERROR("MotionPredictor: no motion model for type '%s'", p->type.c_str());
    return false;
  }

  if (p->motion_model_id <= 0) {
    const auto param_it = p_.motion_models.find(p->type);
    if (param_it != p_.motion_models.end()) {
      p->motion_model_id = param_it->second;
    }
  }

  phd_msgs::Particle p_out;
  bool survival = it->second.model->particleMotion(*p, &p_out);
  if (survival) {
    p_out.motion_model_id = p->motion_model_id;
    *p = p_out;
  }
  return survival;
}

// birthParticles
// Draw particles from birth PHD
void MotionPredictor::birthParticles(phd_msgs::ParticleArray* pa,
                                     int num_particles /* = -1 */) {
  double total = 0.0;
  for (const auto& m : p_.motion_models) {
    total += birthRateForType(m.first);
  }
  if (total <= 0.0) {
    return;
  }

  std::map<std::string, double> num;
  for (const auto& m : p_.motion_models) {
    const double br = birthRateForType(m.first);
    if (br > 0.0) {
      num[m.first] =
          (num_particles == -1) ? std::round(br) : std::round(num_particles * br / total);
    } else {
      num[m.first] = 0.0;
    }
  }

  for (const auto& m : p_.motion_models) {
    if (num[m.first] <= 0.0) {
      continue;
    }
    if (multiModeEnabledForType(m.first)) {
      MultiModeTypeConfig* cfg = findMultiModeConfig(m.first);
      birthParticlesForMultiModeType(pa, m.first, cfg, static_cast<int>(num[m.first]));
      continue;
    }
    auto model_it = models_.find(m.first);
    if (model_it == models_.end() || !model_it->second.model) {
      continue;
    }
    for (int i = 0; i < static_cast<int>(num[m.first]); ++i) {
      phd_msgs::Particle p;
      model_it->second.model->particleBirth(&p);
      p.w = model_it->second.model->birthRate() / num[m.first];
      p.type = m.first;
      p.motion_model_id = m.second;
      pa->particles.push_back(p);
    }
  }
}

void MotionPredictor::birthParticlesForType(phd_msgs::ParticleArray* pa,
                                            const std::string& type,
                                            int num_particles /* = -1 */) {
  if (multiModeEnabledForType(type)) {
    MultiModeTypeConfig* cfg = findMultiModeConfig(type);
    birthParticlesForMultiModeType(pa, type, cfg, num_particles);
    return;
  }

  auto it = models_.find(type);
  if (it == models_.end() || !it->second.model) {
    ROS_WARN_THROTTLE(2.0, "MotionPredictor: no motion model for type '%s' in birthParticlesForType", type.c_str());
    return;
  }
  const double br = it->second.model->birthRate();
  if (br <= 0.0) {
    return;
  }

  int n = 0;
  if (num_particles == -1) {
    if (it->second.poisson_generator) {
      n = static_cast<int>((*it->second.poisson_generator)());
    }
  } else {
    n = std::max(0, num_particles);
  }
  if (n <= 0) {
    return;
  }

  for (int i = 0; i < n; ++i) {
    phd_msgs::Particle p;
    it->second.model->particleBirth(&p);
    p.w = br / static_cast<double>(n);
    p.type = type;
    const auto param_it = p_.motion_models.find(type);
    p.motion_model_id = (param_it == p_.motion_models.end()) ? 0 : param_it->second;
    pa->particles.push_back(p);
  }
}

bool MotionPredictor::updateMotionParams(const std::string& type,
                                         const phd_msgs::MotionParams& params) {
  auto it = models_.find(type);
  if (it == models_.end()) {
    ROS_WARN("MotionPredictor: no motion model for type %s", type.c_str());
    return false;
  }

  bool ok = it->second.model->updateParams(params);
  if (!ok) {
    return false;
  }

  initGenerator(&it->second);
  return true;
}

bool MotionPredictor::updateModeMotionParams(const std::string& type,
                                             int model_id,
                                             const phd_msgs::MotionParams& params) {
  MultiModeTypeConfig* cfg = findMultiModeConfig(type);
  if (!cfg) {
    ROS_WARN("MotionPredictor: no multimodel config for type %s", type.c_str());
    return false;
  }

  const auto mode_it = cfg->models.find(model_id);
  if (mode_it == cfg->models.end()) {
    ROS_WARN("MotionPredictor: type=%s has no model_id=%d", type.c_str(), model_id);
    return false;
  }

  bool ok = mode_it->second.model->updateParams(params);
  if (!ok) {
    return false;
  }

  initGenerator(&mode_it->second);
  return true;
}

bool MotionPredictor::updateModeTransition(const std::string& type,
                                          const std::vector<double>& mode_priors,
                                          const std::vector<double>& transition_matrix) {
  MultiModeTypeConfig* cfg = findMultiModeConfig(type);
  if (!cfg) {
    ROS_WARN("MotionPredictor: no multi-mode config for type %s", type.c_str());
    return false;
  }
  cfg->mode_priors = normalizeProbs(mode_priors, cfg->model_ids.size());
  cfg->transition_matrix = normalizeTransitionRows(transition_matrix, cfg->model_ids.size());
  return true;
}

}  // namespace phd
