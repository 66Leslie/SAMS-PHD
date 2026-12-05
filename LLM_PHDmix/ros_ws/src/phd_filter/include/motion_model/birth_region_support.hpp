#ifndef BIRTH_REGION_SUPPORT_HPP
#define BIRTH_REGION_SUPPORT_HPP

#include <algorithm>
#include <vector>

#include <ros/ros.h>
#include <xmlrpcpp/XmlRpcValue.h>

namespace phd {

struct BirthRegion {
  double origin_x;
  double origin_y;
  double width;
  double height;
  double weight;

  double area() const {
    return width * height;
  }

  bool contains(double x, double y) const {
    return x >= origin_x && x <= origin_x + width &&
           y >= origin_y && y <= origin_y + height;
  }
};

inline double xmlRpcNumberOr(const XmlRpc::XmlRpcValue& value, double fallback) {
  if (value.getType() == XmlRpc::XmlRpcValue::TypeDouble) {
    return static_cast<double>(value);
  }
  if (value.getType() == XmlRpc::XmlRpcValue::TypeInt) {
    return static_cast<int>(value);
  }
  return fallback;
}

inline std::vector<BirthRegion> loadBirthRegions(const ros::NodeHandle& nh,
                                                 double default_origin_x,
                                                 double default_origin_y,
                                                 double default_width,
                                                 double default_height) {
  std::vector<BirthRegion> regions;
  XmlRpc::XmlRpcValue xml;
  if (!nh.getParam("birth_regions", xml) || xml.getType() != XmlRpc::XmlRpcValue::TypeArray) {
    regions.push_back({default_origin_x, default_origin_y, default_width, default_height, 1.0});
    return regions;
  }

  for (int i = 0; i < xml.size(); ++i) {
    const auto& item = xml[i];
    if (item.getType() != XmlRpc::XmlRpcValue::TypeStruct) {
      continue;
    }

    BirthRegion region;
    region.origin_x = item.hasMember("origin_x") ? xmlRpcNumberOr(item["origin_x"], default_origin_x)
                                                 : (item.hasMember("x") ? xmlRpcNumberOr(item["x"], default_origin_x)
                                                                        : default_origin_x);
    region.origin_y = item.hasMember("origin_y") ? xmlRpcNumberOr(item["origin_y"], default_origin_y)
                                                 : (item.hasMember("y") ? xmlRpcNumberOr(item["y"], default_origin_y)
                                                                        : default_origin_y);
    region.width = item.hasMember("width") ? xmlRpcNumberOr(item["width"], default_width)
                                           : default_width;
    region.height = item.hasMember("height") ? xmlRpcNumberOr(item["height"], default_height)
                                             : default_height;
    region.weight = item.hasMember("weight") ? xmlRpcNumberOr(item["weight"], 1.0) : 1.0;

    if (!(region.width > 0.0 && region.height > 0.0 && region.weight > 0.0)) {
      ROS_WARN("MotionModel: skipping invalid birth region %d (w=%f h=%f weight=%f)",
               i, region.width, region.height, region.weight);
      continue;
    }
    regions.push_back(region);
  }

  if (regions.empty()) {
    regions.push_back({default_origin_x, default_origin_y, default_width, default_height, 1.0});
  }
  return regions;
}

inline double birthSpatialDensity(const std::vector<BirthRegion>& regions, double x, double y) {
  if (regions.empty()) {
    return 0.0;
  }
  double total_weight = 0.0;
  for (const auto& region : regions) {
    total_weight += std::max(0.0, region.weight);
  }
  if (total_weight <= 0.0) {
    return 0.0;
  }

  double density = 0.0;
  for (const auto& region : regions) {
    if (region.contains(x, y) && region.area() > 0.0) {
      density += (region.weight / total_weight) / region.area();
    }
  }
  return density;
}

template <typename UniformGenerator>
inline void sampleBirthPosition(const std::vector<BirthRegion>& regions,
                                UniformGenerator* uniform_generator,
                                double* x,
                                double* y) {
  if (!uniform_generator || !x || !y || regions.empty()) {
    return;
  }

  double total_weight = 0.0;
  for (const auto& region : regions) {
    total_weight += std::max(0.0, region.weight);
  }
  if (total_weight <= 0.0) {
    return;
  }

  const double u = (*uniform_generator)() * total_weight;
  double cdf = 0.0;
  const BirthRegion* chosen = &regions.back();
  for (const auto& region : regions) {
    cdf += std::max(0.0, region.weight);
    if (u <= cdf) {
      chosen = &region;
      break;
    }
  }

  *x = chosen->origin_x + chosen->width * (*uniform_generator)();
  *y = chosen->origin_y + chosen->height * (*uniform_generator)();
}

}  // namespace phd

#endif
