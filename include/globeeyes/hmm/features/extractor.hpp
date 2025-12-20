#pragma once

#include "globeeyes/hmm/features/schema.hpp"
#include "globeeyes/hmm/model.hpp"

#include <vector>

#include <nlohmann/json_fwd.hpp>

namespace globeeyes::hmm {

struct FeatureBundle {
  Vector gamma;
  int argmax_state = -1;
  Real entropy = 0.0;

  std::vector<int> horizons;
  Matrix forecast;  // horizons.size() x K

  Real log_likelihood_increment = 0.0;
  Real log_likelihood_cumulative = 0.0;
};

FeatureBundle extract_features(const Model& model,
                              const Eigen::Ref<const Vector>& gamma_t,
                              Real log_likelihood_increment,
                              Real log_likelihood_cumulative,
                              const std::vector<int>& horizons);

nlohmann::json features_to_json(const FeatureBundle& features);

}  // namespace globeeyes::hmm

