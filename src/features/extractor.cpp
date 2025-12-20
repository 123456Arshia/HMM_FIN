#include "globeeyes/hmm/features/extractor.hpp"

#include "globeeyes/hmm/algorithms/forecast.hpp"
#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/io/json.hpp"

#include <algorithm>
#include <cmath>

#include <nlohmann/json.hpp>

namespace globeeyes::hmm {
namespace {

Real entropy_of(const Eigen::Ref<const Vector>& p) {
  Real h = 0.0;
  for (Index i = 0; i < p.size(); ++i) {
    const Real v = p(i);
    if (v > 0.0) {
      h -= v * std::log(v);
    }
  }
  return h;
}

}  // namespace

FeatureBundle extract_features(const Model& model,
                              const Eigen::Ref<const Vector>& gamma_t,
                              Real log_likelihood_increment,
                              Real log_likelihood_cumulative,
                              const std::vector<int>& horizons) {
  model.validate();
  if (gamma_t.size() != model.num_states()) {
    throw HMMError("extract_features: gamma_t size mismatch");
  }

  FeatureBundle out;
  out.gamma = gamma_t;
  out.log_likelihood_increment = log_likelihood_increment;
  out.log_likelihood_cumulative = log_likelihood_cumulative;

  Index argmax = 0;
  gamma_t.maxCoeff(&argmax);
  out.argmax_state = static_cast<int>(argmax);
  out.entropy = entropy_of(gamma_t);

  out.horizons = horizons;
  out.forecast.resize(static_cast<Index>(horizons.size()), model.num_states());

  const Matrix transition = model.a();
  for (std::size_t i = 0; i < horizons.size(); ++i) {
    const int h = horizons[i];
    out.forecast.row(static_cast<Index>(i)) =
        forecast_distribution(gamma_t, transition, h).transpose();
  }

  return out;
}

nlohmann::json features_to_json(const FeatureBundle& features) {
  nlohmann::json j;
  j["schema"] = kFeatureSchema;
  j["gamma"] = vector_to_json(features.gamma);
  j["argmax_state"] = features.argmax_state;
  j["entropy"] = features.entropy;
  j["log_likelihood_increment"] = features.log_likelihood_increment;
  j["log_likelihood_cumulative"] = features.log_likelihood_cumulative;
  j["horizons"] = features.horizons;
  j["forecast"] = matrix_to_json(features.forecast);
  return j;
}

}  // namespace globeeyes::hmm

