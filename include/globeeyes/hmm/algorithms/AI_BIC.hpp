#pragma once

#include "globeeyes/hmm/algorithms/forward_backward.hpp"
#include "globeeyes/hmm/emissions/discrete.hpp"
#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/model.hpp"
#include "globeeyes/hmm/types.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <string>

namespace globeeyes::hmm {

struct ParameterCount {
  std::size_t initial_distribution = 0;  // pi
  std::size_t transition_matrix = 0;     // A
  std::size_t emission = 0;              // b_i(x) params

  std::size_t total() const {
    return initial_distribution + transition_matrix + emission;
  }
};

struct InformationCriteria {
  Real log_likelihood = -std::numeric_limits<Real>::infinity();
  std::size_t num_observations = 0;
  ParameterCount parameters{};

  Real aic = std::numeric_limits<Real>::quiet_NaN();
  Real bic = std::numeric_limits<Real>::quiet_NaN();
};

inline Real aic_value(Real log_likelihood, std::size_t num_parameters) {
  return 2.0 * static_cast<Real>(num_parameters) - 2.0 * log_likelihood;
}

inline Real bic_value(Real log_likelihood, std::size_t num_parameters, std::size_t num_observations) {
  if (num_observations == 0) {
    throw HMMError("bic_value: num_observations must be positive");
  }
  return std::log(static_cast<Real>(num_observations)) * static_cast<Real>(num_parameters) -
         2.0 * log_likelihood;
}

inline std::size_t count_emission_parameters(const Emission& emission, bool include_student_t_nu = false) {
  const std::string t = emission.type();
  const std::size_t k = static_cast<std::size_t>(emission.num_states());
  const std::size_t d = static_cast<std::size_t>(emission.dim());
  if (k == 0) {
    throw HMMError("count_emission_parameters: emission must have at least one state");
  }
  if (d == 0) {
    throw HMMError("count_emission_parameters: emission must have positive dimension");
  }

  if (t == "gaussian_diag") {
    return 2 * k * d;
  }

  if (t == "student_t_diag") {
    return 2 * k * d + (include_student_t_nu ? k : 0);
  }

  if (t == "discrete") {
    const auto* discrete = dynamic_cast<const DiscreteEmission*>(&emission);
    if (!discrete) {
      throw HMMError("count_emission_parameters: emission type is discrete but class is not DiscreteEmission");
    }
    const int m = discrete->num_categories();
    if (m <= 0) {
      throw HMMError("count_emission_parameters: discrete emission must have positive category count");
    }
    return k * static_cast<std::size_t>(m - 1);
  }

  throw HMMError("count_emission_parameters: unsupported emission type: " + t);
}

inline ParameterCount count_hmm_parameters(const Model& model, bool include_student_t_nu = false) {
  model.validate();
  const std::size_t k = static_cast<std::size_t>(model.num_states());

  ParameterCount out;
  out.initial_distribution = (k > 0) ? (k - 1) : 0;
  out.transition_matrix = (k > 0) ? (k * (k - 1)) : 0;
  out.emission = count_emission_parameters(model.emission(), include_student_t_nu);
  return out;
}

inline InformationCriteria aic_bic(const Model& model,
                                  const Observations& observations,
                                  bool include_student_t_nu = false) {
  if (observations.empty()) {
    throw HMMError("aic_bic: empty observations");
  }

  const auto filter = filter_posteriors(model, observations);
  InformationCriteria out;
  out.log_likelihood = filter.log_likelihood;
  out.num_observations = observations.size();
  out.parameters = count_hmm_parameters(model, include_student_t_nu);
  out.aic = aic_value(out.log_likelihood, out.parameters.total());
  out.bic = bic_value(out.log_likelihood, out.parameters.total(), out.num_observations);
  return out;
}

}  // namespace globeeyes::hmm
