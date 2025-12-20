#pragma once

#include "globeeyes/hmm/math/logsumexp.hpp"
#include "globeeyes/hmm/types.hpp"

#include <cmath>
#include <stdexcept>

namespace globeeyes::hmm {

inline Real log_normalize_in_place(Eigen::Ref<Vector> log_values) {
  const Real log_z = logsumexp(log_values);
  if (!std::isfinite(log_z)) {
    throw std::invalid_argument("log_normalize_in_place: normalizer is not finite");
  }
  log_values.array() -= log_z;
  return log_z;
}

inline Vector softmax_from_log(const Eigen::Ref<const Vector>& log_values) {
  Vector tmp = log_values;
  log_normalize_in_place(tmp);
  return tmp.array().exp().matrix();
}

inline Real normalize_in_place(Eigen::Ref<Vector> values) {
  const Real sum = values.sum();
  if (!(sum > 0.0) || !std::isfinite(sum)) {
    throw std::invalid_argument("normalize_in_place: sum must be finite and positive");
  }
  values.array() /= sum;
  return sum;
}

}  // namespace globeeyes::hmm
