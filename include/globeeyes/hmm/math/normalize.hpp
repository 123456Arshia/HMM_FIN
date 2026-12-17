#pragma once

#include "globeeyes/hmm/math/logsumexp.hpp"
#include "globeeyes/hmm/types.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace globeeyes::hmm {
namespace detail {

// Keep the small log-sum correction separate. Adding it to a large common
// offset first can round it away and leave the posterior unnormalized.
inline Real try_log_normalize(Eigen::Ref<Vector> values) {
  if (values.size() == 0) {
    return -std::numeric_limits<Real>::infinity();
  }
  const Real offset = values.maxCoeff();
  if (!std::isfinite(offset)) {
    return offset;
  }
  const Real correction = std::log((values.array() - offset).exp().sum());
  if (std::isfinite(correction)) {
    values.array() = (values.array() - offset) - correction;
  }
  return offset + correction;
}

}  // namespace detail

inline Real log_normalize_in_place(Eigen::Ref<Vector> log_values) {
  const Real log_z = detail::try_log_normalize(log_values);
  if (!std::isfinite(log_z)) {
    throw std::invalid_argument("log_normalize_in_place: normalizer is not finite");
  }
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
