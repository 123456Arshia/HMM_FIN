#pragma once

#include "globeeyes/hmm/types.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace globeeyes::hmm {

template <typename Derived>
inline Real logsumexp(const Eigen::MatrixBase<Derived>& log_values) {
  if (log_values.size() == 0) {
    return -std::numeric_limits<Real>::infinity();
  }
  if (log_values.rows() != 1 && log_values.cols() != 1) {
    throw std::invalid_argument("logsumexp: input must be a vector");
  }

  const Real max_val = log_values.maxCoeff();
  if (!std::isfinite(max_val)) {
    return max_val;
  }

  const Real sum = (log_values.array() - max_val).exp().sum();
  return max_val + std::log(sum);
}

}  // namespace globeeyes::hmm
