#pragma once

#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/math/normalize.hpp"
#include "globeeyes/hmm/types.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace globeeyes::hmm {

inline Matrix make_left_to_right_transition(int num_states, int max_forward = 1, Real self_transition = 0.9) {
  if (num_states <= 0) {
    throw HMMError("make_left_to_right_transition: num_states must be positive");
  }
  if (max_forward < 0) {
    throw HMMError("make_left_to_right_transition: max_forward must be non-negative");
  }
  if (!(self_transition >= 0.0 && self_transition <= 1.0) || !std::isfinite(self_transition)) {
    throw HMMError("make_left_to_right_transition: self_transition must be in [0,1]");
  }

  Matrix a = Matrix::Zero(num_states, num_states);
  for (int i = 0; i < num_states; ++i) {
    const int last = std::min(num_states - 1, i + max_forward);
    const int forward_count = std::max(0, last - i);

    if (forward_count == 0) {
      a(i, i) = 1.0;
      continue;
    }

    a(i, i) = self_transition;
    const Real remaining = 1.0 - self_transition;
    const Real share = remaining / static_cast<Real>(forward_count);
    for (int j = i + 1; j <= last; ++j) {
      a(i, j) = share;
    }
  }

  for (int i = 0; i < num_states; ++i) {
    Vector row = a.row(i).transpose();
    normalize_in_place(row);
    a.row(i) = row.transpose();
  }
  return a;
}

inline bool is_left_to_right_transition(const Eigen::Ref<const Matrix>& transition,
                                        int max_forward = 1,
                                        Real tol = 1e-12) {
  if (transition.rows() != transition.cols() || transition.rows() == 0) {
    return false;
  }
  if (max_forward < 0) {
    return false;
  }
  const int k = static_cast<int>(transition.rows());

  for (int i = 0; i < k; ++i) {
    const Real row_sum = transition.row(i).sum();
    if (!std::isfinite(row_sum) || std::abs(row_sum - 1.0) > 1e-9) {
      return false;
    }
    for (int j = 0; j < k; ++j) {
      const Real p = transition(i, j);
      if (!(p >= 0.0) || !std::isfinite(p)) {
        return false;
      }

      const bool allowed = (j >= i) && (j <= i + max_forward);
      if (!allowed && p > tol) {
        return false;
      }
    }
  }
  return true;
}

inline void validate_left_to_right_transition(const Eigen::Ref<const Matrix>& transition,
                                             int max_forward = 1,
                                             Real tol = 1e-12) {
  if (!is_left_to_right_transition(transition, max_forward, tol)) {
    throw HMMError("validate_left_to_right_transition: transition matrix violates left-to-right constraints");
  }
}

}  // namespace globeeyes::hmm
