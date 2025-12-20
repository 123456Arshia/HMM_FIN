#pragma once

#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/types.hpp"

#include <cmath>

namespace globeeyes::hmm {

inline Vector stationary_distribution(const Eigen::Ref<const Matrix>& transition,
                                      int max_iters = 10'000,
                                      Real tol = 1e-12) {
  if (transition.rows() != transition.cols() || transition.rows() == 0) {
    throw HMMError("stationary_distribution: transition matrix must be square and non-empty");
  }

  const Index k = transition.rows();
  Vector p = Vector::Constant(k, Real{1.0} / static_cast<Real>(k));

  for (int iter = 0; iter < max_iters; ++iter) {
    Vector next = transition.transpose() * p;
    next.array() /= next.sum();
    if ((next - p).cwiseAbs().maxCoeff() < tol) {
      return next;
    }
    p.swap(next);
  }

  return p;
}

}  // namespace globeeyes::hmm

