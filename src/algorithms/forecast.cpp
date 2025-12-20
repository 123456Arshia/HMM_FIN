#include "globeeyes/hmm/algorithms/forecast.hpp"

#include "globeeyes/hmm/error.hpp"

namespace globeeyes::hmm {

Matrix transition_power(const Eigen::Ref<const Matrix>& transition, int horizon) {
  if (horizon < 0) {
    throw HMMError("transition_power: horizon must be non-negative");
  }
  if (transition.rows() != transition.cols()) {
    throw HMMError("transition_power: transition matrix must be square");
  }
  const Index k = transition.rows();

  Matrix result = Matrix::Identity(k, k);
  if (horizon == 0) {
    return result;
  }

  Matrix base = transition;
  int exp = horizon;
  while (exp > 0) {
    if ((exp & 1) != 0) {
      result = result * base;
    }
    exp >>= 1;
    if (exp > 0) {
      base = base * base;
    }
  }
  return result;
}

Vector forecast_distribution(const Eigen::Ref<const Vector>& gamma_t,
                             const Eigen::Ref<const Matrix>& transition,
                             int horizon) {
  if (horizon < 0) {
    throw HMMError("forecast_distribution: horizon must be non-negative");
  }
  if (transition.rows() != transition.cols() || transition.rows() != gamma_t.size()) {
    throw HMMError("forecast_distribution: shape mismatch");
  }

  Vector p = gamma_t;
  for (int step = 0; step < horizon; ++step) {
    p = transition.transpose() * p;
  }
  return p;
}

}  // namespace globeeyes::hmm

