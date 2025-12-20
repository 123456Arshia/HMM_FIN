#include "globeeyes/hmm/algorithms/viterbi.hpp"

#include "globeeyes/hmm/error.hpp"

#include <cmath>
#include <limits>

namespace globeeyes::hmm {
namespace {

Matrix emission_log_probs(const Model& model, const Observations& observations) {
  const Index t = static_cast<Index>(observations.size());
  const int k = model.num_states();
  Matrix log_b(t, k);

  for (Index row = 0; row < t; ++row) {
    const auto& x = observations[static_cast<std::size_t>(row)];
    for (int i = 0; i < k; ++i) {
      log_b(row, i) = model.emission().log_prob(i, x);
    }
  }

  return log_b;
}

}  // namespace

ViterbiResult viterbi_decode(const Model& model, const Observations& observations) {
  model.validate();
  const Index t = static_cast<Index>(observations.size());
  if (t == 0) {
    throw HMMError("viterbi_decode: empty observations");
  }
  const int k = model.num_states();

  const Matrix log_b = emission_log_probs(model, observations);

  Matrix delta(t, k);
  Eigen::Matrix<int, Eigen::Dynamic, Eigen::Dynamic> psi(t, k);

  delta.row(0) = model.log_pi().transpose() + log_b.row(0);
  psi.row(0).setZero();

  for (Index row = 1; row < t; ++row) {
    for (int j = 0; j < k; ++j) {
      Real best = -std::numeric_limits<Real>::infinity();
      int best_i = 0;
      for (int i = 0; i < k; ++i) {
        const Real candidate = delta(row - 1, i) + model.log_a()(i, j);
        if (candidate > best) {
          best = candidate;
          best_i = i;
        }
      }
      delta(row, j) = best + log_b(row, j);
      psi(row, j) = best_i;
    }
  }

  Real best = -std::numeric_limits<Real>::infinity();
  int best_state = 0;
  for (int i = 0; i < k; ++i) {
    if (delta(t - 1, i) > best) {
      best = delta(t - 1, i);
      best_state = i;
    }
  }
  if (!std::isfinite(best)) {
    throw HMMError("viterbi_decode: best path log-probability not finite");
  }

  std::vector<int> states(static_cast<std::size_t>(t));
  states[static_cast<std::size_t>(t - 1)] = best_state;
  for (Index row = t - 2; row >= 0; --row) {
    states[static_cast<std::size_t>(row)] =
        psi(row + 1, states[static_cast<std::size_t>(row + 1)]);
    if (row == 0) {
      break;
    }
  }

  ViterbiResult result;
  result.states = std::move(states);
  result.log_probability = best;
  return result;
}

}  // namespace globeeyes::hmm

