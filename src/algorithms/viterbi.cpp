#include "batch_inference.hpp"

#include "globeeyes/hmm/error.hpp"

#include <cmath>

namespace globeeyes::hmm {
namespace detail {

ViterbiResult viterbi_log(const Vector& log_pi, const Matrix& log_b, const MaxTransition& transition) {
  const Index t = log_b.rows();
  const Index k = log_pi.size();
  Eigen::MatrixXi psi(k, t - 1);
  Eigen::VectorXi predecessors(k);
  Vector delta = log_pi + log_b.row(0).transpose();
  for (Index row = 1; row < t; ++row) {
    delta = transition(delta, predecessors) + log_b.row(row).transpose();
    psi.col(row - 1) = predecessors;
  }

  Index state = 0;
  ViterbiResult result;
  result.log_probability = delta.maxCoeff(&state);
  if (!std::isfinite(result.log_probability)) {
    throw HMMError("viterbi_decode: best path log-probability not finite");
  }
  result.states.resize(static_cast<std::size_t>(t));
  result.states.back() = static_cast<int>(state);
  for (Index row = t - 1; row > 0; --row) {
    state = psi(state, row - 1);
    result.states[static_cast<std::size_t>(row - 1)] = static_cast<int>(state);
  }
  return result;
}

}  // namespace detail

ViterbiResult viterbi_decode(const Model& model, const Observations& observations) {
  model.validate();
  if (observations.empty()) {
    throw HMMError("viterbi_decode: empty observations");
  }
  const auto transition = [&](const Vector& scores, Eigen::VectorXi& predecessors) {
    Vector out(scores.size());
    for (Index j = 0; j < scores.size(); ++j) {
      Index best = 0;
      out(j) = (scores + model.log_a().col(j)).maxCoeff(&best);
      predecessors(j) = static_cast<int>(best);
    }
    return out;
  };
  return detail::viterbi_log(model.log_pi(), detail::emission_log_probs(model, observations), transition);
}

}  // namespace globeeyes::hmm
