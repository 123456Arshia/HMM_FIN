#pragma once

#include "globeeyes/hmm/algorithms/forward_backward.hpp"
#include "globeeyes/hmm/algorithms/viterbi.hpp"

#include <functional>

namespace globeeyes::hmm::detail {

// A transition acts on one time slice. Joint models can apply their component
// matrices directly without storing a dense joint transition matrix.
using SumTransition = std::function<Vector(const Vector& scores, bool backward)>;
using MaxTransition = std::function<Vector(const Vector& scores, Eigen::VectorXi& predecessors)>;

Matrix emission_log_probs(const Model& model, const Observations& observations);
ForwardBackwardResult smooth_model(const Model& model, const Matrix& log_b);

ForwardBackwardResult smooth_log(const Vector& log_pi, const Matrix& log_b, const SumTransition& transition);
ViterbiResult viterbi_log(const Vector& log_pi, const Matrix& log_b, const MaxTransition& transition);

}  // namespace globeeyes::hmm::detail
