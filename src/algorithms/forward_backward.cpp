#include "batch_inference.hpp"

#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/math/logsumexp.hpp"
#include "globeeyes/hmm/math/normalize.hpp"

#include <cmath>

namespace globeeyes::hmm {
namespace detail {

Matrix emission_log_probs(const Model& model, const Observations& observations) {
  const Index t = static_cast<Index>(observations.size());
  const int k = model.num_states();
  Matrix log_b(t, k);
  for (Index row = 0; row < t; ++row) {
    const auto& x = observations[static_cast<std::size_t>(row)];
    for (int i = 0; i < k; ++i) {
      log_b(row, i) = model.emission().log_prob(i, x);
    }
    if (!std::isfinite(log_b.row(row).maxCoeff()) || log_b.row(row).hasNaN()) {
      throw HMMError("emission_log_probs: invalid or impossible observation");
    }
  }
  return log_b;
}

ForwardBackwardResult smooth_log(const Vector& log_pi, const Matrix& log_b, const SumTransition& transition) {
  const Index t = log_b.rows();
  const Index k = log_pi.size();
  ForwardBackwardResult result;
  result.log_alpha.resize(t, k);
  result.log_beta.resize(t, k);
  result.gamma.resize(t, k);

  result.log_alpha.row(0) = log_pi.transpose() + log_b.row(0);
  for (Index row = 1; row < t; ++row) {
    const Vector predicted = transition(result.log_alpha.row(row - 1).transpose(), false);
    result.log_alpha.row(row) = predicted.transpose() + log_b.row(row);
  }
  result.log_likelihood = logsumexp(result.log_alpha.row(t - 1));
  if (!std::isfinite(result.log_likelihood)) {
    throw HMMError("forward_backward: log-likelihood is not finite");
  }

  result.log_beta.row(t - 1).setZero();
  for (Index row = t - 1; row > 0; --row) {
    const Vector next = (log_b.row(row) + result.log_beta.row(row)).transpose();
    result.log_beta.row(row - 1) = transition(next, true).transpose();
  }
  for (Index row = 0; row < t; ++row) {
    const Vector posterior = (result.log_alpha.row(row) + result.log_beta.row(row)).transpose();
    result.gamma.row(row) = softmax_from_log(posterior).transpose();
  }
  return result;
}

ForwardBackwardResult smooth_model(const Model& model, const Matrix& log_b) {
  const auto transition = [&](const Vector& scores, bool backward) {
    Vector out(scores.size());
    for (Index i = 0; i < scores.size(); ++i) {
      out(i) = backward ? logsumexp(scores + model.log_a().row(i).transpose())
                        : logsumexp(scores + model.log_a().col(i));
    }
    return out;
  };
  return smooth_log(model.log_pi(), log_b, transition);
}

}  // namespace detail

ForwardBackwardResult forward_backward(const Model& model, const Observations& observations) {
  model.validate();
  if (observations.empty()) {
    throw HMMError("forward_backward: empty observations");
  }
  return detail::smooth_model(model, detail::emission_log_probs(model, observations));
}

FilterResult filter_posteriors(const Model& model, const Observations& observations) {
  model.validate();
  const Index t = static_cast<Index>(observations.size());
  if (t == 0) {
    throw HMMError("filter_posteriors: empty observations");
  }
  const int k = model.num_states();

  const Matrix log_b = detail::emission_log_probs(model, observations);

  Matrix log_alpha(t, k);
  Matrix gamma(t, k);

  log_alpha.row(0) = model.log_pi().transpose() + log_b.row(0);
  {
    Vector log_row = log_alpha.row(0).transpose();
    log_normalize_in_place(log_row);
    gamma.row(0) = log_row.array().exp().transpose();
  }

  for (Index row = 1; row < t; ++row) {
    for (int j = 0; j < k; ++j) {
      Vector tmp = log_alpha.row(row - 1).transpose() + model.log_a().col(j);
      log_alpha(row, j) = log_b(row, j) + logsumexp(tmp);
    }

    Vector log_row = log_alpha.row(row).transpose();
    log_normalize_in_place(log_row);
    gamma.row(row) = log_row.array().exp().transpose();
  }

  const Real log_likelihood = logsumexp(log_alpha.row(t - 1));
  if (!std::isfinite(log_likelihood)) {
    throw HMMError("filter_posteriors: log-likelihood is not finite");
  }

  FilterResult result;
  result.gamma = std::move(gamma);
  result.log_likelihood = log_likelihood;
  return result;
}

}  // namespace globeeyes::hmm

