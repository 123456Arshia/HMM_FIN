#include "globeeyes/hmm/algorithms/forward_backward.hpp"

#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/math/logsumexp.hpp"
#include "globeeyes/hmm/math/normalize.hpp"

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
    if ((log_b.row(row).array() == -std::numeric_limits<Real>::infinity()).all()) {
      throw HMMError("forward_backward: all states have zero emission probability at some t");
    }
  }

  return log_b;
}

}  // namespace

ForwardBackwardResult forward_backward(const Model& model, const Observations& observations) {
  model.validate();
  const Index t = static_cast<Index>(observations.size());
  if (t == 0) {
    throw HMMError("forward_backward: empty observations");
  }
  const int k = model.num_states();

  const Matrix log_b = emission_log_probs(model, observations);

  Matrix log_alpha(t, k);
  Matrix log_beta(t, k);

  log_alpha.row(0) = model.log_pi().transpose() + log_b.row(0);
  for (Index row = 1; row < t; ++row) {
    for (int j = 0; j < k; ++j) {
      Vector tmp = log_alpha.row(row - 1).transpose() + model.log_a().col(j);
      log_alpha(row, j) = log_b(row, j) + logsumexp(tmp);
    }
  }

  log_beta.row(t - 1).setZero();
  for (Index row = t - 2; row >= 0; --row) {
    for (int i = 0; i < k; ++i) {
      Vector tmp(k);
      for (int j = 0; j < k; ++j) {
        tmp(j) = model.log_a()(i, j) + log_b(row + 1, j) + log_beta(row + 1, j);
      }
      log_beta(row, i) = logsumexp(tmp);
    }
    if (row == 0) {
      break;
    }
  }

  const Real log_likelihood = logsumexp(log_alpha.row(t - 1));
  if (!std::isfinite(log_likelihood)) {
    throw HMMError("forward_backward: log-likelihood is not finite");
  }

  Matrix gamma(t, k);
  for (Index row = 0; row < t; ++row) {
    Vector log_gamma = log_alpha.row(row).transpose() + log_beta.row(row).transpose();
    log_gamma.array() -= log_likelihood;
    gamma.row(row) = log_gamma.array().exp().transpose();
  }

  ForwardBackwardResult result;
  result.log_alpha = std::move(log_alpha);
  result.log_beta = std::move(log_beta);
  result.gamma = std::move(gamma);
  result.log_likelihood = log_likelihood;
  return result;
}

FilterResult filter_posteriors(const Model& model, const Observations& observations) {
  model.validate();
  const Index t = static_cast<Index>(observations.size());
  if (t == 0) {
    throw HMMError("filter_posteriors: empty observations");
  }
  const int k = model.num_states();

  const Matrix log_b = emission_log_probs(model, observations);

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

