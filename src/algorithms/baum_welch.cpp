#include "globeeyes/hmm/algorithms/baum_welch.hpp"

#include "globeeyes/hmm/algorithms/forward_backward.hpp"
#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/math/logsumexp.hpp"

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

BaumWelchResult baum_welch_train(const Model& initial,
                                const Observations& observations,
                                const BaumWelchOptions& options) {
  if (options.max_iters <= 0) {
    throw HMMError("baum_welch_train: max_iters must be positive");
  }
  if (!(options.pseudocount >= 0.0) || !std::isfinite(options.pseudocount)) {
    throw HMMError("baum_welch_train: pseudocount must be finite and non-negative");
  }

  Model model = initial;
  model.validate();

  const Index t = static_cast<Index>(observations.size());
  if (t < 2) {
    throw HMMError("baum_welch_train: need at least 2 observations");
  }
  const int k = model.num_states();

  BaumWelchResult result;
  result.model = model;
  result.log_likelihoods.reserve(static_cast<std::size_t>(options.max_iters));

  for (int iter = 0; iter < options.max_iters; ++iter) {
    auto fb = forward_backward(result.model, observations);
    result.log_likelihoods.push_back(fb.log_likelihood);

    if (iter > 0) {
      const Real improvement = result.log_likelihoods.back() - result.log_likelihoods[iter - 1];
      if (improvement >= 0.0 && improvement < options.tol) {
        break;
      }
    }

    const Matrix log_b = emission_log_probs(result.model, observations);

    Vector pi_new = fb.gamma.row(0).transpose();
    pi_new.array() += options.pseudocount;
    pi_new.array() /= pi_new.sum();

    Matrix xi_sum = Matrix::Zero(k, k);
    Vector gamma_sum = fb.gamma.topRows(t - 1).colwise().sum().transpose();

    for (Index row = 0; row < t - 1; ++row) {
      for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) {
          const Real log_xi = fb.log_alpha(row, i) + result.model.log_a()(i, j) +
                              log_b(row + 1, j) + fb.log_beta(row + 1, j) - fb.log_likelihood;
          xi_sum(i, j) += std::exp(log_xi);
        }
      }
    }

    Matrix a_new(k, k);
    for (int i = 0; i < k; ++i) {
      Real denom = gamma_sum(i);
      Eigen::VectorXd row = xi_sum.row(i).transpose();
      row.array() += options.pseudocount;
      denom += options.pseudocount * static_cast<Real>(k);
      if (!(denom > 0.0) || !std::isfinite(denom)) {
        throw HMMError("baum_welch_train: invalid transition denominator");
      }
      row.array() /= denom;
      a_new.row(i) = row.transpose();
    }

    result.model.set_log_pi(pi_new.array().log().matrix());
    result.model.set_log_a(a_new.array().log().matrix());

    result.model.emission().m_step(observations, fb.gamma);
  }

  return result;
}

}  // namespace globeeyes::hmm
