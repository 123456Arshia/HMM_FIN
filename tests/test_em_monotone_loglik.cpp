#include <catch2/catch_test_macros.hpp>

#include "globeeyes/hmm/algorithms/baum_welch.hpp"
#include "globeeyes/hmm/emissions/discrete.hpp"

#include <random>

namespace {

globeeyes::hmm::Observations simulate_discrete(const globeeyes::hmm::Vector& pi,
                                               const globeeyes::hmm::Matrix& A,
                                               const globeeyes::hmm::Matrix& B,
                                               int T,
                                               std::mt19937& rng) {
  const int K = static_cast<int>(pi.size());
  const int M = static_cast<int>(B.cols());

  std::discrete_distribution<int> init(pi.data(), pi.data() + K);

  globeeyes::hmm::Observations obs;
  obs.reserve(static_cast<std::size_t>(T));

  int state = init(rng);
  for (int t = 0; t < T; ++t) {
    // MatrixXd is column-major. Materialize each row before using a pointer range.
    const globeeyes::hmm::RowVector emissions = B.row(state);
    std::discrete_distribution<int> emit(emissions.data(), emissions.data() + M);
    const int category = emit(rng);

    globeeyes::hmm::Vector x(1);
    x(0) = static_cast<double>(category);
    obs.push_back(std::move(x));

    const globeeyes::hmm::RowVector transitions = A.row(state);
    std::discrete_distribution<int> next(transitions.data(), transitions.data() + K);
    state = next(rng);
  }

  return obs;
}

}  // namespace

TEST_CASE("baum_welch log-likelihood is monotone non-decreasing on discrete HMM") {
  using globeeyes::hmm::Matrix;
  using globeeyes::hmm::Model;
  using globeeyes::hmm::Vector;

  const int K = 2;
  const int M = 2;

  Vector pi_true(K);
  pi_true << 0.9, 0.1;
  Matrix A_true(K, K);
  A_true << 0.95, 0.05, 0.10, 0.90;
  Matrix B_true(K, M);
  B_true << 0.8, 0.2, 0.2, 0.8;

  std::mt19937 rng(123);
  const auto observations = simulate_discrete(pi_true, A_true, B_true, 200, rng);

  Vector pi_init(K);
  pi_init << 0.5, 0.5;
  Matrix A_init(K, K);
  A_init << 0.6, 0.4, 0.3, 0.7;
  Matrix B_init(K, M);
  B_init << 0.55, 0.45, 0.45, 0.55;

  auto emission = std::make_unique<globeeyes::hmm::DiscreteEmission>(B_init);
  Model initial = Model::from_probabilities(pi_init, A_init, std::move(emission));

  globeeyes::hmm::BaumWelchOptions opts;
  opts.max_iters = 15;
  opts.tol = 0.0;
  opts.pseudocount = 1e-9;

  const auto trained = globeeyes::hmm::baum_welch_train(initial, observations, opts);
  REQUIRE(trained.log_likelihoods.size() >= 2);

  for (std::size_t i = 1; i < trained.log_likelihoods.size(); ++i) {
    REQUIRE(trained.log_likelihoods[i] >= trained.log_likelihoods[i - 1] - 1e-9);
  }
}

