#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "globeeyes/hmm/algorithms/AI_BIC.hpp"
#include "globeeyes/hmm/emissions/discrete.hpp"
#include "globeeyes/hmm/emissions/gaussian.hpp"

TEST_CASE("count_hmm_parameters matches expected counts") {
  using globeeyes::hmm::Matrix;
  using globeeyes::hmm::Model;
  using globeeyes::hmm::Vector;

  const int K = 2;
  const int d = 1;

  Vector pi(K);
  pi << 0.5, 0.5;
  Matrix A(K, K);
  A << 0.9, 0.1, 0.2, 0.8;

  {
    Matrix means(K, d);
    means << 0.0, 1.0;
    Matrix vars(K, d);
    vars << 1.0, 2.0;

    auto emission = std::make_unique<globeeyes::hmm::GaussianDiagEmission>(means, vars);
    const Model model = Model::from_probabilities(pi, A, std::move(emission));

    const auto params = globeeyes::hmm::count_hmm_parameters(model);
    REQUIRE(params.initial_distribution == 1);
    REQUIRE(params.transition_matrix == 2);
    REQUIRE(params.emission == 4);
    REQUIRE(params.total() == 7);
  }

  {
    const int M = 3;
    Matrix B(K, M);
    B << 0.7, 0.2, 0.1, 0.1, 0.2, 0.7;

    auto emission = std::make_unique<globeeyes::hmm::DiscreteEmission>(B);
    const Model model = Model::from_probabilities(pi, A, std::move(emission));

    const auto params = globeeyes::hmm::count_hmm_parameters(model);
    REQUIRE(params.initial_distribution == 1);
    REQUIRE(params.transition_matrix == 2);
    REQUIRE(params.emission == 4);
    REQUIRE(params.total() == 7);
  }
}

TEST_CASE("aic_value and bic_value match formulas") {
  const double logL = -100.0;
  const std::size_t p = 7;
  const std::size_t n = 50;

  REQUIRE(globeeyes::hmm::aic_value(logL, p) == Catch::Approx(2.0 * p - 2.0 * logL).epsilon(1e-12));
  REQUIRE(globeeyes::hmm::bic_value(logL, p, n) ==
          Catch::Approx(std::log(static_cast<double>(n)) * static_cast<double>(p) - 2.0 * logL).epsilon(1e-12));
}

TEST_CASE("aic_bic uses filter_posteriors log-likelihood") {
  using globeeyes::hmm::Matrix;
  using globeeyes::hmm::Model;
  using globeeyes::hmm::Observations;
  using globeeyes::hmm::Vector;

  const int K = 2;
  const int M = 2;

  Vector pi(K);
  pi << 0.6, 0.4;
  Matrix A(K, K);
  A << 0.7, 0.3, 0.4, 0.6;
  Matrix B(K, M);
  B << 0.5, 0.5, 0.1, 0.9;

  auto emission = std::make_unique<globeeyes::hmm::DiscreteEmission>(B);
  const Model model = Model::from_probabilities(pi, A, std::move(emission));

  Observations obs;
  obs.reserve(3);
  for (int c : {0, 1, 1}) {
    Vector x(1);
    x(0) = static_cast<double>(c);
    obs.push_back(std::move(x));
  }

  const auto info = globeeyes::hmm::aic_bic(model, obs);
  const auto filter = globeeyes::hmm::filter_posteriors(model, obs);

  REQUIRE(info.log_likelihood == Catch::Approx(filter.log_likelihood).epsilon(1e-12));
  REQUIRE(info.parameters.total() == globeeyes::hmm::count_hmm_parameters(model).total());
  REQUIRE(info.aic == Catch::Approx(globeeyes::hmm::aic_value(filter.log_likelihood, info.parameters.total()))
                         .epsilon(1e-12));
  REQUIRE(info.bic ==
          Catch::Approx(globeeyes::hmm::bic_value(filter.log_likelihood, info.parameters.total(), obs.size()))
              .epsilon(1e-12));
}

