#include <catch2/catch_test_macros.hpp>

#include "globeeyes/hmm/algorithms/forecast.hpp"
#include "globeeyes/hmm/math/normalize.hpp"

#include <random>

TEST_CASE("transition_power matches repeated multiplication") {
  using globeeyes::hmm::Matrix;
  using globeeyes::hmm::Vector;

  const int K = 3;
  std::mt19937 rng(42);
  std::uniform_real_distribution<double> dist(0.01, 1.0);

  Matrix A(K, K);
  for (int i = 0; i < K; ++i) {
    Vector row(K);
    for (int j = 0; j < K; ++j) {
      row(j) = dist(rng);
    }
    globeeyes::hmm::normalize_in_place(row);
    A.row(i) = row.transpose();
  }

  const auto A0 = globeeyes::hmm::transition_power(A, 0);
  REQUIRE(A0.isApprox(Matrix::Identity(K, K), 1e-12));

  const auto A1 = globeeyes::hmm::transition_power(A, 1);
  REQUIRE(A1.isApprox(A, 1e-12));

  const auto A2 = globeeyes::hmm::transition_power(A, 2);
  REQUIRE(A2.isApprox(A * A, 1e-12));
}

TEST_CASE("forecast_distribution matches A^h") {
  using globeeyes::hmm::Matrix;
  using globeeyes::hmm::Vector;

  const int K = 3;
  Matrix A(K, K);
  A << 0.7, 0.2, 0.1, 0.1, 0.8, 0.1, 0.2, 0.3, 0.5;

  Vector gamma(K);
  gamma << 0.2, 0.3, 0.5;

  const int h = 4;
  const auto p = globeeyes::hmm::forecast_distribution(gamma, A, h);
  const auto Apow = globeeyes::hmm::transition_power(A, h);
  const auto expected = Apow.transpose() * gamma;

  REQUIRE(p.isApprox(expected, 1e-12));
}

