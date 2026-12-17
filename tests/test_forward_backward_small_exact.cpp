#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "globeeyes/hmm/algorithms/forward_backward.hpp"
#include "globeeyes/hmm/emissions/discrete.hpp"
#include "globeeyes/hmm/error.hpp"

#include <cmath>
#include <vector>

namespace {

globeeyes::hmm::Observations make_observations(const std::vector<int>& categories) {
  globeeyes::hmm::Observations obs;
  obs.reserve(categories.size());
  for (int c : categories) {
    globeeyes::hmm::Vector x(1);
    x(0) = static_cast<double>(c);
    obs.push_back(std::move(x));
  }
  return obs;
}

}  // namespace

TEST_CASE("forward_backward matches brute force on small discrete HMM") {
  using globeeyes::hmm::Matrix;
  using globeeyes::hmm::Model;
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
  Model model = Model::from_probabilities(pi, A, std::move(emission));

  const auto observations = make_observations({0, 1, 1});
  const auto fb = globeeyes::hmm::forward_backward(model, observations);

  const int T = static_cast<int>(observations.size());
  Matrix gamma_bruteforce = Matrix::Zero(T, K);
  double total = 0.0;

  for (int s0 = 0; s0 < K; ++s0) {
    for (int s1 = 0; s1 < K; ++s1) {
      for (int s2 = 0; s2 < K; ++s2) {
        const int states[3] = {s0, s1, s2};
        double p = pi(s0) * B(s0, static_cast<int>(observations[0](0)));
        p *= A(s0, s1) * B(s1, static_cast<int>(observations[1](0)));
        p *= A(s1, s2) * B(s2, static_cast<int>(observations[2](0)));

        total += p;
        for (int t = 0; t < T; ++t) {
          gamma_bruteforce(t, states[t]) += p;
        }
      }
    }
  }

  gamma_bruteforce.array() /= total;

  REQUIRE(fb.log_likelihood == Catch::Approx(std::log(total)).epsilon(1e-12));
  REQUIRE(fb.gamma.rows() == T);
  REQUIRE(fb.gamma.cols() == K);

  for (int t = 0; t < T; ++t) {
    for (int i = 0; i < K; ++i) {
      REQUIRE(fb.gamma(t, i) == Catch::Approx(gamma_bruteforce(t, i)).epsilon(1e-12));
    }
  }
}

TEST_CASE("Discrete inference and training reject invalid categories before narrowing") {
  using namespace globeeyes::hmm;
  DiscreteEmission emission(1, 2);
  for (Real category : {-0.1, 0.4, 2.0, 4294967296.0, 1e300}) {
    const Vector x = Vector::Constant(1, category);
    REQUIRE_THROWS_AS(emission.log_prob(0, x), HMMError);
    REQUIRE_THROWS_AS(emission.m_step({x}, Matrix::Ones(1, 1)), HMMError);
  }
}
