#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "globeeyes/hmm/algorithms/viterbi.hpp"
#include "globeeyes/hmm/emissions/discrete.hpp"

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

TEST_CASE("viterbi matches brute force argmax on small discrete HMM") {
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
  const auto vit = globeeyes::hmm::viterbi_decode(model, observations);

  double best_p = -1.0;
  std::vector<int> best_states;

  for (int s0 = 0; s0 < K; ++s0) {
    for (int s1 = 0; s1 < K; ++s1) {
      for (int s2 = 0; s2 < K; ++s2) {
        const int states[3] = {s0, s1, s2};
        double p = pi(s0) * B(s0, static_cast<int>(observations[0](0)));
        p *= A(s0, s1) * B(s1, static_cast<int>(observations[1](0)));
        p *= A(s1, s2) * B(s2, static_cast<int>(observations[2](0)));

        if (p > best_p) {
          best_p = p;
          best_states.assign(states, states + 3);
        }
      }
    }
  }

  REQUIRE(vit.states == best_states);
  REQUIRE(vit.log_probability == Catch::Approx(std::log(best_p)).epsilon(1e-12));
}
