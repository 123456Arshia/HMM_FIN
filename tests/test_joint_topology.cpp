#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "globeeyes/hmm/emissions/discrete.hpp"
#include "globeeyes/hmm/topology/FHMM.hpp"
#include "globeeyes/hmm/topology/HHMM.HPP"

#include <cmath>
#include <memory>
#include <vector>

namespace {

using namespace globeeyes::hmm;

Model categorical(const Vector& pi, const Matrix& a, const Matrix& b) {
  return Model::from_probabilities(pi, a, std::make_unique<DiscreteEmission>(b));
}

TEST_CASE("Joint smoothing and decoding match enumeration of all 216 paths") {
  Vector p(2), q(3);
  p << 0.65, 0.35;
  q << 0.10, 0.15, 0.75;
  Matrix a(2, 2), b(2, 2), c(3, 3), d(3, 2);
  a << 0.75, 0.25, 0.18, 0.82;
  b << 0.93, 0.07, 0.08, 0.92;
  c << 0.70, 0.20, 0.10,
       0.20, 0.70, 0.10,
       0.80, 0.15, 0.05;
  d << 0.90, 0.10, 0.45, 0.55, 0.05, 0.95;

  const std::vector<Model> components{categorical(p, a, b), categorical(q, c, d)};
  const Observations obs{Eigen::Vector2d(0, 1), Eigen::Vector2d(1, 1), Eigen::Vector2d(1, 0)};

  auto check = [&](const auto& hmm, bool reset_on_change) {
    REQUIRE(hmm.dim() == 2);
    REQUIRE(hmm.num_states() == 6);
    for (int s = 0; s < 6; ++s) {
      REQUIRE(hmm.decode_state(s) == std::vector<int>{s / 3, s % 3});
    }

    // Enumerate in probability space, independently of the inference implementation.
    auto transition = [&](int i, int j) {
      const bool reset = reset_on_change && i / 3 != j / 3;
      return a(i / 3, j / 3) * (reset ? q(j % 3) : c(i % 3, j % 3));
    };
    Matrix gamma = Matrix::Zero(3, 6);
    double total = 0.0, best = 0.0;
    std::vector<int> best_path;
    for (int i = 0; i < 6; ++i) {
      for (int j = 0; j < 6; ++j) {
        for (int k = 0; k < 6; ++k) {
          const int path[] = {i, j, k};
          double prob = p(i / 3) * q(i % 3) * transition(i, j) * transition(j, k);
          for (int t = 0; t < 3; ++t) {
            prob *= b(path[t] / 3, static_cast<int>(obs[t](0))) * d(path[t] % 3, static_cast<int>(obs[t](1)));
          }
          total += prob;
          for (int t = 0; t < 3; ++t) {
            gamma(t, path[t]) += prob;
          }
          if (prob > best) {
            best = prob;
            best_path = {i, j, k};
          }
        }
      }
    }

    const auto fb = hmm.smooth(obs);
    REQUIRE(fb.log_likelihood == Catch::Approx(std::log(total)).epsilon(1e-12));
    REQUIRE(fb.gamma.isApprox(gamma / total, 1e-12));
    const auto vit = hmm.viterbi(obs);
    REQUIRE(vit.log_probability == Catch::Approx(std::log(best)).epsilon(1e-12));
    REQUIRE(vit.states == best_path);
  };

  SECTION("Factorial chains evolve independently") { check(FactorialHMM(components), false); }
  SECTION("Hierarchical levels reset on parent change") { check(HierarchicalHMM(components), true); }
}

TEST_CASE("A joint emission can reveal whether the two hidden states agree") {
  const Model model = categorical(Eigen::Vector2d(0.75, 0.25), Matrix::Identity(2, 2), Matrix::Identity(2, 2));
  Matrix equality(4, 2);
  equality << 0, 1, 1, 0, 1, 0, 0, 1;
  auto check = [](const auto& hmm) {
    REQUIRE(hmm.dim() == 1);
    const Observations obs{Vector::Ones(1)};
    const auto fb = hmm.smooth(obs);
    REQUIRE(fb.log_likelihood == Catch::Approx(std::log(10.0 / 16.0)));
    REQUIRE(fb.gamma.isApprox(Eigen::RowVector4d(0.9, 0.0, 0.0, 0.1), 1e-12));
    const auto vit = hmm.viterbi(obs);
    REQUIRE(vit.states == std::vector<int>{0});
    REQUIRE(vit.log_probability == Catch::Approx(std::log(9.0 / 16.0)));
  };
  check(FactorialHMM({model, model}, std::make_unique<DiscreteEmission>(equality)));
  check(HierarchicalHMM({model, model}, std::make_unique<DiscreteEmission>(equality)));
}

TEST_CASE("Root changes reset descendants even when the middle state stays the same") {
  const Vector pi = Eigen::Vector2d(1, 0);
  const Matrix identity = Matrix::Identity(2, 2);
  Matrix flip(2, 2);
  flip << 0, 1, 1, 0;
  const auto toggling = categorical(pi, flip, identity);
  const HierarchicalHMM hmm({toggling, categorical(pi, identity, identity), toggling});
  const Observations obs{Vector::Zero(3), Eigen::Vector3d(1, 0, 0)};
  REQUIRE(hmm.smooth(obs).gamma(1, 4) == Catch::Approx(1.0));
  REQUIRE(hmm.viterbi(obs).states == std::vector<int>{0, 4});
}

TEST_CASE("Joint models reject invalid state layouts and incompatible observations") {
  const auto model = categorical(Eigen::Vector2d(1, 0), Matrix::Identity(2, 2), Matrix::Identity(2, 2));
  REQUIRE_THROWS_AS(FactorialHMM({}), HMMError);
  REQUIRE_THROWS_AS(HierarchicalHMM({}), HMMError);
  REQUIRE_THROWS_AS(FactorialHMM(std::vector<Model>(32, model)), HMMError);
  REQUIRE_THROWS_AS(HierarchicalHMM({model, model}, std::make_unique<DiscreteEmission>(3, 2)), HMMError);

  auto check = [](const auto& hmm) {
    REQUIRE_THROWS_AS(hmm.decode_state(-1), HMMError);
    REQUIRE_THROWS_AS(hmm.decode_state(4), HMMError);
    REQUIRE_THROWS_AS(hmm.smooth({Vector::Zero(2), Vector::Zero(1)}), HMMError);
    REQUIRE_THROWS_AS(hmm.viterbi({Vector::Zero(3)}), HMMError);
    // The second tuple can emit this observation, but it is unreachable.
    const Observations impossible{Vector::Zero(2), Eigen::Vector2d(0, 1)};
    REQUIRE_THROWS_AS(hmm.smooth(impossible), HMMError);
    REQUIRE_THROWS_AS(hmm.viterbi(impossible), HMMError);
  };
  check(FactorialHMM({model, model}));
  check(HierarchicalHMM({model, model}));
}

}  // namespace
