#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "globeeyes/hmm/algorithms/forward_backward.hpp"
#include "globeeyes/hmm/emissions/discrete.hpp"
#include "globeeyes/hmm/emissions/gaussian.hpp"
#include "globeeyes/hmm/topology/ARHMM.HPP"
#include "globeeyes/hmm/topology/FHMM.hpp"
#include "globeeyes/hmm/topology/HHMM.HPP"
#include "globeeyes/hmm/topology/LHMM.HPP"
#include "globeeyes/hmm/topology/NSHMM.HPP"
#include "globeeyes/hmm/topology/hidden_markov_model.hpp"
#include "globeeyes/hmm/topology/hidden_semimarkov_model.hpp"

TEST_CASE("LHMM transitions are left-to-right") {
  const int K = 5;
  const auto A = globeeyes::hmm::make_left_to_right_transition(K, 2, 0.8);
  REQUIRE(globeeyes::hmm::is_left_to_right_transition(A, 2));
}

TEST_CASE("ARHMM lagged observations concatenate current and previous") {
  using globeeyes::hmm::Observation;
  using globeeyes::hmm::Observations;
  using globeeyes::hmm::Vector;

  Observations obs;
  obs.reserve(2);

  Vector x0(2);
  x0 << 1.0, 2.0;
  obs.push_back(x0);

  Vector x1(2);
  x1 << 3.0, 4.0;
  obs.push_back(x1);

  Vector prev0(2);
  prev0 << -1.0, -2.0;

  const Observations lagged = globeeyes::hmm::make_lagged_observations(obs, prev0);
  REQUIRE(lagged.size() == 2);
  REQUIRE(lagged[0].size() == 4);
  REQUIRE(lagged[1].size() == 4);

  REQUIRE(lagged[0].head(2).isApprox(x0, 1e-12));
  REQUIRE(lagged[0].tail(2).isApprox(prev0, 1e-12));
  REQUIRE(lagged[1].head(2).isApprox(x1, 1e-12));
  REQUIRE(lagged[1].tail(2).isApprox(x0, 1e-12));
}

TEST_CASE("NSHMM forward-backward matches stationary HMM when A_t is constant") {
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

  Observations obs;
  obs.reserve(3);
  for (int c : {0, 1, 1}) {
    Vector x(1);
    x(0) = static_cast<double>(c);
    obs.push_back(std::move(x));
  }

  {
    auto emission = std::make_unique<globeeyes::hmm::DiscreteEmission>(B);
    const Model hmm = Model::from_probabilities(pi, A, std::move(emission));
    const auto fb = globeeyes::hmm::forward_backward(hmm, obs);

    std::vector<Matrix> As;
    As.assign(obs.size() - 1, A);

    auto emission_ns = std::make_unique<globeeyes::hmm::DiscreteEmission>(B);
    const globeeyes::hmm::NonStationaryModel nshmm =
        globeeyes::hmm::NonStationaryModel::from_probabilities(pi, As, std::move(emission_ns));

    const auto ns_fb = globeeyes::hmm::forward_backward_nonstationary(nshmm, obs);

    REQUIRE(ns_fb.log_likelihood == Catch::Approx(fb.log_likelihood).epsilon(1e-12));
    REQUIRE(ns_fb.gamma.isApprox(fb.gamma, 1e-12));
  }
}

TEST_CASE("HiddenSemiMarkovModel validates normalized durations") {
  using globeeyes::hmm::HiddenSemiMarkovModel;
  using globeeyes::hmm::Matrix;
  using globeeyes::hmm::Vector;

  const int K = 2;
  const int d = 1;
  const int D = 3;

  Vector pi(K);
  pi << 0.3, 0.7;
  Matrix A(K, K);
  A << 0.9, 0.1, 0.2, 0.8;

  Matrix durations(K, D);
  durations << 0.2, 0.3, 0.5, 0.1, 0.3, 0.6;

  Matrix means(K, d);
  means << 0.0, 1.0;
  Matrix vars(K, d);
  vars << 1.0, 2.0;
  auto emission = std::make_unique<globeeyes::hmm::GaussianDiagEmission>(means, vars);

  const HiddenSemiMarkovModel hsmm = HiddenSemiMarkovModel::from_probabilities(pi, A, durations, std::move(emission));
  REQUIRE(hsmm.num_states() == K);
  REQUIRE(hsmm.max_duration() == D);
}

TEST_CASE("HHMM and FHMM stubs construct but inference throws") {
  using globeeyes::hmm::FactorialHMM;
  using globeeyes::hmm::HierarchicalHMM;
  using globeeyes::hmm::Matrix;
  using globeeyes::hmm::Model;
  using globeeyes::hmm::Vector;

  const int K = 2;
  const int d = 1;

  Vector pi(K);
  pi << 0.5, 0.5;
  Matrix A(K, K);
  A << 0.9, 0.1, 0.2, 0.8;

  Matrix means(K, d);
  means << 0.0, 1.0;
  Matrix vars(K, d);
  vars << 1.0, 1.0;
  auto emission = std::make_unique<globeeyes::hmm::GaussianDiagEmission>(means, vars);
  const Model model = Model::from_probabilities(pi, A, std::move(emission));

  HierarchicalHMM hhmm({model});
  FactorialHMM fhmm({model});

  globeeyes::hmm::Observations empty;
  REQUIRE_THROWS(hhmm.smooth(empty));
  REQUIRE_THROWS(fhmm.smooth(empty));
}
