#include <catch2/catch_test_macros.hpp>

#include "globeeyes/hmm/emissions/gaussian.hpp"
#include "globeeyes/hmm/model.hpp"

#include <nlohmann/json.hpp>

TEST_CASE("model JSON roundtrip preserves parameters") {
  using globeeyes::hmm::Matrix;
  using globeeyes::hmm::Model;
  using globeeyes::hmm::Vector;

  const int K = 2;
  const int d = 2;

  Vector pi(K);
  pi << 0.3, 0.7;

  Matrix A(K, K);
  A << 0.9, 0.1, 0.2, 0.8;

  Matrix means(K, d);
  means << 0.0, 0.1, 1.0, 1.1;
  Matrix vars(K, d);
  vars << 1.0, 2.0, 3.0, 4.0;

  auto emission = std::make_unique<globeeyes::hmm::GaussianDiagEmission>(means, vars);
  Model model = Model::from_probabilities(pi, A, std::move(emission));

  const nlohmann::json j = model.to_json();
  Model roundtripped = Model::from_json(j);

  REQUIRE(roundtripped.pi().isApprox(model.pi(), 1e-12));
  REQUIRE(roundtripped.a().isApprox(model.a(), 1e-12));

  const auto* g = dynamic_cast<const globeeyes::hmm::GaussianDiagEmission*>(&roundtripped.emission());
  REQUIRE(g != nullptr);
  REQUIRE(g->means().isApprox(means, 1e-12));
  REQUIRE(g->variances().isApprox(vars, 1e-12));
}

