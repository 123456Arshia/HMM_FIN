#include <catch2/catch_test_macros.hpp>

#include "globeeyes/hmm/emissions/gaussian.hpp"
#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/model.hpp"

#include <limits>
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

TEST_CASE("JSON dimensions are checked before narrowing or inferring shapes") {
  using globeeyes::hmm::HMMError;
  using globeeyes::hmm::Model;
  using nlohmann::json;

  auto model = json::parse(R"({
    "K": 1, "pi": [1], "A": [[1]],
    "emission": {"type": "gaussian_diag", "K": 1, "d": 1, "means": [[0]], "variances": [[1]]}
  })");
  REQUIRE(Model::from_json(model).dim() == 1);  // Top-level d can be omitted.
  model["d"] = 1;
  const auto invalid = json::parse("[-1, 0, 1.5, 4294967297, 18446744073709551615, true]");
  auto check_dimension = [&](const char* path) {
    const json::json_pointer field(path);
    for (const auto& value : invalid) {
      CAPTURE(path, value);
      auto bad = model;
      bad.at(field) = value;
      REQUIRE_THROWS_AS(Model::from_json(bad), HMMError);
    }
  };
  check_dimension("/K");
  check_dimension("/d");
  check_dimension("/emission/K");
  check_dimension("/emission/d");
  model["emission"]["type"] = "student_t_diag";
  model["emission"]["nu"] = {5};
  REQUIRE_NOTHROW(Model::from_json(model));
  check_dimension("/emission/K");
  check_dimension("/emission/d");
  model["emission"] = json::parse(R"({"type":"discrete","K":1,"categories":1,"probabilities":[[1]]})");
  REQUIRE_NOTHROW(Model::from_json(model));
  check_dimension("/emission/K");
  check_dimension("/emission/categories");
}

TEST_CASE("JSON model parameters must be finite numbers") {
  using globeeyes::hmm::HMMError;
  using globeeyes::hmm::Model;
  using nlohmann::json;
  // Programmatically constructed JSON can hold non-finite values.
  const auto model = json::parse(R"({
    "K": 1, "pi": [1], "A": [[1]],
    "emission": {"type": "gaussian_diag", "K": 1, "d": 1, "means": [[0]], "variances": [[1]]}
  })");
  const auto invalid = json::array({std::numeric_limits<double>::infinity(),
                                    std::numeric_limits<double>::quiet_NaN(), true, "1"});
  for (const auto* path : {"/pi/0", "/A/0/0", "/emission/means/0/0", "/emission/variances/0/0"}) {
    for (const auto& value : invalid) {
      CAPTURE(path, value);
      auto bad = model;
      bad.at(json::json_pointer(path)) = value;
      REQUIRE_THROWS_AS(Model::from_json(bad), HMMError);
    }
  }
}

