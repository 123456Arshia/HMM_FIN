#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "globeeyes/hmm/emissions/gaussian.hpp"
#include "globeeyes/hmm/emissions/student_t.hpp"
#include "globeeyes/hmm/model.hpp"

#include <nlohmann/json.hpp>

TEST_CASE("student_t has heavier tails than gaussian for large deviations") {
  using globeeyes::hmm::Matrix;
  using globeeyes::hmm::Vector;

  const int K = 1;
  const int d = 1;

  Matrix means(K, d);
  means << 0.0;
  Matrix vars(K, d);
  vars << 1.0;
  Vector nus(K);
  nus << 3.0;

  globeeyes::hmm::GaussianDiagEmission gaussian(means, vars);
  globeeyes::hmm::StudentTDiagEmission student_t(means, vars, nus);

  Vector x(d);
  x << 10.0;

  const double lg = gaussian.log_prob(0, x);
  const double lt = student_t.log_prob(0, x);
  REQUIRE(lt > lg);
}

TEST_CASE("model JSON roundtrip preserves Student-t emission parameters") {
  using globeeyes::hmm::Matrix;
  using globeeyes::hmm::Model;
  using globeeyes::hmm::Vector;

  const int K = 2;
  const int d = 1;

  Vector pi(K);
  pi << 0.4, 0.6;

  Matrix A(K, K);
  A << 0.9, 0.1, 0.2, 0.8;

  Matrix means(K, d);
  means << 0.0, 1.0;
  Matrix vars(K, d);
  vars << 1.0, 4.0;
  Vector nus(K);
  nus << 4.0, 8.0;

  auto emission = std::make_unique<globeeyes::hmm::StudentTDiagEmission>(means, vars, nus);
  Model model = Model::from_probabilities(pi, A, std::move(emission));

  const nlohmann::json j = model.to_json();
  Model roundtripped = Model::from_json(j);

  const auto* e = dynamic_cast<const globeeyes::hmm::StudentTDiagEmission*>(&roundtripped.emission());
  REQUIRE(e != nullptr);
  REQUIRE(e->means().isApprox(means, 1e-12));
  REQUIRE(e->variances().isApprox(vars, 1e-12));
  REQUIRE(e->nus().isApprox(nus, 1e-12));
}

