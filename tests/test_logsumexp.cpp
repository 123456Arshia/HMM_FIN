#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "globeeyes/hmm/math/logsumexp.hpp"
#include "globeeyes/hmm/math/normalize.hpp"

#include <cmath>
#include <limits>

TEST_CASE("logsumexp is stable for large negatives") {
  globeeyes::hmm::Vector v(2);
  v << -1000.0, -1000.0;

  const double lse = globeeyes::hmm::logsumexp(v);
  REQUIRE(std::isfinite(lse));
  REQUIRE(lse == Catch::Approx(-999.3068528194401).epsilon(1e-12));
}

TEST_CASE("softmax_from_log normalizes to 1") {
  globeeyes::hmm::Vector log_v(3);
  log_v << -2.0, -1.0, -0.5;

  const auto p = globeeyes::hmm::softmax_from_log(log_v);
  REQUIRE(p.size() == 3);
  REQUIRE(p.sum() == Catch::Approx(1.0).epsilon(1e-12));
  REQUIRE((p.array() >= 0.0).all());
}

TEST_CASE("Log normalization keeps small corrections to large log scores") {
  using namespace globeeyes::hmm;
  Vector scores = Vector::Constant(2, -1e20);
  REQUIRE(log_normalize_in_place(scores) == -1e20);
  REQUIRE(scores.isApprox(Vector::Constant(2, -std::log(2.0))));
  Vector empty;
  REQUIRE_THROWS_AS(log_normalize_in_place(empty), std::invalid_argument);
  Vector impossible = Vector::Constant(2, -std::numeric_limits<Real>::infinity());
  REQUIRE_THROWS_AS(log_normalize_in_place(impossible), std::invalid_argument);
}
