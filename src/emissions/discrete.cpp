#include "globeeyes/hmm/emissions/discrete.hpp"

#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/io/json.hpp"

#include <cmath>
#include <limits>

namespace globeeyes::hmm {
namespace {

int decode_category(const Eigen::Ref<const Vector>& x) {
  if (x.size() != 1) {
    throw HMMError("DiscreteEmission::log_prob: expected 1D observation (category id)");
  }
  const Real raw = x(0);
  if (!std::isfinite(raw)) {
    throw HMMError("DiscreteEmission::log_prob: category id must be finite");
  }
  return static_cast<int>(std::llround(raw));
}

}  // namespace

DiscreteEmission::DiscreteEmission(int num_states, int num_categories)
    : k_(num_states),
      m_(num_categories),
      probs_(Matrix::Constant(num_states, num_categories, Real{1.0} / static_cast<Real>(num_categories))) {
  if (k_ <= 0 || m_ <= 0) {
    throw HMMError("DiscreteEmission: num_states and num_categories must be positive");
  }
}

DiscreteEmission::DiscreteEmission(Matrix probabilities)
    : k_(static_cast<int>(probabilities.rows())),
      m_(static_cast<int>(probabilities.cols())),
      probs_(std::move(probabilities)) {
  if (k_ <= 0 || m_ <= 0) {
    throw HMMError("DiscreteEmission: probabilities must be non-empty");
  }
  if ((probs_.array() < 0.0).any()) {
    throw HMMError("DiscreteEmission: probabilities must be non-negative");
  }
  for (int i = 0; i < k_; ++i) {
    const Real row_sum = probs_.row(i).sum();
    if (!(row_sum > 0.0) || !std::isfinite(row_sum)) {
      throw HMMError("DiscreteEmission: each state must have positive probability mass");
    }
    probs_.row(i).array() /= row_sum;
  }
}

std::unique_ptr<Emission> DiscreteEmission::clone() const {
  return std::make_unique<DiscreteEmission>(probs_);
}

std::string DiscreteEmission::type() const {
  return "discrete";
}

int DiscreteEmission::num_states() const {
  return k_;
}

int DiscreteEmission::dim() const {
  return 1;
}

int DiscreteEmission::num_categories() const {
  return m_;
}

Real DiscreteEmission::log_prob(int state, const Eigen::Ref<const Vector>& x) const {
  if (state < 0 || state >= k_) {
    throw HMMError("DiscreteEmission::log_prob: invalid state index");
  }
  const int category = decode_category(x);
  if (category < 0 || category >= m_) {
    throw HMMError("DiscreteEmission::log_prob: category out of range");
  }

  const Real p = probs_(state, category);
  if (p <= 0.0) {
    return -std::numeric_limits<Real>::infinity();
  }
  return std::log(p);
}

void DiscreteEmission::m_step(const Observations& observations, const Eigen::Ref<const Matrix>& gamma) {
  const Index t = static_cast<Index>(observations.size());
  if (t == 0) {
    throw HMMError("DiscreteEmission::m_step: empty observations");
  }
  if (gamma.rows() != t || gamma.cols() != k_) {
    throw HMMError("DiscreteEmission::m_step: gamma shape mismatch");
  }

  Matrix counts = Matrix::Zero(k_, m_);
  for (Index row = 0; row < t; ++row) {
    const int category = decode_category(observations[static_cast<std::size_t>(row)]);
    if (category < 0 || category >= m_) {
      throw HMMError("DiscreteEmission::m_step: category out of range");
    }
    for (int i = 0; i < k_; ++i) {
      counts(i, category) += gamma(row, i);
    }
  }

  constexpr Real kEps = 1e-12;
  for (int i = 0; i < k_; ++i) {
    counts.row(i).array() += kEps;
    const Real row_sum = counts.row(i).sum();
    probs_.row(i) = counts.row(i) / row_sum;
  }
}

nlohmann::json DiscreteEmission::to_json() const {
  nlohmann::json j;
  j["type"] = type();
  j["K"] = k_;
  j["categories"] = m_;
  j["probabilities"] = matrix_to_json(probs_);
  return j;
}

std::unique_ptr<DiscreteEmission> DiscreteEmission::from_json(const nlohmann::json& j) {
  if (!j.is_object()) {
    throw HMMError("DiscreteEmission::from_json: expected object");
  }
  const int k = j.at("K").get<int>();
  const int m = j.at("categories").get<int>();
  Matrix probs = matrix_from_json(j.at("probabilities"), k, m);
  return std::make_unique<DiscreteEmission>(std::move(probs));
}

const Matrix& DiscreteEmission::probabilities() const {
  return probs_;
}

}  // namespace globeeyes::hmm

