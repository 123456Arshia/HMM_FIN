#include "globeeyes/hmm/model.hpp"

#include "globeeyes/hmm/emissions/factory.hpp"
#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/io/json.hpp"
#include "globeeyes/hmm/math/logsumexp.hpp"

#include <cmath>
#include <limits>
#include <utility>

#include <nlohmann/json.hpp>

namespace globeeyes::hmm {
namespace {

bool is_bad_log_prob(Real v) {
  return std::isnan(v) || v == std::numeric_limits<Real>::infinity();
}

}  // namespace

Model::Model(Vector log_pi, Matrix log_a, std::unique_ptr<Emission> emission)
    : log_pi_(std::move(log_pi)), log_a_(std::move(log_a)), emission_(std::move(emission)) {
  validate();
}

Model::Model(const Model& other) : log_pi_(other.log_pi_), log_a_(other.log_a_) {
  if (other.emission_) {
    emission_ = other.emission_->clone();
  }
}

Model& Model::operator=(const Model& other) {
  if (this == &other) {
    return *this;
  }
  log_pi_ = other.log_pi_;
  log_a_ = other.log_a_;
  emission_.reset();
  if (other.emission_) {
    emission_ = other.emission_->clone();
  }
  return *this;
}

Model Model::from_probabilities(const Vector& pi, const Matrix& a, std::unique_ptr<Emission> emission) {
  if (pi.size() == 0) {
    throw HMMError("Model::from_probabilities: pi must be non-empty");
  }
  if (a.rows() != a.cols() || a.rows() != pi.size()) {
    throw HMMError("Model::from_probabilities: A must be KxK with K == pi.size()");
  }
  if (!emission) {
    throw HMMError("Model::from_probabilities: emission must be non-null");
  }

  Vector log_pi = pi.array().log().matrix();
  Matrix log_a = a.array().log().matrix();
  return Model(std::move(log_pi), std::move(log_a), std::move(emission));
}

int Model::num_states() const {
  return static_cast<int>(log_pi_.size());
}

int Model::dim() const {
  if (!emission_) {
    return 0;
  }
  return emission_->dim();
}

const Vector& Model::log_pi() const {
  return log_pi_;
}

const Matrix& Model::log_a() const {
  return log_a_;
}

Vector Model::pi() const {
  return log_pi_.array().exp().matrix();
}

Matrix Model::a() const {
  return log_a_.array().exp().matrix();
}

const Emission& Model::emission() const {
  if (!emission_) {
    throw HMMError("Model::emission: null emission");
  }
  return *emission_;
}

Emission& Model::emission() {
  if (!emission_) {
    throw HMMError("Model::emission: null emission");
  }
  return *emission_;
}

void Model::set_log_pi(Vector log_pi) {
  log_pi_ = std::move(log_pi);
  validate();
}

void Model::set_log_a(Matrix log_a) {
  log_a_ = std::move(log_a);
  validate();
}

void Model::validate() const {
  if (!emission_) {
    throw HMMError("Model::validate: emission is null");
  }
  const int k = num_states();
  if (k <= 0) {
    throw HMMError("Model::validate: K must be positive");
  }
  if (log_a_.rows() != k || log_a_.cols() != k) {
    throw HMMError("Model::validate: log_a must be KxK");
  }
  if (emission_->num_states() != k) {
    throw HMMError("Model::validate: emission state count mismatch");
  }
  if (emission_->dim() <= 0) {
    throw HMMError("Model::validate: emission dim must be positive");
  }

  for (Index i = 0; i < log_pi_.size(); ++i) {
    if (is_bad_log_prob(log_pi_(i))) {
      throw HMMError("Model::validate: invalid log_pi entry");
    }
  }
  for (Index r = 0; r < log_a_.rows(); ++r) {
    for (Index c = 0; c < log_a_.cols(); ++c) {
      if (is_bad_log_prob(log_a_(r, c))) {
        throw HMMError("Model::validate: invalid log_a entry");
      }
    }
  }

  const Real log_pi_norm = logsumexp(log_pi_);
  if (!std::isfinite(log_pi_norm)) {
    throw HMMError("Model::validate: log_pi normalizer not finite");
  }
  if (std::abs(log_pi_norm) > 1e-6) {
    throw HMMError("Model::validate: log_pi must sum to 1 in probability space");
  }

  for (Index r = 0; r < log_a_.rows(); ++r) {
    const Real row_norm = logsumexp(log_a_.row(r));
    if (!std::isfinite(row_norm)) {
      throw HMMError("Model::validate: log_a row normalizer not finite");
    }
    if (std::abs(row_norm) > 1e-6) {
      throw HMMError("Model::validate: each log_a row must sum to 1 in probability space");
    }
  }
}

nlohmann::json Model::to_json() const {
  nlohmann::json j;
  j["schema"] = "globeeyes.hmm.model.v1";
  j["K"] = num_states();
  j["d"] = dim();
  j["pi"] = vector_to_json(pi());
  j["A"] = matrix_to_json(a());
  j["emission"] = emission().to_json();
  return j;
}

Model Model::from_json(const nlohmann::json& j) {
  if (!j.is_object()) {
    throw HMMError("Model::from_json: expected object");
  }
  if (j.contains("schema")) {
    const auto schema = j.at("schema").get<std::string>();
    if (schema != "globeeyes.hmm.model.v1") {
      throw HMMError("Model::from_json: unsupported schema: " + schema);
    }
  }
  const int k = j.at("K").get<int>();
  const int d = j.contains("d") ? j.at("d").get<int>() : -1;
  if (d != -1 && d <= 0) {
    throw HMMError("Model::from_json: d must be positive");
  }
  const auto pi = vector_from_json(j.at("pi"), k);
  const auto a = matrix_from_json(j.at("A"), k, k);
  auto emission = emission_from_json(j.at("emission"));
  Model model = from_probabilities(pi, a, std::move(emission));
  if (d != -1 && model.dim() != d) {
    throw HMMError("Model::from_json: emission dim does not match d");
  }
  return model;
}

}  // namespace globeeyes::hmm
