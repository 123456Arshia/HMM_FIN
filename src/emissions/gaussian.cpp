#include "globeeyes/hmm/emissions/gaussian.hpp"

#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/io/json.hpp"

#include <cmath>
#include <limits>

namespace globeeyes::hmm {
namespace {

constexpr Real kLogTwoPi = 1.8378770664093453;  // log(2*pi)

}  // namespace

GaussianDiagEmission::GaussianDiagEmission(int num_states, int dim)
    : k_(num_states),
      d_(dim),
      means_(Matrix::Zero(num_states, dim)),
      variances_(Matrix::Ones(num_states, dim)) {
  if (k_ <= 0 || d_ <= 0) {
    throw HMMError("GaussianDiagEmission: num_states and dim must be positive");
  }
}

GaussianDiagEmission::GaussianDiagEmission(Matrix means, Matrix variances)
    : k_(static_cast<int>(means.rows())),
      d_(static_cast<int>(means.cols())),
      means_(std::move(means)),
      variances_(std::move(variances)) {
  if (k_ <= 0 || d_ <= 0) {
    throw HMMError("GaussianDiagEmission: means must be non-empty");
  }
  if (variances_.rows() != k_ || variances_.cols() != d_) {
    throw HMMError("GaussianDiagEmission: variances shape mismatch");
  }
  if ((variances_.array() <= 0.0).any()) {
    throw HMMError("GaussianDiagEmission: variances must be positive");
  }
}

std::unique_ptr<Emission> GaussianDiagEmission::clone() const {
  auto emission = std::make_unique<GaussianDiagEmission>(means_, variances_);
  emission->min_variance_ = min_variance_;
  return emission;
}

std::string GaussianDiagEmission::type() const {
  return "gaussian_diag";
}

int GaussianDiagEmission::num_states() const {
  return k_;
}

int GaussianDiagEmission::dim() const {
  return d_;
}

Real GaussianDiagEmission::log_prob(int state, const Eigen::Ref<const Vector>& x) const {
  if (state < 0 || state >= k_) {
    throw HMMError("GaussianDiagEmission::log_prob: invalid state index");
  }
  if (x.size() != d_) {
    throw HMMError("GaussianDiagEmission::log_prob: observation dimension mismatch");
  }

  const Eigen::ArrayXd var = variances_.row(state).transpose().array().max(min_variance_);
  const Eigen::ArrayXd diff = x.array() - means_.row(state).transpose().array();

  const Real log_det = var.log().sum();
  const Real quad = (diff.square() / var).sum();
  return -0.5 * (static_cast<Real>(d_) * kLogTwoPi + log_det + quad);
}

void GaussianDiagEmission::m_step(const Observations& observations, const Eigen::Ref<const Matrix>& gamma) {
  const Index t = static_cast<Index>(observations.size());
  if (t == 0) {
    throw HMMError("GaussianDiagEmission::m_step: empty observations");
  }
  if (gamma.rows() != t || gamma.cols() != k_) {
    throw HMMError("GaussianDiagEmission::m_step: gamma shape mismatch");
  }

  for (Index row = 0; row < t; ++row) {
    if (observations[static_cast<std::size_t>(row)].size() != d_) {
      throw HMMError("GaussianDiagEmission::m_step: observation dimension mismatch");
    }
  }

  for (int i = 0; i < k_; ++i) {
    const Real weight_sum = gamma.col(i).sum();
    if (!(weight_sum > 0.0) || !std::isfinite(weight_sum)) {
      continue;
    }

    Vector mean = Vector::Zero(d_);
    for (Index row = 0; row < t; ++row) {
      mean.noalias() += gamma(row, i) * observations[static_cast<std::size_t>(row)];
    }
    mean.array() /= weight_sum;

    Vector var = Vector::Zero(d_);
    for (Index row = 0; row < t; ++row) {
      const Vector diff = observations[static_cast<std::size_t>(row)] - mean;
      var.array() += gamma(row, i) * diff.array().square();
    }
    var.array() /= weight_sum;
    var.array() = var.array().max(min_variance_);

    means_.row(i) = mean.transpose();
    variances_.row(i) = var.transpose();
  }
}

nlohmann::json GaussianDiagEmission::to_json() const {
  nlohmann::json j;
  j["type"] = type();
  j["K"] = k_;
  j["d"] = d_;
  j["means"] = matrix_to_json(means_);
  j["variances"] = matrix_to_json(variances_);
  j["min_variance"] = min_variance_;
  return j;
}

std::unique_ptr<GaussianDiagEmission> GaussianDiagEmission::from_json(const nlohmann::json& j) {
  if (!j.is_object()) {
    throw HMMError("GaussianDiagEmission::from_json: expected object");
  }
  const int k = dimension_from_json(j, "K");
  const int d = dimension_from_json(j, "d");
  Matrix means = matrix_from_json(j.at("means"), k, d);
  Matrix variances = matrix_from_json(j.at("variances"), k, d);
  auto emission = std::make_unique<GaussianDiagEmission>(std::move(means), std::move(variances));
  if (j.contains("min_variance")) {
    emission->set_min_variance(finite_real_from_json(j.at("min_variance")));
  }
  return emission;
}

const Matrix& GaussianDiagEmission::means() const {
  return means_;
}

const Matrix& GaussianDiagEmission::variances() const {
  return variances_;
}

void GaussianDiagEmission::set_means(Matrix means) {
  if (means.rows() != k_ || means.cols() != d_) {
    throw HMMError("GaussianDiagEmission::set_means: shape mismatch");
  }
  means_ = std::move(means);
}

void GaussianDiagEmission::set_variances(Matrix variances) {
  if (variances.rows() != k_ || variances.cols() != d_) {
    throw HMMError("GaussianDiagEmission::set_variances: shape mismatch");
  }
  if ((variances.array() <= 0.0).any()) {
    throw HMMError("GaussianDiagEmission::set_variances: variances must be positive");
  }
  variances_ = std::move(variances);
}

void GaussianDiagEmission::set_min_variance(Real min_variance) {
  if (!(min_variance > 0.0) || !std::isfinite(min_variance)) {
    throw HMMError("GaussianDiagEmission::set_min_variance: must be finite and positive");
  }
  min_variance_ = min_variance;
}

}  // namespace globeeyes::hmm

