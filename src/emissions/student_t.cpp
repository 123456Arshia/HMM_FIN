#include "globeeyes/hmm/emissions/student_t.hpp"

#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/io/json.hpp"

#include <cmath>
#include <limits>

namespace globeeyes::hmm {
namespace {

constexpr Real kLogPi = 1.1447298858494002;  // log(pi)

bool is_positive_finite(Real x) {
  return x > 0.0 && std::isfinite(x);
}

}  // namespace

StudentTDiagEmission::StudentTDiagEmission(int num_states, int dim)
    : k_(num_states),
      d_(dim),
      means_(Matrix::Zero(num_states, dim)),
      variances_(Matrix::Ones(num_states, dim)),
      nus_(Vector::Constant(num_states, 5.0)) {
  if (k_ <= 0 || d_ <= 0) {
    throw HMMError("StudentTDiagEmission: num_states and dim must be positive");
  }
}

StudentTDiagEmission::StudentTDiagEmission(Matrix means, Matrix variances, Vector nus)
    : k_(static_cast<int>(means.rows())),
      d_(static_cast<int>(means.cols())),
      means_(std::move(means)),
      variances_(std::move(variances)),
      nus_(std::move(nus)) {
  if (k_ <= 0 || d_ <= 0) {
    throw HMMError("StudentTDiagEmission: means must be non-empty");
  }
  if (variances_.rows() != k_ || variances_.cols() != d_) {
    throw HMMError("StudentTDiagEmission: variances shape mismatch");
  }
  if (nus_.size() != k_) {
    throw HMMError("StudentTDiagEmission: nu vector size mismatch");
  }
  if ((variances_.array() <= 0.0).any()) {
    throw HMMError("StudentTDiagEmission: variances must be positive");
  }
  for (Index i = 0; i < nus_.size(); ++i) {
    if (!is_positive_finite(nus_(i))) {
      throw HMMError("StudentTDiagEmission: nu entries must be finite and positive");
    }
  }
}

std::unique_ptr<Emission> StudentTDiagEmission::clone() const {
  auto emission = std::make_unique<StudentTDiagEmission>(means_, variances_, nus_);
  emission->min_variance_ = min_variance_;
  return emission;
}

std::string StudentTDiagEmission::type() const {
  return "student_t_diag";
}

int StudentTDiagEmission::num_states() const {
  return k_;
}

int StudentTDiagEmission::dim() const {
  return d_;
}

Real StudentTDiagEmission::log_prob(int state, const Eigen::Ref<const Vector>& x) const {
  if (state < 0 || state >= k_) {
    throw HMMError("StudentTDiagEmission::log_prob: invalid state index");
  }
  if (x.size() != d_) {
    throw HMMError("StudentTDiagEmission::log_prob: observation dimension mismatch");
  }

  const Real nu = nus_(state);
  if (!is_positive_finite(nu)) {
    throw HMMError("StudentTDiagEmission::log_prob: nu must be finite and positive");
  }

  const Eigen::ArrayXd var = variances_.row(state).transpose().array().max(min_variance_);
  const Eigen::ArrayXd diff = x.array() - means_.row(state).transpose().array();

  const Real log_det = var.log().sum();
  const Real quad = (diff.square() / var).sum();

  const Real d = static_cast<Real>(d_);
  const Real half_nu = 0.5 * nu;
  const Real half_nu_plus_d = 0.5 * (nu + d);

  const Real log_norm = std::lgamma(half_nu_plus_d) - std::lgamma(half_nu) -
                        0.5 * (d * (std::log(nu) + kLogPi) + log_det);
  const Real log_kernel = -half_nu_plus_d * std::log1p(quad / nu);
  return log_norm + log_kernel;
}

void StudentTDiagEmission::m_step(const Observations& observations, const Eigen::Ref<const Matrix>& gamma) {
  const Index t = static_cast<Index>(observations.size());
  if (t == 0) {
    throw HMMError("StudentTDiagEmission::m_step: empty observations");
  }
  if (gamma.rows() != t || gamma.cols() != k_) {
    throw HMMError("StudentTDiagEmission::m_step: gamma shape mismatch");
  }

  for (Index row = 0; row < t; ++row) {
    if (observations[static_cast<std::size_t>(row)].size() != d_) {
      throw HMMError("StudentTDiagEmission::m_step: observation dimension mismatch");
    }
  }

  const Real d = static_cast<Real>(d_);

  for (int i = 0; i < k_; ++i) {
    const Real weight_sum = gamma.col(i).sum();
    if (!(weight_sum > 0.0) || !std::isfinite(weight_sum)) {
      continue;
    }

    const Real nu = nus_(i);
    if (!is_positive_finite(nu)) {
      throw HMMError("StudentTDiagEmission::m_step: nu must be finite and positive");
    }
    const Real nu_plus_d = nu + d;

    const Vector mu_old = means_.row(i).transpose();
    const Eigen::ArrayXd var_old = variances_.row(i).transpose().array().max(min_variance_);

    Vector mu_num = Vector::Zero(d_);
    Real mu_den = 0.0;
    for (Index row = 0; row < t; ++row) {
      const Real g = gamma(row, i);
      if (g <= 0.0) {
        continue;
      }

      const auto& x = observations[static_cast<std::size_t>(row)];
      const Real delta = ((x.array() - mu_old.array()).square() / var_old).sum();
      const Real w = nu_plus_d / (nu + delta);
      mu_num.noalias() += (g * w) * x;
      mu_den += g * w;
    }
    if (!(mu_den > 0.0) || !std::isfinite(mu_den)) {
      continue;
    }
    const Vector mu_new = mu_num / mu_den;

    Vector var_num = Vector::Zero(d_);
    for (Index row = 0; row < t; ++row) {
      const Real g = gamma(row, i);
      if (g <= 0.0) {
        continue;
      }

      const auto& x = observations[static_cast<std::size_t>(row)];
      const Real delta = ((x.array() - mu_old.array()).square() / var_old).sum();
      const Real w = nu_plus_d / (nu + delta);
      const Vector diff = x - mu_new;
      var_num.array() += (g * w) * diff.array().square();
    }
    Vector var_new = var_num / weight_sum;
    var_new.array() = var_new.array().max(min_variance_);

    means_.row(i) = mu_new.transpose();
    variances_.row(i) = var_new.transpose();
  }
}

nlohmann::json StudentTDiagEmission::to_json() const {
  nlohmann::json j;
  j["type"] = type();
  j["K"] = k_;
  j["d"] = d_;
  j["means"] = matrix_to_json(means_);
  j["variances"] = matrix_to_json(variances_);
  j["nu"] = vector_to_json(nus_);
  j["min_variance"] = min_variance_;
  return j;
}

std::unique_ptr<StudentTDiagEmission> StudentTDiagEmission::from_json(const nlohmann::json& j) {
  if (!j.is_object()) {
    throw HMMError("StudentTDiagEmission::from_json: expected object");
  }
  const int k = dimension_from_json(j, "K");
  const int d = dimension_from_json(j, "d");
  Matrix means = matrix_from_json(j.at("means"), k, d);
  Matrix variances = matrix_from_json(j.at("variances"), k, d);

  Vector nus;
  if (j.contains("nu")) {
    nus = vector_from_json(j.at("nu"), k);
  } else if (j.contains("dof")) {
    nus = vector_from_json(j.at("dof"), k);
  } else {
    throw HMMError("StudentTDiagEmission::from_json: missing nu");
  }

  auto emission = std::make_unique<StudentTDiagEmission>(std::move(means), std::move(variances), std::move(nus));
  if (j.contains("min_variance")) {
    emission->set_min_variance(finite_real_from_json(j.at("min_variance")));
  }
  return emission;
}

const Matrix& StudentTDiagEmission::means() const {
  return means_;
}

const Matrix& StudentTDiagEmission::variances() const {
  return variances_;
}

const Vector& StudentTDiagEmission::nus() const {
  return nus_;
}

void StudentTDiagEmission::set_means(Matrix means) {
  if (means.rows() != k_ || means.cols() != d_) {
    throw HMMError("StudentTDiagEmission::set_means: shape mismatch");
  }
  means_ = std::move(means);
}

void StudentTDiagEmission::set_variances(Matrix variances) {
  if (variances.rows() != k_ || variances.cols() != d_) {
    throw HMMError("StudentTDiagEmission::set_variances: shape mismatch");
  }
  if ((variances.array() <= 0.0).any()) {
    throw HMMError("StudentTDiagEmission::set_variances: variances must be positive");
  }
  variances_ = std::move(variances);
}

void StudentTDiagEmission::set_nus(Vector nus) {
  if (nus.size() != k_) {
    throw HMMError("StudentTDiagEmission::set_nus: size mismatch");
  }
  for (Index i = 0; i < nus.size(); ++i) {
    if (!is_positive_finite(nus(i))) {
      throw HMMError("StudentTDiagEmission::set_nus: entries must be finite and positive");
    }
  }
  nus_ = std::move(nus);
}

void StudentTDiagEmission::set_min_variance(Real min_variance) {
  if (!is_positive_finite(min_variance)) {
    throw HMMError("StudentTDiagEmission::set_min_variance: must be finite and positive");
  }
  min_variance_ = min_variance;
}

}  // namespace globeeyes::hmm

