#pragma once

#include "globeeyes/hmm/emissions/emission_concept.hpp"
#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/math/logsumexp.hpp"
#include "globeeyes/hmm/math/normalize.hpp"
#include "globeeyes/hmm/types.hpp"

#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace globeeyes::hmm {

class NonStationaryModel {
 public:
  NonStationaryModel() = default;
  NonStationaryModel(Vector log_pi, std::vector<Matrix> log_a, std::unique_ptr<Emission> emission);

  NonStationaryModel(const NonStationaryModel& other);
  NonStationaryModel& operator=(const NonStationaryModel& other);

  NonStationaryModel(NonStationaryModel&&) noexcept = default;
  NonStationaryModel& operator=(NonStationaryModel&&) noexcept = default;

  ~NonStationaryModel() = default;

  static NonStationaryModel from_probabilities(const Vector& pi,
                                               const std::vector<Matrix>& a,
                                               std::unique_ptr<Emission> emission);

  int num_states() const;
  int dim() const;

  std::size_t num_transitions() const;

  const Vector& log_pi() const;
  const Matrix& log_a(std::size_t t) const;  // transition for step t -> t+1

  Vector pi() const;
  Matrix a(std::size_t t) const;

  const Emission& emission() const;
  Emission& emission();

  void validate() const;

 private:
  Vector log_pi_;
  std::vector<Matrix> log_a_;
  std::unique_ptr<Emission> emission_;
};

inline NonStationaryModel::NonStationaryModel(Vector log_pi,
                                              std::vector<Matrix> log_a,
                                              std::unique_ptr<Emission> emission)
    : log_pi_(std::move(log_pi)), log_a_(std::move(log_a)), emission_(std::move(emission)) {
  validate();
}

inline NonStationaryModel::NonStationaryModel(const NonStationaryModel& other) : log_pi_(other.log_pi_), log_a_(other.log_a_) {
  if (other.emission_) {
    emission_ = other.emission_->clone();
  }
}

inline NonStationaryModel& NonStationaryModel::operator=(const NonStationaryModel& other) {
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

inline NonStationaryModel NonStationaryModel::from_probabilities(const Vector& pi,
                                                                 const std::vector<Matrix>& a,
                                                                 std::unique_ptr<Emission> emission) {
  if (pi.size() == 0) {
    throw HMMError("NonStationaryModel::from_probabilities: pi must be non-empty");
  }
  if (!emission) {
    throw HMMError("NonStationaryModel::from_probabilities: emission must be non-null");
  }

  const int k = static_cast<int>(pi.size());
  std::vector<Matrix> log_a;
  log_a.reserve(a.size());
  for (const auto& m : a) {
    if (m.rows() != k || m.cols() != k) {
      throw HMMError("NonStationaryModel::from_probabilities: each A_t must be KxK");
    }
    log_a.push_back(m.array().log().matrix());
  }

  return NonStationaryModel(pi.array().log().matrix(), std::move(log_a), std::move(emission));
}

inline int NonStationaryModel::num_states() const {
  return static_cast<int>(log_pi_.size());
}

inline int NonStationaryModel::dim() const {
  if (!emission_) {
    return 0;
  }
  return emission_->dim();
}

inline std::size_t NonStationaryModel::num_transitions() const {
  return log_a_.size();
}

inline const Vector& NonStationaryModel::log_pi() const {
  return log_pi_;
}

inline const Matrix& NonStationaryModel::log_a(std::size_t t) const {
  if (t >= log_a_.size()) {
    throw HMMError("NonStationaryModel::log_a: index out of range");
  }
  return log_a_[t];
}

inline Vector NonStationaryModel::pi() const {
  return log_pi_.array().exp().matrix();
}

inline Matrix NonStationaryModel::a(std::size_t t) const {
  return log_a(t).array().exp().matrix();
}

inline const Emission& NonStationaryModel::emission() const {
  if (!emission_) {
    throw HMMError("NonStationaryModel::emission: null emission");
  }
  return *emission_;
}

inline Emission& NonStationaryModel::emission() {
  if (!emission_) {
    throw HMMError("NonStationaryModel::emission: null emission");
  }
  return *emission_;
}

inline void NonStationaryModel::validate() const {
  if (!emission_) {
    throw HMMError("NonStationaryModel::validate: emission is null");
  }
  const int k = num_states();
  if (k <= 0) {
    throw HMMError("NonStationaryModel::validate: K must be positive");
  }
  for (std::size_t idx = 0; idx < log_a_.size(); ++idx) {
    const auto& m = log_a_[idx];
    if (m.rows() != k || m.cols() != k) {
      throw HMMError("NonStationaryModel::validate: each log_a[t] must be KxK");
    }
  }
  if (emission_->num_states() != k) {
    throw HMMError("NonStationaryModel::validate: emission state count mismatch");
  }
  if (emission_->dim() <= 0) {
    throw HMMError("NonStationaryModel::validate: emission dim must be positive");
  }

  auto is_bad_log_prob = [](Real v) {
    return std::isnan(v) || v == std::numeric_limits<Real>::infinity();
  };

  for (Index i = 0; i < log_pi_.size(); ++i) {
    if (is_bad_log_prob(log_pi_(i))) {
      throw HMMError("NonStationaryModel::validate: invalid log_pi entry");
    }
  }
  for (const auto& m : log_a_) {
    for (Index r = 0; r < m.rows(); ++r) {
      for (Index c = 0; c < m.cols(); ++c) {
        if (is_bad_log_prob(m(r, c))) {
          throw HMMError("NonStationaryModel::validate: invalid log_a entry");
        }
      }
    }
  }

  const Real log_pi_norm = logsumexp(log_pi_);
  if (!std::isfinite(log_pi_norm)) {
    throw HMMError("NonStationaryModel::validate: log_pi normalizer not finite");
  }
  if (std::abs(log_pi_norm) > 1e-6) {
    throw HMMError("NonStationaryModel::validate: log_pi must sum to 1 in probability space");
  }

  for (const auto& m : log_a_) {
    for (Index r = 0; r < m.rows(); ++r) {
      const Real row_norm = logsumexp(m.row(r));
      if (!std::isfinite(row_norm)) {
        throw HMMError("NonStationaryModel::validate: log_a row normalizer not finite");
      }
      if (std::abs(row_norm) > 1e-6) {
        throw HMMError("NonStationaryModel::validate: each log_a row must sum to 1 in probability space");
      }
    }
  }
}

struct NonStationaryForwardBackwardResult {
  Matrix log_alpha;
  Matrix log_beta;
  Matrix gamma;  // probability space (T x K)
  Real log_likelihood = 0.0;
};

struct NonStationaryFilterResult {
  Matrix gamma;  // probability space (T x K)
  Real log_likelihood = 0.0;
};

namespace detail {

inline Matrix emission_log_probs(const NonStationaryModel& model, const Observations& observations) {
  const Index t = static_cast<Index>(observations.size());
  const int k = model.num_states();
  Matrix log_b(t, k);

  for (Index row = 0; row < t; ++row) {
    const auto& x = observations[static_cast<std::size_t>(row)];
    for (int i = 0; i < k; ++i) {
      log_b(row, i) = model.emission().log_prob(i, x);
    }
    if ((log_b.row(row).array() == -std::numeric_limits<Real>::infinity()).all()) {
      throw HMMError("nonstationary_hmm: all states have zero emission probability at some t");
    }
  }

  return log_b;
}

inline void validate_transition_shape(const Eigen::Ref<const Matrix>& log_a, int k) {
  if (log_a.rows() != k || log_a.cols() != k) {
    throw HMMError("nonstationary_hmm: log_a must be KxK");
  }
  for (Index r = 0; r < log_a.rows(); ++r) {
    const Real row_norm = logsumexp(log_a.row(r));
    if (!std::isfinite(row_norm)) {
      throw HMMError("nonstationary_hmm: log_a row normalizer not finite");
    }
    if (std::abs(row_norm) > 1e-6) {
      throw HMMError("nonstationary_hmm: each log_a row must sum to 1 in probability space");
    }
  }
}

}  // namespace detail

inline NonStationaryForwardBackwardResult forward_backward_nonstationary(const NonStationaryModel& model,
                                                                         const Observations& observations) {
  model.validate();
  const Index t = static_cast<Index>(observations.size());
  if (t == 0) {
    throw HMMError("forward_backward_nonstationary: empty observations");
  }
  if (model.num_transitions() != static_cast<std::size_t>(t - 1)) {
    throw HMMError("forward_backward_nonstationary: transition sequence length must be T-1");
  }
  const int k = model.num_states();

  const Matrix log_b = detail::emission_log_probs(model, observations);

  Matrix log_alpha(t, k);
  Matrix log_beta(t, k);

  log_alpha.row(0) = model.log_pi().transpose() + log_b.row(0);
  for (Index row = 1; row < t; ++row) {
    const auto& log_a_prev = model.log_a(static_cast<std::size_t>(row - 1));
    for (int j = 0; j < k; ++j) {
      Vector tmp = log_alpha.row(row - 1).transpose() + log_a_prev.col(j);
      log_alpha(row, j) = log_b(row, j) + logsumexp(tmp);
    }
  }

  log_beta.row(t - 1).setZero();
  for (Index row = t - 2; row >= 0; --row) {
    const auto& log_a_now = model.log_a(static_cast<std::size_t>(row));
    for (int i = 0; i < k; ++i) {
      Vector tmp(k);
      for (int j = 0; j < k; ++j) {
        tmp(j) = log_a_now(i, j) + log_b(row + 1, j) + log_beta(row + 1, j);
      }
      log_beta(row, i) = logsumexp(tmp);
    }
    if (row == 0) {
      break;
    }
  }

  const Real log_likelihood = logsumexp(log_alpha.row(t - 1));
  if (!std::isfinite(log_likelihood)) {
    throw HMMError("forward_backward_nonstationary: log-likelihood is not finite");
  }

  Matrix gamma(t, k);
  for (Index row = 0; row < t; ++row) {
    Vector log_gamma = log_alpha.row(row).transpose() + log_beta.row(row).transpose();
    log_gamma.array() -= log_likelihood;
    gamma.row(row) = log_gamma.array().exp().transpose();
  }

  NonStationaryForwardBackwardResult result;
  result.log_alpha = std::move(log_alpha);
  result.log_beta = std::move(log_beta);
  result.gamma = std::move(gamma);
  result.log_likelihood = log_likelihood;
  return result;
}

inline NonStationaryFilterResult filter_posteriors_nonstationary(const NonStationaryModel& model,
                                                                 const Observations& observations) {
  model.validate();
  const Index t = static_cast<Index>(observations.size());
  if (t == 0) {
    throw HMMError("filter_posteriors_nonstationary: empty observations");
  }
  if (model.num_transitions() != static_cast<std::size_t>(t - 1)) {
    throw HMMError("filter_posteriors_nonstationary: transition sequence length must be T-1");
  }
  const int k = model.num_states();

  const Matrix log_b = detail::emission_log_probs(model, observations);

  Matrix log_alpha(t, k);
  Matrix gamma(t, k);

  log_alpha.row(0) = model.log_pi().transpose() + log_b.row(0);
  {
    Vector log_row = log_alpha.row(0).transpose();
    log_normalize_in_place(log_row);
    gamma.row(0) = log_row.array().exp().transpose();
  }

  for (Index row = 1; row < t; ++row) {
    const auto& log_a_prev = model.log_a(static_cast<std::size_t>(row - 1));
    for (int j = 0; j < k; ++j) {
      Vector tmp = log_alpha.row(row - 1).transpose() + log_a_prev.col(j);
      log_alpha(row, j) = log_b(row, j) + logsumexp(tmp);
    }

    Vector log_row = log_alpha.row(row).transpose();
    log_normalize_in_place(log_row);
    gamma.row(row) = log_row.array().exp().transpose();
  }

  const Real log_likelihood = logsumexp(log_alpha.row(t - 1));
  if (!std::isfinite(log_likelihood)) {
    throw HMMError("filter_posteriors_nonstationary: log-likelihood is not finite");
  }

  NonStationaryFilterResult result;
  result.gamma = std::move(gamma);
  result.log_likelihood = log_likelihood;
  return result;
}

class OnlineNSHMM {
 public:
  struct StepResult {
    Vector gamma;
    Real log_likelihood_increment = 0.0;
    Real log_likelihood_cumulative = 0.0;
  };

  OnlineNSHMM(Vector log_pi, std::unique_ptr<Emission> emission);

  OnlineNSHMM(const OnlineNSHMM& other);
  OnlineNSHMM& operator=(const OnlineNSHMM& other);

  OnlineNSHMM(OnlineNSHMM&&) noexcept = default;
  OnlineNSHMM& operator=(OnlineNSHMM&&) noexcept = default;

  ~OnlineNSHMM() = default;

  void reset();

  StepResult step_first(const Eigen::Ref<const Vector>& x_0);
  StepResult step_next(const Eigen::Ref<const Vector>& x_t, const Eigen::Ref<const Matrix>& log_a_prev);

  const Vector& gamma() const;
  Real log_likelihood() const;

  int num_states() const;
  int dim() const;

 private:
  void validate_initial() const;

  Vector log_pi_;
  std::unique_ptr<Emission> emission_;

  bool initialized_ = false;
  Vector log_gamma_;
  Vector gamma_;
  Real log_likelihood_ = 0.0;
};

inline OnlineNSHMM::OnlineNSHMM(Vector log_pi, std::unique_ptr<Emission> emission)
    : log_pi_(std::move(log_pi)), emission_(std::move(emission)) {
  validate_initial();
  reset();
}

inline OnlineNSHMM::OnlineNSHMM(const OnlineNSHMM& other)
    : log_pi_(other.log_pi_),
      initialized_(other.initialized_),
      log_gamma_(other.log_gamma_),
      gamma_(other.gamma_),
      log_likelihood_(other.log_likelihood_) {
  if (other.emission_) {
    emission_ = other.emission_->clone();
  }
}

inline OnlineNSHMM& OnlineNSHMM::operator=(const OnlineNSHMM& other) {
  if (this == &other) {
    return *this;
  }
  log_pi_ = other.log_pi_;
  emission_.reset();
  if (other.emission_) {
    emission_ = other.emission_->clone();
  }
  initialized_ = other.initialized_;
  log_gamma_ = other.log_gamma_;
  gamma_ = other.gamma_;
  log_likelihood_ = other.log_likelihood_;
  return *this;
}

inline void OnlineNSHMM::validate_initial() const {
  if (!emission_) {
    throw HMMError("OnlineNSHMM: emission is null");
  }
  const int k = static_cast<int>(log_pi_.size());
  if (k <= 0) {
    throw HMMError("OnlineNSHMM: K must be positive");
  }
  if (emission_->num_states() != k) {
    throw HMMError("OnlineNSHMM: emission state count mismatch");
  }
  if (emission_->dim() <= 0) {
    throw HMMError("OnlineNSHMM: emission dim must be positive");
  }

  const Real log_pi_norm = logsumexp(log_pi_);
  if (!std::isfinite(log_pi_norm)) {
    throw HMMError("OnlineNSHMM: log_pi normalizer not finite");
  }
  if (std::abs(log_pi_norm) > 1e-6) {
    throw HMMError("OnlineNSHMM: log_pi must sum to 1 in probability space");
  }
}

inline void OnlineNSHMM::reset() {
  initialized_ = false;
  log_likelihood_ = 0.0;
  log_gamma_.resize(num_states());
  gamma_.resize(num_states());
  gamma_.setZero();
}

inline OnlineNSHMM::StepResult OnlineNSHMM::step_first(const Eigen::Ref<const Vector>& x_0) {
  validate_initial();
  if (x_0.size() != dim()) {
    throw HMMError("OnlineNSHMM::step_first: observation dimension mismatch");
  }

  const int k = num_states();
  Vector log_b(k);
  for (int i = 0; i < k; ++i) {
    log_b(i) = emission_->log_prob(i, x_0);
  }

  const Vector log_unnorm = log_pi_ + log_b;
  const Real log_z = logsumexp(log_unnorm);
  if (!std::isfinite(log_z)) {
    throw HMMError("OnlineNSHMM::step_first: normalization constant is not finite");
  }

  log_gamma_ = log_unnorm;
  log_gamma_.array() -= log_z;
  gamma_ = log_gamma_.array().exp().matrix();

  initialized_ = true;
  log_likelihood_ += log_z;

  StepResult out;
  out.gamma = gamma_;
  out.log_likelihood_increment = log_z;
  out.log_likelihood_cumulative = log_likelihood_;
  return out;
}

inline OnlineNSHMM::StepResult OnlineNSHMM::step_next(const Eigen::Ref<const Vector>& x_t,
                                                      const Eigen::Ref<const Matrix>& log_a_prev) {
  if (!initialized_) {
    throw HMMError("OnlineNSHMM::step_next: call step_first first");
  }
  if (x_t.size() != dim()) {
    throw HMMError("OnlineNSHMM::step_next: observation dimension mismatch");
  }

  const int k = num_states();
  detail::validate_transition_shape(log_a_prev, k);

  Vector log_b(k);
  for (int i = 0; i < k; ++i) {
    log_b(i) = emission_->log_prob(i, x_t);
  }

  Vector log_pred(k);
  for (int j = 0; j < k; ++j) {
    Vector tmp = log_gamma_ + log_a_prev.col(j);
    log_pred(j) = logsumexp(tmp);
  }

  const Vector log_unnorm = log_pred + log_b;
  const Real log_z = logsumexp(log_unnorm);
  if (!std::isfinite(log_z)) {
    throw HMMError("OnlineNSHMM::step_next: normalization constant is not finite");
  }

  log_gamma_ = log_unnorm;
  log_gamma_.array() -= log_z;
  gamma_ = log_gamma_.array().exp().matrix();

  log_likelihood_ += log_z;

  StepResult out;
  out.gamma = gamma_;
  out.log_likelihood_increment = log_z;
  out.log_likelihood_cumulative = log_likelihood_;
  return out;
}

inline const Vector& OnlineNSHMM::gamma() const {
  return gamma_;
}

inline Real OnlineNSHMM::log_likelihood() const {
  return log_likelihood_;
}

inline int OnlineNSHMM::num_states() const {
  return static_cast<int>(log_pi_.size());
}

inline int OnlineNSHMM::dim() const {
  if (!emission_) {
    return 0;
  }
  return emission_->dim();
}

}  // namespace globeeyes::hmm
