#pragma once

#include "globeeyes/hmm/emissions/emission_concept.hpp"
#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/math/logsumexp.hpp"
#include "globeeyes/hmm/types.hpp"

#include <cmath>
#include <limits>
#include <memory>
#include <utility>

namespace globeeyes::hmm {

class HiddenSemiMarkovModel {
 public:
  HiddenSemiMarkovModel() = default;
  HiddenSemiMarkovModel(Vector log_pi,
                        Matrix log_a,
                        Matrix log_durations,
                        std::unique_ptr<Emission> emission);

  HiddenSemiMarkovModel(const HiddenSemiMarkovModel& other);
  HiddenSemiMarkovModel& operator=(const HiddenSemiMarkovModel& other);

  HiddenSemiMarkovModel(HiddenSemiMarkovModel&&) noexcept = default;
  HiddenSemiMarkovModel& operator=(HiddenSemiMarkovModel&&) noexcept = default;

  ~HiddenSemiMarkovModel() = default;

  static HiddenSemiMarkovModel from_probabilities(const Vector& pi,
                                                  const Matrix& a,
                                                  const Matrix& durations,
                                                  std::unique_ptr<Emission> emission);

  int num_states() const;
  int dim() const;
  int max_duration() const;

  const Vector& log_pi() const;
  const Matrix& log_a() const;
  const Matrix& log_durations() const;

  Vector pi() const;
  Matrix a() const;
  Matrix durations() const;

  const Emission& emission() const;
  Emission& emission();

  void validate() const;

 private:
  Vector log_pi_;
  Matrix log_a_;
  Matrix log_durations_;  // K x D where col(d-1) is duration d.
  std::unique_ptr<Emission> emission_;
};

inline HiddenSemiMarkovModel::HiddenSemiMarkovModel(Vector log_pi,
                                                    Matrix log_a,
                                                    Matrix log_durations,
                                                    std::unique_ptr<Emission> emission)
    : log_pi_(std::move(log_pi)),
      log_a_(std::move(log_a)),
      log_durations_(std::move(log_durations)),
      emission_(std::move(emission)) {
  validate();
}

inline HiddenSemiMarkovModel::HiddenSemiMarkovModel(const HiddenSemiMarkovModel& other)
    : log_pi_(other.log_pi_), log_a_(other.log_a_), log_durations_(other.log_durations_) {
  if (other.emission_) {
    emission_ = other.emission_->clone();
  }
}

inline HiddenSemiMarkovModel& HiddenSemiMarkovModel::operator=(const HiddenSemiMarkovModel& other) {
  if (this == &other) {
    return *this;
  }
  log_pi_ = other.log_pi_;
  log_a_ = other.log_a_;
  log_durations_ = other.log_durations_;
  emission_.reset();
  if (other.emission_) {
    emission_ = other.emission_->clone();
  }
  return *this;
}

inline HiddenSemiMarkovModel HiddenSemiMarkovModel::from_probabilities(const Vector& pi,
                                                                       const Matrix& a,
                                                                       const Matrix& durations,
                                                                       std::unique_ptr<Emission> emission) {
  if (pi.size() == 0) {
    throw HMMError("HiddenSemiMarkovModel::from_probabilities: pi must be non-empty");
  }
  if (a.rows() != a.cols() || a.rows() != pi.size()) {
    throw HMMError("HiddenSemiMarkovModel::from_probabilities: A must be KxK with K == pi.size()");
  }
  if (durations.rows() != pi.size() || durations.cols() <= 0) {
    throw HMMError("HiddenSemiMarkovModel::from_probabilities: durations must be KxD with D>0");
  }
  if (!emission) {
    throw HMMError("HiddenSemiMarkovModel::from_probabilities: emission must be non-null");
  }

  return HiddenSemiMarkovModel(pi.array().log().matrix(),
                               a.array().log().matrix(),
                               durations.array().log().matrix(),
                               std::move(emission));
}

inline int HiddenSemiMarkovModel::num_states() const {
  return static_cast<int>(log_pi_.size());
}

inline int HiddenSemiMarkovModel::dim() const {
  if (!emission_) {
    return 0;
  }
  return emission_->dim();
}

inline int HiddenSemiMarkovModel::max_duration() const {
  return static_cast<int>(log_durations_.cols());
}

inline const Vector& HiddenSemiMarkovModel::log_pi() const {
  return log_pi_;
}

inline const Matrix& HiddenSemiMarkovModel::log_a() const {
  return log_a_;
}

inline const Matrix& HiddenSemiMarkovModel::log_durations() const {
  return log_durations_;
}

inline Vector HiddenSemiMarkovModel::pi() const {
  return log_pi_.array().exp().matrix();
}

inline Matrix HiddenSemiMarkovModel::a() const {
  return log_a_.array().exp().matrix();
}

inline Matrix HiddenSemiMarkovModel::durations() const {
  return log_durations_.array().exp().matrix();
}

inline const Emission& HiddenSemiMarkovModel::emission() const {
  if (!emission_) {
    throw HMMError("HiddenSemiMarkovModel::emission: null emission");
  }
  return *emission_;
}

inline Emission& HiddenSemiMarkovModel::emission() {
  if (!emission_) {
    throw HMMError("HiddenSemiMarkovModel::emission: null emission");
  }
  return *emission_;
}

inline void HiddenSemiMarkovModel::validate() const {
  if (!emission_) {
    throw HMMError("HiddenSemiMarkovModel::validate: emission is null");
  }

  const int k = num_states();
  if (k <= 0) {
    throw HMMError("HiddenSemiMarkovModel::validate: K must be positive");
  }
  if (log_a_.rows() != k || log_a_.cols() != k) {
    throw HMMError("HiddenSemiMarkovModel::validate: log_a must be KxK");
  }
  if (log_durations_.rows() != k || log_durations_.cols() <= 0) {
    throw HMMError("HiddenSemiMarkovModel::validate: log_durations must be KxD with D>0");
  }
  if (emission_->num_states() != k) {
    throw HMMError("HiddenSemiMarkovModel::validate: emission state count mismatch");
  }
  if (emission_->dim() <= 0) {
    throw HMMError("HiddenSemiMarkovModel::validate: emission dim must be positive");
  }

  auto is_bad_log_prob = [](Real v) {
    return std::isnan(v) || v == std::numeric_limits<Real>::infinity();
  };

  for (Index i = 0; i < log_pi_.size(); ++i) {
    if (is_bad_log_prob(log_pi_(i))) {
      throw HMMError("HiddenSemiMarkovModel::validate: invalid log_pi entry");
    }
  }
  for (Index r = 0; r < log_a_.rows(); ++r) {
    for (Index c = 0; c < log_a_.cols(); ++c) {
      if (is_bad_log_prob(log_a_(r, c))) {
        throw HMMError("HiddenSemiMarkovModel::validate: invalid log_a entry");
      }
    }
  }
  for (Index r = 0; r < log_durations_.rows(); ++r) {
    for (Index c = 0; c < log_durations_.cols(); ++c) {
      if (is_bad_log_prob(log_durations_(r, c))) {
        throw HMMError("HiddenSemiMarkovModel::validate: invalid log_durations entry");
      }
    }
  }

  const Real log_pi_norm = logsumexp(log_pi_);
  if (!std::isfinite(log_pi_norm)) {
    throw HMMError("HiddenSemiMarkovModel::validate: log_pi normalizer not finite");
  }
  if (std::abs(log_pi_norm) > 1e-6) {
    throw HMMError("HiddenSemiMarkovModel::validate: log_pi must sum to 1 in probability space");
  }

  for (Index r = 0; r < log_a_.rows(); ++r) {
    const Real row_norm = logsumexp(log_a_.row(r));
    if (!std::isfinite(row_norm)) {
      throw HMMError("HiddenSemiMarkovModel::validate: log_a row normalizer not finite");
    }
    if (std::abs(row_norm) > 1e-6) {
      throw HMMError("HiddenSemiMarkovModel::validate: each log_a row must sum to 1 in probability space");
    }
  }

  for (Index r = 0; r < log_durations_.rows(); ++r) {
    const Real row_norm = logsumexp(log_durations_.row(r));
    if (!std::isfinite(row_norm)) {
      throw HMMError("HiddenSemiMarkovModel::validate: duration row normalizer not finite");
    }
    if (std::abs(row_norm) > 1e-6) {
      throw HMMError("HiddenSemiMarkovModel::validate: each duration row must sum to 1 in probability space");
    }
  }
}

}  // namespace globeeyes::hmm
