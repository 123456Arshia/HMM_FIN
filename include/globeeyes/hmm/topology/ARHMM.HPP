#pragma once

#include "globeeyes/hmm/api.hpp"
#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/types.hpp"

#include <utility>

namespace globeeyes::hmm {

inline Observation make_lagged_observation(const Eigen::Ref<const Vector>& x_t,
                                           const Eigen::Ref<const Vector>& x_prev) {
  if (x_t.size() <= 0) {
    throw HMMError("make_lagged_observation: x_t must be non-empty");
  }
  if (x_prev.size() != x_t.size()) {
    throw HMMError("make_lagged_observation: x_prev dimension mismatch");
  }

  const Index d = x_t.size();
  Observation y(2 * d);
  y.head(d) = x_t;
  y.tail(d) = x_prev;
  return y;
}

inline Observations make_lagged_observations(const Observations& observations,
                                             const Eigen::Ref<const Vector>& x_prev0) {
  if (observations.empty()) {
    return {};
  }
  const Index d = observations.front().size();
  if (d <= 0) {
    throw HMMError("make_lagged_observations: observation dimension must be positive");
  }
  if (x_prev0.size() != d) {
    throw HMMError("make_lagged_observations: x_prev0 dimension mismatch");
  }

  Observations out;
  out.reserve(observations.size());

  Vector prev = x_prev0;
  for (const auto& x : observations) {
    if (x.size() != d) {
      throw HMMError("make_lagged_observations: inconsistent observation dimension");
    }
    out.push_back(make_lagged_observation(x, prev));
    prev = x;
  }
  return out;
}

class ARBatchHMM {
 public:
  explicit ARBatchHMM(Model model) : hmm_(std::move(model)) {
    if (hmm_.model().dim() % 2 != 0) {
      throw HMMError("ARBatchHMM: model dim must be even (current + lag)");
    }
  }

  FilterResult filter(const Observations& observations, const Eigen::Ref<const Vector>& x_prev0) const {
    return hmm_.filter(make_lagged_observations(observations, x_prev0));
  }

  ForwardBackwardResult smooth(const Observations& observations, const Eigen::Ref<const Vector>& x_prev0) const {
    return hmm_.smooth(make_lagged_observations(observations, x_prev0));
  }

  ViterbiResult viterbi(const Observations& observations, const Eigen::Ref<const Vector>& x_prev0) const {
    return hmm_.viterbi(make_lagged_observations(observations, x_prev0));
  }

  const Model& model() const {
    return hmm_.model();
  }

 private:
  BatchHMM hmm_;
};

class AROnlineHMM {
 public:
  explicit AROnlineHMM(Model model, Vector x_prev0) : hmm_(std::move(model)), x_prev_(std::move(x_prev0)) {
    if (hmm_.model().dim() % 2 != 0) {
      throw HMMError("AROnlineHMM: model dim must be even (current + lag)");
    }
    const int d = hmm_.model().dim() / 2;
    if (x_prev_.size() != d) {
      throw HMMError("AROnlineHMM: x_prev0 dimension mismatch");
    }
  }

  void reset(const Eigen::Ref<const Vector>& x_prev0) {
    const int d = hmm_.model().dim() / 2;
    if (x_prev0.size() != d) {
      throw HMMError("AROnlineHMM::reset: x_prev0 dimension mismatch");
    }
    hmm_.reset();
    x_prev_ = x_prev0;
  }

  OnlineHMM::StepResult step(const Eigen::Ref<const Vector>& x_t) {
    const int d = hmm_.model().dim() / 2;
    if (x_t.size() != d) {
      throw HMMError("AROnlineHMM::step: observation dimension mismatch");
    }
    const Observation augmented = make_lagged_observation(x_t, x_prev_);
    auto result = hmm_.step(augmented);
    x_prev_ = x_t;
    return result;
  }

  const Model& model() const {
    return hmm_.model();
  }

  const Vector& gamma() const {
    return hmm_.gamma();
  }

  Real log_likelihood() const {
    return hmm_.log_likelihood();
  }

 private:
  OnlineHMM hmm_;
  Vector x_prev_;
};

}  // namespace globeeyes::hmm
