#include "globeeyes/hmm/api.hpp"

#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/math/logsumexp.hpp"
#include "globeeyes/hmm/math/normalize.hpp"

#include <cmath>
#include <limits>

namespace globeeyes::hmm {

struct OnlineHMM::Impl {
  explicit Impl(Model m) : model(std::move(m)) {
    model.validate();
    reset();
  }

  void reset() {
    initialized = false;
    log_likelihood = 0.0;
    log_gamma.resize(model.num_states());
    gamma.resize(model.num_states());
    gamma.setZero();
  }

  StepResult step(const Eigen::Ref<const Vector>& x_t) {
    const int k = model.num_states();
    Vector log_b(k);
    for (int i = 0; i < k; ++i) {
      log_b(i) = model.emission().log_prob(i, x_t);
    }

    Vector log_pred(k);
    if (!initialized) {
      log_pred = model.log_pi();
    } else {
      for (int j = 0; j < k; ++j) {
        Vector tmp = log_gamma + model.log_a().col(j);
        log_pred(j) = logsumexp(tmp);
      }
    }

    Vector log_unnorm = log_pred + log_b;
    const Real log_z = logsumexp(log_unnorm);
    if (!std::isfinite(log_z)) {
      throw HMMError("OnlineHMM::step: normalization constant is not finite");
    }

    log_gamma = log_unnorm;
    log_gamma.array() -= log_z;
    gamma = log_gamma.array().exp().matrix();

    initialized = true;
    log_likelihood += log_z;

    StepResult result;
    result.gamma = gamma;
    result.log_likelihood_increment = log_z;
    result.log_likelihood_cumulative = log_likelihood;
    return result;
  }

  Model model;
  bool initialized = false;
  Vector log_gamma;
  Vector gamma;
  Real log_likelihood = 0.0;
};

OnlineHMM::OnlineHMM(Model model) : impl_(std::make_unique<Impl>(std::move(model))) {}

OnlineHMM::OnlineHMM(const OnlineHMM& other) : impl_(std::make_unique<Impl>(*other.impl_)) {}

OnlineHMM& OnlineHMM::operator=(const OnlineHMM& other) {
  if (this == &other) {
    return *this;
  }
  impl_ = std::make_unique<Impl>(*other.impl_);
  return *this;
}

OnlineHMM::OnlineHMM(OnlineHMM&&) noexcept = default;
OnlineHMM& OnlineHMM::operator=(OnlineHMM&&) noexcept = default;
OnlineHMM::~OnlineHMM() = default;

void OnlineHMM::reset() {
  impl_->reset();
}

OnlineHMM::StepResult OnlineHMM::step(const Eigen::Ref<const Vector>& x_t) {
  return impl_->step(x_t);
}

const Model& OnlineHMM::model() const {
  return impl_->model;
}

const Vector& OnlineHMM::gamma() const {
  return impl_->gamma;
}

Real OnlineHMM::log_likelihood() const {
  return impl_->log_likelihood;
}

struct BatchHMM::Impl {
  explicit Impl(Model m) : model(std::move(m)) {
    model.validate();
  }

  Model model;
};

BatchHMM::BatchHMM(Model model) : impl_(std::make_unique<Impl>(std::move(model))) {}

BatchHMM::BatchHMM(const BatchHMM& other) : impl_(std::make_unique<Impl>(*other.impl_)) {}

BatchHMM& BatchHMM::operator=(const BatchHMM& other) {
  if (this == &other) {
    return *this;
  }
  impl_ = std::make_unique<Impl>(*other.impl_);
  return *this;
}

BatchHMM::BatchHMM(BatchHMM&&) noexcept = default;
BatchHMM& BatchHMM::operator=(BatchHMM&&) noexcept = default;
BatchHMM::~BatchHMM() = default;

FilterResult BatchHMM::filter(const Observations& observations) const {
  return filter_posteriors(impl_->model, observations);
}

ForwardBackwardResult BatchHMM::smooth(const Observations& observations) const {
  return forward_backward(impl_->model, observations);
}

ViterbiResult BatchHMM::viterbi(const Observations& observations) const {
  return viterbi_decode(impl_->model, observations);
}

const Model& BatchHMM::model() const {
  return impl_->model;
}

}  // namespace globeeyes::hmm

