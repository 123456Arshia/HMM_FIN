#pragma once

#include "globeeyes/hmm/model.hpp"
#include "globeeyes/hmm/types.hpp"

namespace globeeyes::hmm {

struct ForwardBackwardResult {
  Matrix log_alpha;
  Matrix log_beta;
  Matrix gamma;  // smoothed posteriors, probability space (T x K)
  Real log_likelihood = 0.0;
};

ForwardBackwardResult forward_backward(const Model& model, const Observations& observations);

struct FilterResult {
  Matrix gamma;  // filtered posteriors, probability space (T x K)
  Real log_likelihood = 0.0;
};

FilterResult filter_posteriors(const Model& model, const Observations& observations);

}  // namespace globeeyes::hmm

