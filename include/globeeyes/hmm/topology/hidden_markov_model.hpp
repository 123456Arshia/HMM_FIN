#pragma once

#include "globeeyes/hmm/api.hpp"
#include "globeeyes/hmm/model.hpp"
#include "globeeyes/hmm/types.hpp"

#include <utility>

namespace globeeyes::hmm {

class HiddenMarkovModel {
 public:
  explicit HiddenMarkovModel(Model model) : model_(std::move(model)) {
    model_.validate();
  }

  const Model& model() const noexcept {
    return model_;
  }

  OnlineHMM online() const {
    return OnlineHMM(model_);
  }

  BatchHMM batch() const {
    return BatchHMM(model_);
  }

  FilterResult filter(const Observations& observations) const {
    return BatchHMM(model_).filter(observations);
  }

  ForwardBackwardResult smooth(const Observations& observations) const {
    return BatchHMM(model_).smooth(observations);
  }

  ViterbiResult viterbi(const Observations& observations) const {
    return BatchHMM(model_).viterbi(observations);
  }

 private:
  Model model_;
};

}  // namespace globeeyes::hmm
