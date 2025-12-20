#pragma once

#include "globeeyes/hmm/api.hpp"
#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/model.hpp"

#include <cstddef>
#include <utility>
#include <vector>

namespace globeeyes::hmm {

class FactorialHMM {
 public:
  explicit FactorialHMM(std::vector<Model> chains) : chains_(std::move(chains)) {
    if (chains_.empty()) {
      throw HMMError("FactorialHMM: must have at least one chain");
    }
    for (const auto& m : chains_) {
      m.validate();
    }
  }

  std::size_t num_chains() const noexcept {
    return chains_.size();
  }

  const Model& chain(std::size_t idx) const {
    if (idx >= chains_.size()) {
      throw HMMError("FactorialHMM::chain: index out of range");
    }
    return chains_[idx];
  }

  ForwardBackwardResult smooth(const Observations&) const {
    throw HMMError("FactorialHMM::smooth: not implemented");
  }

  ViterbiResult viterbi(const Observations&) const {
    throw HMMError("FactorialHMM::viterbi: not implemented");
  }

 private:
  std::vector<Model> chains_;
};

}  // namespace globeeyes::hmm
