#pragma once

#include "globeeyes/hmm/api.hpp"
#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/model.hpp"

#include <cstddef>
#include <utility>
#include <vector>

namespace globeeyes::hmm {

class HierarchicalHMM {
 public:
  explicit HierarchicalHMM(std::vector<Model> levels) : levels_(std::move(levels)) {
    if (levels_.empty()) {
      throw HMMError("HierarchicalHMM: must have at least one level");
    }
    for (const auto& m : levels_) {
      m.validate();
    }
  }

  std::size_t num_levels() const noexcept {
    return levels_.size();
  }

  const Model& level(std::size_t idx) const {
    if (idx >= levels_.size()) {
      throw HMMError("HierarchicalHMM::level: index out of range");
    }
    return levels_[idx];
  }

  ForwardBackwardResult smooth(const Observations&) const {
    throw HMMError("HierarchicalHMM::smooth: not implemented");
  }

  ViterbiResult viterbi(const Observations&) const {
    throw HMMError("HierarchicalHMM::viterbi: not implemented");
  }

 private:
  std::vector<Model> levels_;
};

}  // namespace globeeyes::hmm
