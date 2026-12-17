#pragma once

#include "globeeyes/hmm/topology/detail/joint_hmm.hpp"

#include <cstddef>
#include <utility>

namespace globeeyes::hmm {

// Levels run from root to leaf. Whenever an ancestor changes state, all
// descendants restart from their priors. Observations follow the same order,
// unless a single joint emission is supplied for all levels.
class HierarchicalHMM : private detail::JointHMM {
 public:
  explicit HierarchicalHMM(std::vector<Model> levels, std::unique_ptr<Emission> joint_emission = nullptr)
      : JointHMM(Topology::Hierarchical, std::move(levels), std::move(joint_emission)) {}

  std::size_t num_levels() const noexcept { return components_.size(); }

  const Model& level(std::size_t idx) const {
    if (idx >= num_levels()) {
      throw HMMError("HierarchicalHMM::level: index out of range");
    }
    return components_[idx];
  }

  using JointHMM::decode_state;
  using JointHMM::dim;
  using JointHMM::num_states;
  using JointHMM::smooth;
  using JointHMM::viterbi;
};

}  // namespace globeeyes::hmm
