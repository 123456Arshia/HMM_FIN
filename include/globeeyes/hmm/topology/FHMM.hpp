#pragma once

#include "globeeyes/hmm/topology/detail/joint_hmm.hpp"

#include <cstddef>
#include <utility>

namespace globeeyes::hmm {

// Independent hidden chains. By default x concatenates one observation per
// chain. A joint emission instead scores the full x for each state tuple.
class FactorialHMM : private detail::JointHMM {
 public:
  explicit FactorialHMM(std::vector<Model> chains, std::unique_ptr<Emission> joint_emission = nullptr)
      : JointHMM(Topology::Factorial, std::move(chains), std::move(joint_emission)) {}

  std::size_t num_chains() const noexcept { return components_.size(); }

  const Model& chain(std::size_t idx) const {
    if (idx >= num_chains()) {
      throw HMMError("FactorialHMM::chain: index out of range");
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
