#pragma once

#include "globeeyes/hmm/api.hpp"
#include "globeeyes/hmm/error.hpp"

#include <memory>
#include <vector>

namespace globeeyes::hmm::detail {

// Common state layout and exact batch inference for both joint topologies.
class JointHMM {
 public:
  int num_states() const noexcept { return states_; }
  int dim() const noexcept { return dim_; }
  std::vector<int> decode_state(int state) const;

  ForwardBackwardResult smooth(const Observations& observations) const;
  ViterbiResult viterbi(const Observations& observations) const;

 protected:
  enum class Topology { Factorial, Hierarchical };

  JointHMM(Topology topology, std::vector<Model> components, std::unique_ptr<Emission> joint_emission);

  std::vector<Model> components_;

 private:
  Topology topology_;
  std::shared_ptr<const Emission> joint_emission_;
  int states_ = 1;
  int dim_ = 0;

  Vector initial() const;
  Matrix emissions(const Observations& observations) const;
  Vector propagate(const Vector& input, bool backward, Eigen::VectorXi* predecessors) const;
};

}  // namespace globeeyes::hmm::detail
