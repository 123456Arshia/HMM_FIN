#include "globeeyes/hmm/topology/detail/joint_hmm.hpp"

#include "../algorithms/batch_inference.hpp"
#include "globeeyes/hmm/math/logsumexp.hpp"

#include <cmath>
#include <limits>
#include <utility>

namespace globeeyes::hmm::detail {

JointHMM::JointHMM(Topology topology, std::vector<Model> components, std::unique_ptr<Emission> joint_emission)
    : components_(std::move(components)), topology_(topology), joint_emission_(std::move(joint_emission)) {
  if (components_.empty()) {
    throw HMMError("JointHMM: at least one component is required");
  }
  for (const auto& model : components_) {
    model.validate();
    if (states_ > std::numeric_limits<int>::max() / model.num_states()) {
      throw HMMError("JointHMM: joint state count exceeds the range of state IDs");
    }
    states_ *= model.num_states();
    if (!joint_emission_) {
      if (dim_ > std::numeric_limits<int>::max() - model.dim()) {
        throw HMMError("JointHMM: observation dimension overflow");
      }
      dim_ += model.dim();
    }
  }
  if (joint_emission_) {
    if (joint_emission_->num_states() != states_ || joint_emission_->dim() <= 0) {
      throw HMMError("JointHMM: joint emission must have one row per joint state and positive dimension");
    }
    dim_ = joint_emission_->dim();
  }
}

std::vector<int> JointHMM::decode_state(int state) const {
  if (state < 0 || state >= states_) {
    throw HMMError("JointHMM::decode_state: index out of range");
  }
  std::vector<int> tuple(components_.size());
  for (std::size_t n = components_.size(); n > 0; --n) {
    const int k = components_[n - 1].num_states();
    tuple[n - 1] = state % k;
    state /= k;
  }
  return tuple;
}

Vector JointHMM::initial() const {
  Vector log_pi = Vector::Zero(states_);
  int stride = states_;
  for (const auto& model : components_) {
    stride /= model.num_states();
    for (int id = 0; id < states_; ++id) {
      log_pi(id) += model.log_pi()((id / stride) % model.num_states());
    }
  }
  return log_pi;
}

Matrix JointHMM::emissions(const Observations& observations) const {
  if (observations.empty()) {
    throw HMMError("JointHMM: empty observations");
  }
  for (const auto& x : observations) {
    if (x.size() != dim_ || !x.allFinite()) {
      throw HMMError("JointHMM: expected a finite observation of the model dimension");
    }
  }

  Matrix log_b = Matrix::Zero(static_cast<Index>(observations.size()), states_);
  for (Index row = 0; row < log_b.rows(); ++row) {
    const auto& x = observations[static_cast<std::size_t>(row)];
    if (joint_emission_) {
      for (int id = 0; id < states_; ++id) {
        log_b(row, id) = joint_emission_->log_prob(id, x);
      }
    } else {
      int offset = 0;
      int stride = states_;
      for (const auto& model : components_) {
        const int k = model.num_states();
        stride /= k;
        for (int i = 0; i < k; ++i) {
          const Real score = model.emission().log_prob(i, x.segment(offset, model.dim()));
          for (Index start = i * stride; start < states_; start += k * stride) {
            log_b.row(row).segment(start, stride).array() += score;
          }
        }
        offset += model.dim();
      }
    }
    if (!std::isfinite(log_b.row(row).maxCoeff()) || log_b.row(row).hasNaN()) {
      throw HMMError("JointHMM: invalid or impossible observation");
    }
  }
  return log_b;
}

// Apply the transition one component at a time, from last to first. After
// processing a suffix, "normal" holds its ordinary transition scores and
// "reset" its scores if every state in that suffix is redrawn from its prior.
// A changed ancestor selects the latter, even if an intermediate state agrees.
// In max mode, carry the original joint source ID through all reductions.
Vector JointHMM::propagate(const Vector& input, bool backward, Eigen::VectorXi* predecessors) const {
  const bool hierarchical = topology_ == Topology::Hierarchical;
  const bool maximize = predecessors != nullptr;
  struct Message {
    Vector scores;
    Eigen::VectorXi sources;
  };
  Message normal{input, {}};
  if (maximize) {
    normal.sources.setLinSpaced(states_, 0, states_ - 1);
  }
  Message reset;
  if (hierarchical) {
    reset = normal;
  }

  int stride = 1;
  for (auto it = components_.rbegin(); it != components_.rend(); ++it) {
    const int k = it->num_states();
    Vector terms(k);
    Eigen::VectorXi origins(maximize ? k : 0);

    auto advance = [&](bool restart) {
      Message next{Vector(states_), Eigen::VectorXi(maximize ? states_ : 0)};
      for (int dest = 0; dest < states_; ++dest) {
        const int j = (dest / stride) % k;
        const int base = dest - j * stride;
        for (int i = 0; i < k; ++i) {
          const int src = base + i * stride;
          const Message& suffix = hierarchical && (restart || i != j) ? reset : normal;
          const int from = backward ? j : i;
          const int to = backward ? i : j;
          const Real weight = restart ? it->log_pi()(to) : it->log_a()(from, to);
          terms(i) = suffix.scores(src) + weight;
          if (maximize) {
            origins(i) = suffix.sources(src);
          }
        }
        if (maximize) {
          Index best = 0;
          next.scores(dest) = terms.maxCoeff(&best);
          next.sources(dest) = origins(best);
        } else {
          next.scores(dest) = logsumexp(terms);
        }
      }
      return next;
    };

    normal = advance(false);
    if (hierarchical && it + 1 != components_.rend()) {
      reset = advance(true);
    }
    stride *= k;
  }
  if (maximize) {
    *predecessors = std::move(normal.sources);
  }
  return std::move(normal.scores);
}

ForwardBackwardResult JointHMM::smooth(const Observations& observations) const {
  const Matrix log_b = emissions(observations);
  return smooth_log(initial(), log_b, [&](const Vector& scores, bool backward) {
    return propagate(scores, backward, nullptr);
  });
}

ViterbiResult JointHMM::viterbi(const Observations& observations) const {
  const Matrix log_b = emissions(observations);
  return viterbi_log(initial(), log_b, [&](const Vector& scores, Eigen::VectorXi& predecessors) {
    return propagate(scores, false, &predecessors);
  });
}

}  // namespace globeeyes::hmm::detail
