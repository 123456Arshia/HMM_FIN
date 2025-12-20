#pragma once

#include "globeeyes/hmm/algorithms/forward_backward.hpp"
#include "globeeyes/hmm/algorithms/viterbi.hpp"
#include "globeeyes/hmm/model.hpp"
#include "globeeyes/hmm/types.hpp"

#include <memory>
#include <vector>

namespace globeeyes::hmm {

class OnlineHMM {
 public:
  struct StepResult {
    Vector gamma;
    Real log_likelihood_increment = 0.0;
    Real log_likelihood_cumulative = 0.0;
  };

  explicit OnlineHMM(Model model);

  OnlineHMM(const OnlineHMM& other);
  OnlineHMM& operator=(const OnlineHMM& other);

  OnlineHMM(OnlineHMM&&) noexcept;
  OnlineHMM& operator=(OnlineHMM&&) noexcept;

  ~OnlineHMM();

  void reset();
  StepResult step(const Eigen::Ref<const Vector>& x_t);

  const Model& model() const;
  const Vector& gamma() const;
  Real log_likelihood() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class BatchHMM {
 public:
  explicit BatchHMM(Model model);

  BatchHMM(const BatchHMM& other);
  BatchHMM& operator=(const BatchHMM& other);

  BatchHMM(BatchHMM&&) noexcept;
  BatchHMM& operator=(BatchHMM&&) noexcept;

  ~BatchHMM();

  FilterResult filter(const Observations& observations) const;
  ForwardBackwardResult smooth(const Observations& observations) const;
  ViterbiResult viterbi(const Observations& observations) const;

  const Model& model() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace globeeyes::hmm
