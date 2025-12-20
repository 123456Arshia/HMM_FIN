#pragma once

#include "globeeyes/hmm/model.hpp"

#include <vector>

namespace globeeyes::hmm {

struct BaumWelchOptions {
  int max_iters = 50;
  Real tol = 1e-6;
  Real pseudocount = 1e-12;
};

struct BaumWelchResult {
  Model model;
  std::vector<Real> log_likelihoods;
};

BaumWelchResult baum_welch_train(const Model& initial,
                                const Observations& observations,
                                const BaumWelchOptions& options);

}  // namespace globeeyes::hmm

