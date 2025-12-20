#pragma once

#include "globeeyes/hmm/model.hpp"

#include <vector>

namespace globeeyes::hmm {

struct ViterbiResult {
  std::vector<int> states;  // 0-based
  Real log_probability = 0.0;
};

ViterbiResult viterbi_decode(const Model& model, const Observations& observations);

}  // namespace globeeyes::hmm

