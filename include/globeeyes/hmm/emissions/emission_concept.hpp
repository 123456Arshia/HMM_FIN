#pragma once

#include "globeeyes/hmm/types.hpp"

#include <memory>
#include <string>

#include <nlohmann/json_fwd.hpp>

namespace globeeyes::hmm {

class Emission {
 public:
  virtual ~Emission() = default;

  virtual std::unique_ptr<Emission> clone() const = 0;
  virtual std::string type() const = 0;

  virtual int num_states() const = 0;
  virtual int dim() const = 0;

  virtual Real log_prob(int state, const Eigen::Ref<const Vector>& x) const = 0;

  virtual void m_step(const Observations& observations, const Eigen::Ref<const Matrix>& gamma) = 0;

  virtual nlohmann::json to_json() const = 0;
};

}  // namespace globeeyes::hmm

