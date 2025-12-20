#pragma once

#include "globeeyes/hmm/emissions/emission_concept.hpp"

#include <nlohmann/json.hpp>

namespace globeeyes::hmm {

class DiscreteEmission final : public Emission {
 public:
  DiscreteEmission(int num_states, int num_categories);
  DiscreteEmission(Matrix probabilities);

  std::unique_ptr<Emission> clone() const override;
  std::string type() const override;

  int num_states() const override;
  int dim() const override;

  int num_categories() const;

  Real log_prob(int state, const Eigen::Ref<const Vector>& x) const override;

  void m_step(const Observations& observations, const Eigen::Ref<const Matrix>& gamma) override;

  nlohmann::json to_json() const override;
  static std::unique_ptr<DiscreteEmission> from_json(const nlohmann::json& j);

  const Matrix& probabilities() const;

 private:
  int k_ = 0;
  int m_ = 0;
  Matrix probs_;
};

}  // namespace globeeyes::hmm

