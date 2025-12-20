#pragma once

#include "globeeyes/hmm/emissions/emission_concept.hpp"

#include <nlohmann/json.hpp>

namespace globeeyes::hmm {

class StudentTDiagEmission final : public Emission {
 public:
  StudentTDiagEmission(int num_states, int dim);
  StudentTDiagEmission(Matrix means, Matrix variances, Vector nus);

  std::unique_ptr<Emission> clone() const override;
  std::string type() const override;

  int num_states() const override;
  int dim() const override;

  Real log_prob(int state, const Eigen::Ref<const Vector>& x) const override;

  void m_step(const Observations& observations, const Eigen::Ref<const Matrix>& gamma) override;

  nlohmann::json to_json() const override;
  static std::unique_ptr<StudentTDiagEmission> from_json(const nlohmann::json& j);

  const Matrix& means() const;
  const Matrix& variances() const;
  const Vector& nus() const;

  void set_means(Matrix means);
  void set_variances(Matrix variances);
  void set_nus(Vector nus);
  void set_min_variance(Real min_variance);

 private:
  int k_ = 0;
  int d_ = 0;
  Matrix means_;
  Matrix variances_;
  Vector nus_;
  Real min_variance_ = 1e-8;
};

}  // namespace globeeyes::hmm

