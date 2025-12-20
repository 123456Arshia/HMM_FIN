#pragma once

#include "globeeyes/hmm/emissions/emission_concept.hpp"
#include "globeeyes/hmm/types.hpp"

#include <memory>

#include <nlohmann/json_fwd.hpp>

namespace globeeyes::hmm {

class Model {
 public:
  Model() = default;
  Model(Vector log_pi, Matrix log_a, std::unique_ptr<Emission> emission);

  Model(const Model& other);
  Model& operator=(const Model& other);

  Model(Model&&) noexcept = default;
  Model& operator=(Model&&) noexcept = default;

  ~Model() = default;

  static Model from_probabilities(const Vector& pi,
                                  const Matrix& a,
                                  std::unique_ptr<Emission> emission);

  int num_states() const;
  int dim() const;

  const Vector& log_pi() const;
  const Matrix& log_a() const;

  Vector pi() const;
  Matrix a() const;

  const Emission& emission() const;
  Emission& emission();

  void set_log_pi(Vector log_pi);
  void set_log_a(Matrix log_a);

  void validate() const;

  nlohmann::json to_json() const;
  static Model from_json(const nlohmann::json& j);

 private:
  Vector log_pi_;
  Matrix log_a_;
  std::unique_ptr<Emission> emission_;
};

}  // namespace globeeyes::hmm

