#include "globeeyes/hmm/emissions/factory.hpp"

#include "globeeyes/hmm/emissions/discrete.hpp"
#include "globeeyes/hmm/emissions/gaussian.hpp"
#include "globeeyes/hmm/emissions/student_t.hpp"
#include "globeeyes/hmm/error.hpp"

#include <string>

namespace globeeyes::hmm {

std::unique_ptr<Emission> emission_from_json(const nlohmann::json& j) {
  if (!j.is_object()) {
    throw HMMError("emission_from_json: expected object");
  }

  const std::string type = j.at("type").get<std::string>();
  if (type == "gaussian_diag") {
    return GaussianDiagEmission::from_json(j);
  }
  if (type == "discrete") {
    return DiscreteEmission::from_json(j);
  }
  if (type == "student_t_diag") {
    return StudentTDiagEmission::from_json(j);
  }

  throw HMMError("emission_from_json: unsupported emission type: " + type);
}

}  // namespace globeeyes::hmm
