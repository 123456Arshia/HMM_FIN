#include "globeeyes/hmm/io/model_serde.hpp"

#include "globeeyes/hmm/error.hpp"

#include <fstream>

#include <nlohmann/json.hpp>

namespace globeeyes::hmm {

Model load_model_json(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw HMMError("load_model_json: failed to open " + path);
  }

  nlohmann::json j;
  in >> j;
  return Model::from_json(j);
}

void save_model_json(const Model& model, const std::string& path) {
  std::ofstream out(path);
  if (!out) {
    throw HMMError("save_model_json: failed to open " + path);
  }

  out << model.to_json().dump(2) << '\n';
}

}  // namespace globeeyes::hmm

