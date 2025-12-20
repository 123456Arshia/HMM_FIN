#include "globeeyes/hmm/api.hpp"
#include "globeeyes/hmm/features/extractor.hpp"
#include "globeeyes/hmm/io/json.hpp"
#include "globeeyes/hmm/io/model_serde.hpp"

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace {

globeeyes::hmm::Vector parse_csv_vector(const std::string& line, int dim) {
  globeeyes::hmm::Vector x(dim);
  std::stringstream ss(line);
  for (int i = 0; i < dim; ++i) {
    std::string token;
    if (!std::getline(ss, token, ',')) {
      throw std::runtime_error("parse_csv_vector: not enough columns for dim");
    }
    x(i) = std::stod(token);
  }
  return x;
}

globeeyes::hmm::Observations load_csv(const std::string& path, int dim) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("failed to open CSV: " + path);
  }

  globeeyes::hmm::Observations obs;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    obs.push_back(parse_csv_vector(line, dim));
  }
  return obs;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: hmm_infer <model.json> <observations.csv> <mode: online|smooth|viterbi>\n";
    return 2;
  }

  const std::string model_path = argv[1];
  const std::string csv_path = argv[2];
  const std::string mode = argv[3];

  try {
    const auto model = globeeyes::hmm::load_model_json(model_path);
    const auto obs = load_csv(csv_path, model.dim());

    if (mode == "online") {
      globeeyes::hmm::OnlineHMM online(model);
      const std::vector<int> horizons{1, 5, 20};
      for (const auto& x : obs) {
        const auto step = online.step(x);
        const auto features =
            globeeyes::hmm::extract_features(model, step.gamma, step.log_likelihood_increment,
                                             step.log_likelihood_cumulative, horizons);
        std::cout << globeeyes::hmm::features_to_json(features).dump() << "\n";
      }
      return 0;
    }

    globeeyes::hmm::BatchHMM batch(model);
    if (mode == "smooth") {
      const auto res = batch.smooth(obs);
      std::cout << "log_likelihood=" << res.log_likelihood << "\n";
      std::cout << globeeyes::hmm::matrix_to_json(res.gamma).dump() << "\n";
      return 0;
    }

    if (mode == "viterbi") {
      const auto res = batch.viterbi(obs);
      std::cout << "log_probability=" << res.log_probability << "\n";
      for (std::size_t i = 0; i < res.states.size(); ++i) {
        std::cout << res.states[i] << (i + 1 == res.states.size() ? '\n' : ',');
      }
      return 0;
    }

    std::cerr << "unknown mode: " << mode << "\n";
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
