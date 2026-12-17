#include "observations.hpp"

#include "globeeyes/hmm/api.hpp"
#include "globeeyes/hmm/features/extractor.hpp"
#include "globeeyes/hmm/io/json.hpp"
#include "globeeyes/hmm/io/model_serde.hpp"

#include <iostream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: hmm_infer <model.json> <observations.csv> <mode: online|smooth|viterbi>\n";
    return 2;
  }

  const std::string model_path = argv[1];
  const std::string csv_path = argv[2];
  const std::string mode = argv[3];

  try {
    const auto model = globeeyes::hmm::load_model_json(model_path);
    const auto obs = globeeyes::hmm::cli::load_csv(csv_path, model.dim());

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
