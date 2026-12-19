#include "observations.hpp"

#include "globeeyes/hmm/algorithms/baum_welch.hpp"
#include "globeeyes/hmm/algorithms/forward_backward.hpp"
#include "globeeyes/hmm/io/model_serde.hpp"

#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
  if (argc < 4 || argc > 5) {
    std::cerr << "usage: hmm_train <init_model.json> <observations.csv> <out_model.json> [max_iters]\n";
    return 2;
  }

  const std::string init_model_path = argv[1];
  const std::string csv_path = argv[2];
  const std::string out_model_path = argv[3];

  try {
    int max_iters = 25;
    if (argc == 5) {
      std::istringstream arg(argv[4]);
      if (!(arg >> max_iters) || max_iters <= 0 || !(arg >> std::ws).eof()) {
        std::cerr << "error: max_iters must be a positive integer\n";
        return 2;
      }
    }

    const auto initial = globeeyes::hmm::load_model_json(init_model_path);
    const auto observations = globeeyes::hmm::cli::load_csv(csv_path, initial.dim());

    globeeyes::hmm::BaumWelchOptions opts;
    opts.max_iters = max_iters;
    opts.tol = 1e-6;
    opts.pseudocount = 1e-9;

    const auto trained = globeeyes::hmm::baum_welch_train(initial, observations, opts);
    // The iteration history records scores before each parameter update.
    const auto final_score = globeeyes::hmm::filter_posteriors(trained.model, observations).log_likelihood;
    globeeyes::hmm::save_model_json(trained.model, out_model_path);

    for (std::size_t i = 0; i < trained.log_likelihoods.size(); ++i) {
      std::cerr << "iter " << i << ": logL=" << trained.log_likelihoods[i] << "\n";
    }
    std::cerr << "final log_likelihood=" << final_score << "\n";
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }

  return 0;
}

