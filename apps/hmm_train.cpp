#include "globeeyes/hmm/algorithms/baum_welch.hpp"
#include "globeeyes/hmm/io/model_serde.hpp"

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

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
    std::cerr << "usage: hmm_train <init_model.json> <observations.csv> <out_model.json> [max_iters]\n";
    return 2;
  }

  const std::string init_model_path = argv[1];
  const std::string csv_path = argv[2];
  const std::string out_model_path = argv[3];
  const int max_iters = (argc >= 5) ? std::stoi(argv[4]) : 25;

  try {
    const auto initial = globeeyes::hmm::load_model_json(init_model_path);
    const auto observations = load_csv(csv_path, initial.dim());

    globeeyes::hmm::BaumWelchOptions opts;
    opts.max_iters = max_iters;
    opts.tol = 1e-6;
    opts.pseudocount = 1e-9;

    const auto trained = globeeyes::hmm::baum_welch_train(initial, observations, opts);
    globeeyes::hmm::save_model_json(trained.model, out_model_path);

    for (std::size_t i = 0; i < trained.log_likelihoods.size(); ++i) {
      std::cerr << "iter " << i << ": logL=" << trained.log_likelihoods[i] << "\n";
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }

  return 0;
}

