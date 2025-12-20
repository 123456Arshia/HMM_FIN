#include "globeeyes/hmm/io/model_serde.hpp"

#include <iostream>

#include <nlohmann/json.hpp>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: hmm_inspect <model.json>\n";
    return 2;
  }

  try {
    const auto model = globeeyes::hmm::load_model_json(argv[1]);
    std::cout << model.to_json().dump(2) << '\n';
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }

  return 0;
}
