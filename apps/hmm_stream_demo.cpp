#include "globeeyes/hmm/api.hpp"
#include "globeeyes/hmm/io/model_serde.hpp"

#include <iostream>
#include <sstream>
#include <string>

namespace {

globeeyes::hmm::Vector parse_vector(const std::string& line, int dim) {
  globeeyes::hmm::Vector x(dim);
  std::stringstream ss(line);
  for (int i = 0; i < dim; ++i) {
    if (!(ss >> x(i))) {
      throw std::runtime_error("expected " + std::to_string(dim) + " numbers per line");
    }
  }
  return x;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: hmm_stream_demo <model.json>\n";
    std::cerr << "reads whitespace-separated observations from stdin\n";
    return 2;
  }

  try {
    const auto model = globeeyes::hmm::load_model_json(argv[1]);
    globeeyes::hmm::OnlineHMM online(model);

    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.empty()) {
        continue;
      }
      const auto x = parse_vector(line, model.dim());
      const auto step = online.step(x);
      std::cout << step.gamma.transpose() << "\n";
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
  return 0;
}

