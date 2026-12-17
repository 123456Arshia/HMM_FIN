#include "observations.hpp"

#include "globeeyes/hmm/api.hpp"
#include "globeeyes/hmm/io/model_serde.hpp"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: hmm_stream_demo <model.json>\n";
    std::cerr << "reads whitespace-separated observations from stdin\n";
    return 2;
  }

  try {
    const auto model = globeeyes::hmm::load_model_json(argv[1]);
    globeeyes::hmm::OnlineHMM online(model);

    std::string line;
    std::size_t line_no = 0;
    while (std::getline(std::cin, line)) {
      ++line_no;
      if (line.find_first_not_of(" \t\r") == std::string::npos) {
        continue;
      }
      const auto x = globeeyes::hmm::cli::parse_observation(
          line, line_no, model.dim(), globeeyes::hmm::cli::Format::Whitespace);
      const auto step = online.step(x);
      std::cout << step.gamma.transpose() << "\n";
    }
    if (std::cin.bad()) {
      std::cerr << "error: failed to read stdin\n";
      return 1;
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
  return 0;
}

