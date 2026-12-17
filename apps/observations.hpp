#pragma once

#include "globeeyes/hmm/types.hpp"

#include <cctype>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace globeeyes::hmm::cli {

enum class Format { Csv, Whitespace };

inline Vector parse_observation(const std::string& line, std::size_t line_no, int dim, Format format) {
  const auto invalid_row = [&] {
    const char* separator = format == Format::Csv ? "commas" : "whitespace";
    const auto expected = dim == 1 ? "one finite number" :
        std::to_string(dim) + " finite numbers separated by " + separator;
    throw std::runtime_error("line " + std::to_string(line_no) + ": expected exactly " + expected);
  };

  std::istringstream row(line);
  Vector x(dim);
  for (int i = 0; i < dim; ++i) {
    if (i > 0) {
      if (format == Format::Csv) {
        char delimiter;
        if (!(row >> delimiter) || delimiter != ',') {
          invalid_row();
        }
      } else if (!std::isspace(row.peek())) {
        invalid_row();
      }
    }
    if (!(row >> x(i)) || !std::isfinite(x(i))) {
      invalid_row();
    }
  }
  if (!(row >> std::ws).eof()) {
    invalid_row();
  }
  return x;
}

inline Observations load_csv(const std::string& path, int dim) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("failed to open CSV: " + path);
  }

  Observations observations;
  std::string line;
  std::size_t line_no = 0;
  while (std::getline(in, line)) {
    ++line_no;
    if (line.find_first_not_of(" \t\r") != std::string::npos) {
      observations.push_back(parse_observation(line, line_no, dim, Format::Csv));
    }
  }
  if (in.bad()) {
    throw std::runtime_error("failed to read CSV: " + path);
  }
  if (observations.empty()) {
    throw std::runtime_error("no observations in CSV: " + path);
  }
  return observations;
}

}  // namespace globeeyes::hmm::cli
