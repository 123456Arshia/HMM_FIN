#pragma once

#include <stdexcept>
#include <string>

namespace globeeyes::hmm {

class HMMError : public std::runtime_error {
 public:
  explicit HMMError(const std::string& message) : std::runtime_error(message) {}
};

}  // namespace globeeyes::hmm

