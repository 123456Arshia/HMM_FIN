#pragma once

#include "globeeyes/hmm/model.hpp"

#include <string>

namespace globeeyes::hmm {

Model load_model_json(const std::string& path);
void save_model_json(const Model& model, const std::string& path);

}  // namespace globeeyes::hmm

