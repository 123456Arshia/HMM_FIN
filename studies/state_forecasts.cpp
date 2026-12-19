// A controlled comparison of causal state forecasts. No parameter fitting or tuning.
#include "globeeyes/hmm/algorithms/forecast.hpp"
#include "globeeyes/hmm/api.hpp"
#include "globeeyes/hmm/emissions/discrete.hpp"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace globeeyes::hmm;
constexpr int kLength = 256, kReplicates = 256;
constexpr std::array<int, 3> kHorizons{1, 5, 20};
constexpr int kOrigins = kLength - kHorizons.back();
constexpr double kBaseline = 3.0 / 7.0;

// Each row gives the probability of the next state being 1, in percent.
// Both transition matrices have equilibrium state-1 probability 3/7.
struct Process {
  std::string_view name;
  int to_one[2];

  Model model() const {
    Vector pi(2);
    pi << 0.6, 0.4;
    Matrix transition(2, 2), emission(2, 2);
    for (int i = 0; i < 2; ++i) {
      transition(i, 1) = to_one[i] / 100.0;
      transition(i, 0) = 1.0 - transition(i, 1);
    }
    emission << 0.77, 0.23, 0.27, 0.73;
    return Model::from_probabilities(pi, transition, std::make_unique<DiscreteEmission>(emission));
  }
};
constexpr Process persistent{"persistent", {9, 88}}, fast{"fast", {39, 48}};

std::ofstream output(const std::filesystem::path& file) {
  std::ofstream stream;
  stream.exceptions(std::ios::badbit | std::ios::failbit);
  stream.open(file);
  stream << std::setprecision(17);
  return stream;
}

struct Series {
  std::string states;
  std::string symbols;
};

Series simulate(const Process& source, unsigned seed) {
  std::mt19937 engine(seed);
  // Rejection before modulo gives an unbiased, portable integer draw in [0, 99].
  auto event = [&](unsigned percent) {
    auto value = engine();
    while (value >= 4294967200u) value = engine();
    return value % 100 < percent;
  };
  Series series;
  int state = 0;
  for (int t = 0; t < kLength; ++t) {
    state = event(t == 0 ? 40 : source.to_one[state]);
    series.states += static_cast<char>('0' + state);
    series.symbols += event(state == 0 ? 23 : 73) ? '1' : '0';
  }
  return series;
}

void score(const Series& series, const Process& source, const Process& assumed,
           unsigned seed, std::ostream& out) {
  const auto model = assumed.model();
  const Matrix transition = model.a();
  OnlineHMM online(model);
  std::array<double, kHorizons.size()> scores{}, baselines{};
  for (int t = 0; t < kOrigins; ++t) {
    const auto step = online.step(Vector::Constant(1, series.symbols[t] - '0'));
    for (std::size_t i = 0; i < kHorizons.size(); ++i) {
      const int h = kHorizons[i];
      const double p = forecast_distribution(step.gamma, transition, h)(1);
      if (!(0 <= p && p <= 1)) throw std::runtime_error("Invalid state forecast");
      const int y = series.states[t + h] - '0';
      scores[i] += (p - y) * (p - y);
      baselines[i] += (kBaseline - y) * (kBaseline - y);
    }
  }
  for (std::size_t i = 0; i < kHorizons.size(); ++i) {
    out << source.name << ',' << assumed.name << ',' << seed << ',' << kHorizons[i] << ','
        << scores[i] / kOrigins << ',' << baselines[i] / kOrigins << '\n';
  }
}

// Keep every prefix so the offline explorer can reveal how later symbols change past estimates.
void trace(const std::filesystem::path& folder) {
  auto out = output(folder / "trace.csv");
  out << "prefix,time,symbol,filter,smooth,viterbi,next\n";
  const auto model = persistent.model();
  const BatchHMM batch(model);
  Observations obs;
  for (char c : std::string("000100011011110010000111")) {
    obs.push_back(Vector::Constant(1, c - '0'));
    const auto f = batch.filter(obs);
    const auto s = batch.smooth(obs);
    const auto path = batch.viterbi(obs);
    for (std::size_t i = 0; i < obs.size(); ++i) {
      const Vector gamma = f.gamma.row(i).transpose();
      out << obs.size() << ',' << i + 1 << ',' << obs[i](0) << ',' << gamma(1) << ','
          << s.gamma(i, 1) << ',' << path.states[i] << ','
          << forecast_distribution(gamma, model.a(), 1)(1) << '\n';
    }
  }
  out.close();
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: hmm_state_forecasts <output-directory>\n";
    return 2;
  }
  try {
    const std::filesystem::path folder(argv[1]);
    std::filesystem::create_directories(folder);
    trace(folder);
    auto data = output(folder / "sequences.csv");
    auto scores = output(folder / "scores.csv");
    data << "source,seed,states,symbols\n";
    scores << "source,assumed,seed,horizon,brier,baseline\n";
    for (int i = 0; i < kReplicates; ++i) {
      for (auto source : {persistent, fast}) {
        const unsigned seed = (source.name == "fast" ? 23000 : 13000) + i;
        const auto series = simulate(source, seed);
        data << source.name << ',' << seed << ',' << series.states << ',' << series.symbols << '\n';
        score(series, source, persistent, seed, scores);
        if (source.name == "fast") score(series, source, fast, seed, scores);
      }
    }
    data.close();
    scores.close();
    std::cout << "Wrote 512 simulated sequences, 2304 sequence scores and 300 example rows.\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
