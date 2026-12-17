# globeeyes_hmm

A C++17 Hidden Markov Model library for regime inference. Filter observations as they arrive, smooth a full sequence, decode the most likely state path, forecast state probabilities, or fit a model with Baum–Welch.

The library supports Gaussian, Student-t and categorical emissions. The [factorial and hierarchical models](docs/design.md#factorial-and-hierarchical-models) also support exact batch smoothing and Viterbi decoding.

## Build and test

Use CMake 3.20 or newer and a C++17 compiler. CMake looks for Eigen 3.4, nlohmann/json 3.11 and Catch2 3 locally and downloads missing dependencies. Catch2 is only needed for tests.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

## Try the example

The sample has two Gaussian states and 12 synthetic observations. From the repository root, run

```bash
./build/hmm_infer examples/regimes.json examples/observations.csv viterbi
```

The first four observations belong to the lower-mean state, the next four to the higher-mean state, and the last four return to the first state. The decoded path is

```text
log_probability=-10.1637
0,0,0,0,1,1,1,1,0,0,0,0
```

Fit the model, inspect the saved parameters, and compute smoothed probabilities with

```bash
./build/hmm_train examples/regimes.json examples/observations.csv build/trained.json 10
./build/hmm_inspect build/trained.json
./build/hmm_infer build/trained.json examples/observations.csv smooth
```

## C++ usage

```cpp
#include "globeeyes/hmm/api.hpp"
#include "globeeyes/hmm/emissions/gaussian.hpp"

using namespace globeeyes::hmm;

int main() {
  Vector pi(2); pi << 0.5, 0.5;
  Matrix A(2, 2); A << 0.95, 0.05, 0.10, 0.90;

  Matrix means(2, 1); means << 0.0, 1.0;
  Matrix vars(2, 1); vars << 1.0, 1.0;
  auto emission = std::make_unique<GaussianDiagEmission>(means, vars);

  Model model = Model::from_probabilities(pi, A, std::move(emission));

  OnlineHMM online(model);
  Vector x(1); x << 0.2;
  auto step = online.step(x);
}
```

## CLI tools

The four programs are built by default. To build just the library, configure with `-DGLOBEEYES_HMM_BUILD_APPS=OFF -DGLOBEEYES_HMM_BUILD_TESTS=OFF`.

- `hmm_inspect <model.json>`
- `hmm_infer <model.json> <observations.csv> <online|smooth|viterbi>`
- `hmm_stream_demo <model.json>` (reads whitespace-separated observations from stdin)
- `hmm_train <init_model.json> <observations.csv> <out_model.json> [max_iters]`

CSV files have no header. Each nonblank row contains exactly `d` finite numbers separated by commas. For a discrete model, supply one zero-based category ID per row. Training needs at least two rows. The stream demo takes whitespace-separated values instead of commas.

The `online` mode writes one JSON record per observation, including the filtered distribution, cumulative log-likelihood and forecasts at 1, 5 and 20 steps. The `smooth` mode uses the entire sequence and returns one posterior row per observation. The `viterbi` mode returns a single most likely path.

## Documentation

- [Model design and joint inference](docs/design.md)
- [Forward and backward recursions](docs/math.md)
- [Model JSON schema](docs/model_json_schema.md)
