# globeeyes_hmm

Reusable Hidden Markov Model (HMM) library for regime inference (online filtering, batch smoothing, Viterbi decoding, forecasting) with JSON serialization and unit tests.

## Build

```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build
```

## Usage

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

## Docs

- `docs/design.md`
- `docs/math.md`
- `docs/model_json_schema.md`

## CLI tools

Built when `GLOBEEYES_HMM_BUILD_APPS=ON` (default):

- `hmm_inspect <model.json>`
- `hmm_infer <model.json> <observations.csv> <online|smooth|viterbi>`
- `hmm_stream_demo <model.json>` (reads whitespace-separated observations from stdin)
- `hmm_train <init_model.json> <observations.csv> <out_model.json> [max_iters]`
