# Design

`globeeyes_hmm` is a small C++17 library for Hidden Markov Models (HMMs) focused on:

- online filtering (`P(s_t | x_{1:t})`) for streaming feature pipelines
- offline smoothing (`P(s_t | x_{1:T})`) for research/backtests
- Viterbi decoding (`argmax_s P(s_{1:T} | x_{1:T})`)
- regime forecasting (`gamma_t^T A^h`)
- model monitoring via log-likelihood

The core API is intentionally narrow: `Model`, `OnlineHMM`, `BatchHMM`.

## Numerical stability

All inference runs in log-domain with `logsumexp`-based normalization.

## Emissions

Emissions implement a small runtime-polymorphic interface (`Emission`) so downstream modules can depend on stable headers and JSON serialization.

Built-in emissions:

- `GaussianDiagEmission` (`type = "gaussian_diag"`)
- `StudentTDiagEmission` (`type = "student_t_diag"`, `nu` held fixed during EM updates)
- `DiscreteEmission` (`type = "discrete"`, useful for tests and categorical observations)

## Training

Baum–Welch (EM) is implemented for maximum-likelihood estimation:

- E-step: forward-backward to compute `gamma_t(i)` and transition expectations
- M-step: update `pi`, `A`, and emission parameters via `Emission::m_step`
