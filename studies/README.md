# Validation and forecasting study

Two tests answer different questions. [Exhaustive enumeration](exhaustive.md) checks whether the implementation computes the requested probabilities. The simulation below asks how useful those probabilities are when the assumed transition matrix is wrong. The [illustration](../docs/explorer.html) is a separate, hand-selected sequence.

[Report (PDF)](../report/report.pdf) · [Full results](../results/summary.csv) · [Experiment](state_forecasts.cpp) · [Independent audit](analyse.py)

## Reproduce from the repository root

Use the [default CMake build](../README.md#run-it-locally) and Python 3.10 or later. The audit uses only the standard library. Replay into a separate directory to preserve the reference files.

```sh
./build/hmm_exhaustive
python3 -I -B -S studies/analyse.py --check
./build/hmm_state_forecasts build/replay
python3 -I -B -S studies/analyse.py --check --input build/replay
python3 -I -B -S studies/explorer.py --check
```

The first command checks log likelihoods, the online filter, both batch posterior calculations, Viterbi scores and forecasts against direct enumeration. The next three commands verify archived results, simulate fresh copies from the fixed seeds and verify both sets. The last checks that the interactive file matches its generator and the trace.

The audit checks the SHA-256 digest of the simulated paths after normalising line endings. It recomputes sequence scores using a scalar Bayes filter and a closed-form forecast, separately from the C++ matrix implementation. It checks the example with a reverse smoothing recursion and verifies path optimality using integer probability products. Floating-point comparisons use absolute tolerance `1e-12`. A failed check returns a nonzero exit code.

## What changes when the chain switches faster?

A synthetic hidden state $Z_t$ emits a noisy binary observation $X_t$. The first state is 1 with probability 0.40. In both processes the probability of emitting 1 is 0.23 in state 0 and 0.73 in state 1. Each row of a transition matrix gives the probabilities of the next state given the current state.

| Generator | From 0 to 1 | From 1 to 0 | Stationary probability of state 1 | Second eigenvalue |
|---|---:|---:|---:|---:|
| Persistent | 0.09 | 0.12 | 3/7 | 0.79 |
| Fast | 0.39 | 0.52 | 3/7 | 0.09 |

Both chains share the same long-run frequency. This keeps the constant baseline fixed across conditions. Their initial probability of 0.40 differs slightly from equilibrium. No observations are discarded as burn-in.

- **Draws.** Each source generates 256 sequences of length 256. The C++ generator seeds `std::mt19937` separately with 13000–13255 for persistent and 23000–23255 for fast. Each step draws the state first and its observation second. Rejecting draws at or above 4,294,967,200 before taking the remainder modulo 100 gives uniform integers from 0 to 99.
- **Comparison.** The persistent model sees both sources. A correctly specified fast model sees exactly the same fast paths. The latter comparison isolates the effect of changing the assumed switching rate on fixed observations. All parameters are specified in advance. There is no fitting or model selection.
- **Timing.** After observing symbols through $t$, the filter forecasts state 1 for $t+h$ with $h$ equal to 1, 5 or 20. Each horizon uses the same 236 origins, $t=1,\ldots,236$. Only evaluation uses the future hidden states.

For a filtered state-1 probability $p_t$, stationary probability $q=3/7$ and second eigenvalue $\lambda$ of the assumed matrix, the two-state forecast simplifies to

$$
p_{t+h\mid t}=q+(p_t-q)\lambda^h.
$$

The C++ implementation instead applies the transition matrix to the full filtered distribution. The fast model has almost forgotten the current state by step five. At step twenty its closed-form forecast rounds to the constant in double precision.

## Scoring and uncertainty

The binary Brier score is the squared difference between the predicted probability and the realised zero-or-one outcome. For each sequence, average over the 236 origins. Subtract this average from the score of the constant forecast on those same outcomes to obtain a **paired gain**. Positive gain favours the model. The Monte Carlo standard error (MCSE) is the sample standard deviation of the 256 sequence gains divided by 16. Overlapping origins within one sequence are dependent. The unit for uncertainty is the complete sequence.

| Source | Model | Steps | Brier | Constant | Gain | MCSE |
|---|---|---:|---:|---:|---:|---:|
| Persistent | Persistent | 1 | 0.182009 | 0.244532 | +0.062523 | 0.001357 |
| | | 5 | 0.235757 | 0.244622 | +0.008866 | 0.000706 |
| | | 20 | 0.244513 | 0.244516 | +0.000003 | 0.000024 |
| Fast | Persistent | 1 | 0.286652 | 0.245131 | −0.041521 | 0.000901 |
| | | 5 | 0.253112 | 0.245216 | −0.007897 | 0.000363 |
| | | 20 | 0.245249 | 0.245239 | −0.000009 | 0.000012 |
| Fast | Fast | 1 | 0.244722 | 0.245131 | +0.000409 | 0.000094 |
| | | 5 | 0.245216 | 0.245216 | −1.08 × 10⁻⁹ | 6.12 × 10⁻⁹ |
| | | 20 | 0.245239 | 0.245239 | 0 | 0 |

**Interpretation.** On fast paths, the persistent model places too much weight on recent evidence. Giving the model the correct switching probabilities brings its one-step score just below the constant baseline. Both chains approach the same baseline at longer horizons. The displayed scores are rounded independently. [Full-precision results](../results/summary.csv) come from the Python calculation after cross-checking the C++ scores.

**Limits.** The realised states are known in the simulator. Neither the transition law nor the observation probabilities are estimated. Varying persistence between generators does not test a change point within a sequence. No stock prices, economic regime labels or portfolio returns enter this study. Parameter recovery, forecasting observed values and real-world financial validity remain untested.

## Data files

| File | Rows | Contents |
|---|---:|---|
| [sequences.csv](../results/sequences.csv) | 512 | Source, seed, binary states and observed symbols. Read both sequences as strings to retain leading zeros. |
| [scores.csv](../results/scores.csv) | 2,304 | Source, assumed model, seed, horizon, Brier score and baseline score averaged over one sequence |
| [summary.csv](../results/summary.csv) | 9 | One row per condition and horizon, including sample sizes, paired gain and MCSE |
| [trace.csv](../results/trace.csv) | 300 | For all prefixes of the 24-symbol example, the one-based time, symbol, filtered and smoothed probabilities of state 1, Viterbi state and one-step probability |

## Rebuild the presentation files

Running `python3 studies/analyse.py` without `--check` rewrites only the summary after validating the archived inputs. Running `python3 studies/explorer.py` rebuilds the standalone HTML. For the static chart, use [figures.py](figures.py) with Matplotlib (reference rendering with Python 3.11 and Matplotlib 3.7.1). The report requires pdfLaTeX with New PX, TeX Gyre Heros, microtype, booktabs and standard LaTeX packages.

```sh
python3 studies/figures.py
mkdir -p build/report
cd report
pdflatex -halt-on-error -output-directory=../build/report report.tex
pdflatex -halt-on-error -output-directory=../build/report report.tex
```

The rebuilt report is in `build/report/report.pdf`. Fonts, timestamps and rendering software can affect the file bytes.

## Attribution

GlobeEyes HMM is Arshia Taghavinejad's software project. AI assistance contributed to code changes, the validation design, implementation, analysis and documentation. The verification scripts and raw simulated data are included so readers can check the results. The report is a software validation note without peer review.

For method background see [Rabiner on HMM inference](https://doi.org/10.1109/5.18626) and [Gneiting and Raftery on proper scoring rules](https://doi.org/10.1198/016214506000001437).
