# Exact checks on short binary sequences

[The executable](exhaustive.cpp) compares GlobeEyes HMM with direct enumeration for one fixed categorical model. It checks every binary observation string of lengths 1 through 8. All 510 decoded paths attained the maximum joint probability to the stated tolerance.

## Reproduce

After configuring the [project](../README.md) in `build/`, run these commands from the repository root.

```sh
cmake --build build --target hmm_exhaustive
./build/hmm_exhaustive
```

The executable needs no data files, random seed or network access. It prints the number of scalar comparisons and the largest absolute discrepancy for each metric. It exits with a nonzero status if an error exceeds `1e-11`, a value is nonfinite, a returned shape or state is invalid, or the reference distribution fails its mass check. This is a standalone numerical check, separate from the Catch2 suite.

## Reference calculation

The initial probabilities are 0.60 and 0.40. Rows index the current state.

| State | Next 0 | Next 1 | Emit 0 | Emit 1 |
|---|---:|---:|---:|---:|
| 0 | 0.91 | 0.09 | 0.77 | 0.23 |
| 1 | 0.12 | 0.88 | 0.27 | 0.73 |

For each observation string of length $T$, the reference multiplies initial, transition and emission probabilities along all $2^T$ hidden paths. It uses scalar arithmetic with the input probabilities directly. Summing those products gives the likelihood. Summing over paths that visit a particular state at a particular time and dividing by the likelihood gives its smoothed probability. At each length, the likelihoods of all observation strings must sum to one.

- **Filtering** uses the last posterior of each separately enumerated prefix. The online log increment is checked against the log of successive prefix likelihoods’ ratio. The empty prefix has likelihood one.
- **Smoothing** uses the full string at every position. Both batch routines must return the log of the enumerated likelihood.
- **Viterbi decoding** checks the library’s reported log joint score and separately recomputes the score of its returned path. Any tied maximum is valid.
- **Forecasting** starts from the final enumerated posterior and repeatedly applies the two scalar transition equations without future observations. The library starts from the online posterior. Horizons 0 through 8 include the identity case.

## Observed absolute errors

The reference run used Apple Clang 21, C++17, Eigen 3.4.0 and release optimisation on macOS arm64. It covered 87,380 observation/path pairs, 3,586 time positions and 4,590 forecast distributions.

| Quantity | Scalar comparisons | Maximum absolute error |
|---|---:|---:|
| Batch log likelihood, both routines | 1,020 | 4.441e-15 |
| Online cumulative log likelihood | 3,586 | 3.553e-15 |
| Online log increment | 3,586 | 3.331e-15 |
| Batch filtering | 7,172 | 2.554e-15 |
| Online filtering | 7,172 | 2.331e-15 |
| Smoothing | 7,172 | 3.775e-15 |
| Viterbi log joint score | 510 | 1.776e-15 |
| Recomputed log joint score of decoded path | 510 | 0 |
| Forecast state probabilities | 9,180 | 2.331e-15 |

Enumeration covers this finite input set exactly. The arithmetic is floating point. On this machine, `long double` and `double` both have 53 bits of significand precision. Other platforms can produce slightly different errors. This test uses positive probabilities and short sequences. It gives no evidence about parameter recovery, rare-event stability on long sequences or predictive performance on market data.
