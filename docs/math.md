# Inference and estimation

Consider one sequence of $T$ observations $x_0,\ldots,x_{T-1}$ with $K$ hidden
states. Time and state indices start at zero. Write $\pi_i=P(s_0=i)$,
$A_{ij}=P(s_{t+1}=j\mid s_t=i)$ and $b_i(x)=p(x\mid s_t=i)$. Each row of
$A$ sums to one. The emission $b_i$ is a mass for discrete data and a density
for continuous data. The [model format](model_json_schema.md) defines its parameters.

$$
p(s_{0:T-1},x_{0:T-1}) =
\pi_{s_0} b_{s_0}(x_0)
\prod_{t=1}^{T-1} A_{s_{t-1},s_t} b_{s_t}(x_t).
$$

## Filtering and sequence likelihood

Let $\ell_t(i)=\log b_i(x_t)$ and $\operatorname{LSE}_i u_i=\log\sum_i e^{u_i}$.
The [batch forward pass](../src/algorithms/forward_backward.cpp) stores
$a_t(i)=\log p(x_{0:t},s_t=i)$ in `log_alpha`.

$$
\begin{aligned}
a_0(i)&=\log\pi_i+\ell_0(i),\\
a_t(j)&=\ell_t(j)+\operatorname{LSE}_i\big[a_{t-1}(i)+\log A_{ij}\big],\\
L_t&=\operatorname{LSE}_i a_t(i),\qquad f_t(i)=e^{a_t(i)-L_t}.
\end{aligned}
$$

The filtered vector $f_t$ conditions only on observations through $t$.
`BatchHMM::filter` returns it in row $t$ of `gamma`.
[`OnlineHMM::step`](../src/api.cpp) normalises at each step and keeps the
log of this vector. With $L_{-1}=0$, `log_likelihood_increment` is
$L_t-L_{t-1}=\log p(x_t\mid x_{0:t-1})$. The sum of these increments equals
the batch log-likelihood $L_{T-1}$ up to rounding. A zero probability has log
value $-\infty$. If all paths become impossible, inference raises `HMMError`.

## Smoothing

The [backward pass](../src/algorithms/forward_backward.cpp) stores
$r_t(i)=\log p(x_{t+1:T-1}\mid s_t=i)$ in `log_beta`.

$$
\begin{aligned}
r_{T-1}(i)&=0,\\
r_t(i)&=\operatorname{LSE}_j\big[\log A_{ij}+\ell_{t+1}(j)+r_{t+1}(j)\big],\\
\gamma_t(i)&=P(s_t=i\mid x_{0:T-1})
=\operatorname{softmax}_i\big(a_t+r_t\big).
\end{aligned}
$$

`BatchHMM::smooth` returns $\gamma_t$ in row $t$ of `gamma`. Later observations
can change every earlier row. The final row agrees with the filter because its
backward message is zero.

## Decoding a complete path

[Viterbi decoding](../src/algorithms/viterbi.cpp) maximises the joint score of
a whole path. Selecting the largest smoothed probability at each time separately
can even produce a transition with zero probability.

$$
\delta_0(i)=a_0(i),\qquad
\delta_t(j)=\ell_t(j)+\max_i\big[\delta_{t-1}(i)+\log A_{ij}\big].
$$

The decoder saves the maximising predecessor for each destination and traces
back from the best final state. `states` contains this path $s^*$.
`log_probability` is $\max_i\delta_{T-1}(i)=\log p(s^*,x_{0:T-1})$.
Subtract $L_{T-1}$ to obtain the log posterior probability of the path.

## Forecasting a hidden state

Given a filtered **column** vector $f_t$ and an integer horizon $h\geq0$,
[`forecast_distribution`](../src/algorithms/forecast.cpp) computes

$$
P(s_{t+h}=\cdot\mid x_{0:t})=(A^\top)^h f_t .
$$

The function applies $A^\top$ once per step in probability space. At $h=0$
it returns the input. `transition_power` computes $A^h$ by repeated squaring.
These are state probabilities. A predictive density for an observation would
also require mixing the emission densities with those probabilities. For a
historical forecast, use the filter and parameters available at the forecast
origin. A smoothed interior row already contains future information.

## Baum–Welch training

[`baum_welch_train`](../src/algorithms/baum_welch.cpp) fits one sequence of at
least two observations. The E-step combines smoothed state weights with the
posterior probabilities of adjacent state pairs.

$$
\xi_t(i,j)=\exp\big[a_t(i)+\log A_{ij}+\ell_{t+1}(j)+r_{t+1}(j)-L_{T-1}\big].
$$

With pseudocount $c$, the M-step updates the initial and transition probabilities.

$$
\pi'_i=\frac{\gamma_0(i)+c}{1+Kc},\qquad
A'_{ij}=
\frac{\sum_{t=0}^{T-2}\xi_t(i,j)+c}
{\sum_{t=0}^{T-2}\gamma_t(i)+Kc}.
$$

A positive $c$ can reopen zero transitions. With $c=0$, a state with no
expected outgoing mass gives an undefined transition row and training fails.
Each emission uses all $T$ smoothed rows.

- [Gaussian](../src/emissions/gaussian.cpp) uses weighted coordinate means and variances.
- [Student-t](../src/emissions/student_t.cpp) fixes $\nu_i$ and weights each
  observation by $w_{ti}=(\nu_i+d)/(\nu_i+D_{ti}^2)$, where $D_{ti}^2$ is
  the squared Mahalanobis distance under the old location and scale. Location
  uses weights $\gamma_t(i)w_{ti}$. The scale update divides the weighted
  squared deviations about the new location by $\sum_t\gamma_t(i)$.
- [Discrete](../src/emissions/discrete.cpp) adds $10^{-12}$ to each expected
  category count before row normalisation, independently of $c$.

[Default options](../include/globeeyes/hmm/algorithms/baum_welch.hpp) set
`max_iters = 50`, `tol = 1e-6` and `pseudocount = 1e-12`. Each iteration
records the likelihood **before** updating. Training stops early when the
change is non-negative and strictly below `tol`. At the iteration limit the
returned model has undergone one more update than the last recorded score.
Recompute its likelihood with `BatchHMM(result.model).filter(obs).log_likelihood`.
[The training CLI](../apps/hmm_train.cpp) already rescores the returned model.
Initialisation can affect the fitted solution and the ordering of state labels.

## Comparing fitted models

[`aic_bic`](../include/globeeyes/hmm/algorithms/AI_BIC.hpp) scores the supplied
model on the supplied sequence using the filter. For $p$ parameters it returns
$\mathrm{AIC}=2p-2L_{T-1}$ and $\mathrm{BIC}=p\log T-2L_{T-1}$.

The parameter count includes $K-1$ initial and $K(K-1)$ transition parameters,
even if some transitions are fixed. Emissions add $K(M-1)$ for $M$ categories
or $2Kd$ for either diagonal continuous family. Setting `include_student_t_nu`
adds $K$ for Student-t degrees of freedom. Compare fits on the same observations
and check that these counts match the parameters actually estimated.
