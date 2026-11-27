# Evaluating No-Arbitrage Violations in Unconstrained Neural-Network Option Pricing

A small, reproducible baseline experiment. An unconstrained neural network is fitted to
synthetic Black–Scholes call prices. Its predictions are then checked against three
arbitrage-related shape conditions: monotonicity in strike, convexity in strike and calendar
consistency in maturity.

> **Scope.** This is a controlled synthetic-data experiment. It is **not** a market-data study,
> **not** a trading strategy and **not** a complete no-arbitrage pricing model. It covers one
> network, one random seed and one parameter set.

## Motivation and research question

Neural networks are often used as fast surrogates for option pricers and implied-volatility
surfaces. A low average pricing error does not guarantee that the fitted surface is
arbitrage-free, because no-arbitrage conditions constrain the *shape* of the price function,
not its pointwise accuracy. Two common ways to address this are shape-constrained
architectures (Dugas et al., 2009) and soft arbitrage penalties in the loss (Ackerer et al.,
2020). This experiment provides the unconstrained baseline that such methods are compared
against.

**Question.** Can an unconstrained neural network achieve low pricing error on synthetic
Black–Scholes call prices while violating monotonicity or convexity across strikes, or calendar
consistency across maturities?

## Mathematical setup

European call price under Black–Scholes–Merton:

$$
C(K,T) = S e^{-qT} N(d_1) - K e^{-rT} N(d_2),\qquad
d_1 = \frac{\ln(S/K) + (r - q + \tfrac12\sigma^2)T}{\sigma\sqrt{T}},\quad d_2 = d_1 - \sigma\sqrt{T}.
$$

Assumptions: geometric Brownian motion with constant volatility under the risk-neutral measure,
constant rate and dividend yield, frictionless continuous trading, and exercise only at maturity.

| Parameter | Value |
|---|---|
| Spot S | 100 |
| Risk-free rate r | 0.03 |
| Dividend yield q | 0 |
| Volatility σ | 0.20 |
| Training maturities T | 0.25, 0.6875, 1.125, 1.5625, 2.0 years |
| Training strikes | 32 equally spaced in [60, 140] per maturity → **160 observations** |
| Test set | 3,000 points, K ~ U(60, 140), T ~ U(0.25, 2.0), NumPy `default_rng(2026)` |

All prices come from the analytical formula ([src/black_scholes.py](src/black_scholes.py)).

## Model and training

| Setting | Value |
|---|---|
| Inputs | (strike, maturity), z-scored with training mean/std |
| Architecture | 2 → 64 → 64 → 1, tanh activations, linear output |
| Output | call price, z-scored with training mean/std (inverted for evaluation) |
| Constraints / penalties | **none** (no monotonicity, convexity, calendar constraints or arbitrage regularisation) |
| Loss | MSE on standardised prices |
| Optimiser | Adam, learning rate 1e-3, full batch (all 160 points) |
| Epochs | 20,000 (all are run, with no early stopping) |
| Model evaluated (primary) | **lowest-training-loss checkpoint** (see below) |
| Seeds | PyTorch / Python / NumPy global seed **42**, test-set seed **2026** |
| Precision / device | float64, CPU, single thread, `torch.use_deterministic_algorithms(True)` |

### Checkpoint selection

The primary model is the set of weights with the **lowest full-batch training MSE** across all
20,000 epochs. Ties go to the earliest epoch. A snapshot of the weights is stored each time the
training loss reaches a new minimum. Selection uses **training loss only**: the 3,000-point test
set is used only after selection, for evaluation. Row *e* of `results/training_loss.csv` is the
MSE of the weights at the start of epoch *e*, before that epoch's Adam update, so the selected
epoch is `argmin(training_loss) + 1`.

For this run the rule selects **epoch 19,966** (standardised training MSE 1.953e-7). The weights
after the final (20,000th) update are kept as a **sensitivity analysis** and are reported
separately.

**Why the rule changed.** In the first version of this project, the primary model was the
final-epoch weights. Adam shows repeated short-lived loss spikes in this run (see the loss plot),
and the last epochs fall inside one of them. The lowest-loss rule was adopted **after** I saw
those first results. It is a revision, not a rule fixed before any results existed. Its
selection criterion does not depend on test data or on the shape checks.

Two runs on the same machine gave identical `experiment_metrics.json` (apart from wall-clock
time).

## Shape conditions checked

These checks use **network predictions** on a dense grid of 801 equally spaced strikes in
[60, 140] (ΔK = 0.1) at each of the 5 training maturities. The tolerance is ε = 1e-8 price
units.

| Condition | Discrete check | Violation if | Comparisons |
|---|---|---|---|
| Monotonicity in K | C(K<sub>i+1</sub>,T) − C(K<sub>i</sub>,T) ≤ 0 | difference > ε | 5 × 800 = 4,000 |
| Convexity in K | C(K<sub>i+1</sub>,T) − 2C(K<sub>i</sub>,T) + C(K<sub>i−1</sub>,T) ≥ 0 | second difference < −ε | 5 × 799 = 3,995 |
| Calendar consistency | C(K,T<sub>j+1</sub>) − C(K,T<sub>j</sub>) ≥ 0 (valid since q = 0, r ≥ 0) | difference < −ε | 4 × 801 = 3,204 |

As a sanity check, the same three checks applied to the *exact* Black–Scholes prices on the
same grid give 0 violations each.

## Results (actual output of `python -m src.experiment`)

### Primary results: selected checkpoint (epoch 19,966)

| Metric | Value |
|---|---|
| Training RMSE (160 points) | 0.005736 |
| Test RMSE (3,000 points) | 0.05912 |
| Test MAE | 0.03454 |
| Test max absolute error | 0.3014 |
| Mean exact test price | 14.1285 |
| Test relative RMSE (RMSE / mean price) | **0.418 %** |
| Training MSE at the selected checkpoint (standardised) | 1.953e-7 |

This measures interpolation and generalisation *within* the chosen synthetic parameter range.
It does not validate the model on market data. Test RMSE is about 10× training RMSE, because
the test points lie between the five training maturities and the 32 training strikes.

| Condition (ε = 1e-8) | Violations | Comparisons | Rate | Worst violation |
|---|---|---|---|---|
| Strike monotonicity | **69** | 4,000 | 1.725 % | 4.58e-4 |
| Strike convexity | **169** | 3,995 | 4.230 % | 2.24e-4 |
| Calendar consistency (5 specified maturities only) | **0** | 3,204 | 0.000 % | — |

On the same grid, the exact Black–Scholes prices give 0 violations for all three checks.

**Tolerance sensitivity** (selected checkpoint; violation counts):

| ε | 0 | 1e-8 | 1e-6 | 1e-4 | 1e-3 |
|---|---|---|---|---|---|
| Monotonicity | 69 | 69 | 68 | 59 | 0 |
| Convexity | 170 | 169 | 162 | 27 | 0 |
| Calendar | 0 | 0 | 0 | 0 | 0 |

### Where the violations occur and how large they are

All values are network predictions on the 801-strike grid (ΔK = 0.1). Per-segment details are
in `experiment_metrics.json → selected_checkpoint.violation_locations`.

- **Monotonicity (69):** all at T = 0.25, for consecutive strikes from 133.1 to 139.9. This is
  the deep out-of-the-money tail of the shortest maturity. There the exact price is almost flat:
  it falls from 0.0094 at K = 133 to 0.0016 at K = 140. The network's price instead rises from
  −0.0010 to 0.0180. The largest single increase is 4.6e-4 per 0.1 strike step.
- **Convexity (169):** concentrated at the lowest strikes of every maturity, starting at K = 60.1:

  | Maturity | Strikes | Count | Most negative 2nd difference |
  |---|---|---|---|
  | 0.25 | 60.1–64.3 | 43 | −2.24e-4 |
  | 0.25 | 71.7–76.3 | 47 | −6.5e-6 |
  | 0.6875 | 60.1–62.6 | 26 | −1.38e-4 |
  | 1.125 | 60.1–61.7 | 17 | −7.0e-5 |
  | 1.5625 | 60.1–61.4 | 14 | −6.2e-5 |
  | 2.0 | 60.1–62.2 | 22 | −1.08e-4 |

  These are deep in-the-money regions. There the exact second difference is tiny and positive
  (between 1.4e-9 and 3.8e-5 at K = 60.1, depending on maturity), so small approximation
  errors flip its sign.
- **Calendar (0):** at every strike, the smallest predicted difference between adjacent
  maturities is +0.187, far larger than the network's pricing error. This was checked
  **only between adjacent pairs of the five specified maturities** (0.25, 0.6875, 1.125,
  1.5625, 2.0). Maturities between them were not evaluated. **No claim of calendar consistency
  is made for the continuous maturity range.**
- **Supplementary observation (outside the three required checks):** the selected checkpoint
  predicts slightly negative call prices at 27 of the 4,005 grid points: T = 0.25, K from 131.9
  to 134.5, lowest value −0.00101. This breaks the lower bound C ≥ 0. The final-epoch model has
  no negative predictions; its minimum is +0.0040.

**Magnitude in context.** Every violation is at most 4.6e-4 price units per grid step. All
counts drop to zero at ε = 1e-3. The magnitudes come from a noise-free synthetic surface
evaluated on a fine grid. They are **not evidence of exploitable market arbitrage**: real quotes
have bid–ask spreads and transaction costs far larger than these values, and no real prices
are involved here. What the results do show is narrower. Low average pricing error did not
ensure the shape conditions, and the failures cluster in regions where the true price function
is nearly flat or nearly linear in strike.

### Sensitivity analysis: final-epoch model (not the primary result)

These are the weights after the 20,000th Adam update. Their training MSE is 1.161e-6
(standardised), about 6× the selected checkpoint's.

| Metric | Final epoch | Selected checkpoint |
|---|---|---|
| Training RMSE | 0.01399 | 0.005736 |
| Test RMSE | 0.06216 | 0.05912 |
| Test MAE | 0.03594 | 0.03454 |
| Test relative RMSE | 0.440 % | 0.418 % |
| Monotonicity violations | 70 / 4,000 (1.750 %) | 69 / 4,000 (1.725 %) |
| Convexity violations | 170 / 3,995 (4.255 %) | 169 / 3,995 (4.230 %) |
| Calendar violations | 0 / 3,204 | 0 / 3,204 |
| Negative prices on grid | 0 | 27 |

The final-epoch numbers match the first version of this project exactly. Switching to the
selected checkpoint lowers the pricing error slightly (test RMSE −4.9 %) and changes the
violation counts by one each. The qualitative findings do not depend on the choice of
checkpoint.

**Correction to the first version.** That README listed a "final training loss" of 3.84e-5.
That value was the MSE at the *start* of epoch 20,000, recorded mid-spike, not the MSE of the
evaluated final weights. The final weights' MSE is 1.161e-6. The JSON now records both values
under separate names.

### Figures

- [outputs/pricing_comparison.png](outputs/pricing_comparison.png): exact vs network prices and errors at T = 0.25, 1.125, 2.0.
- [outputs/training_loss.png](outputs/training_loss.png): training loss per epoch (log scale).
- [outputs/strike_violations.png](outputs/strike_violations.png): predicted prices, first and second strike differences, with violations marked.
- [outputs/calendar_violations.png](outputs/calendar_violations.png): prices across maturities and adjacent-maturity differences.

### Result files (all regenerated by the experiment command)

- `results/experiment_metrics.json`: `selected_checkpoint` (primary), `sensitivity_final_epoch`, training summary, exact-BS reference checks, environment and config.
- `results/config.json`: the full configuration, including the checkpoint-selection rule.
- `results/training_loss.csv`: training MSE for each of the 20,000 epochs.
- `results/strike_finite_differences.csv`: selected-checkpoint and exact prices, first and second strike differences on the 5 × 801 grid.
- `results/calendar_differences.csv`: selected-checkpoint adjacent-maturity differences at all 801 strikes.
- `results/model_state_dict.pt`: selected-checkpoint weights (primary).
- `results/model_state_dict_final_epoch.pt`: final-epoch weights (sensitivity analysis).

All figures show the selected checkpoint.

### Reproducibility check

I deleted `results/` and `outputs/` and ran the experiment twice from scratch. Both runs
selected epoch 19,966 and gave identical output:
- **Identical files:** every CSV, `config.json` and all four PNGs.
- **Identical metrics:** `experiment_metrics.json` matched apart from wall-clock time.
- **Identical weights:** both `.pt` files matched tensor by tensor.

## Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # 20 unit tests
python -m src.experiment     # trains (~6 s on CPU), writes results/ and outputs/
```

Tested with Python 3.9.6, NumPy 2.0.2, SciPy 1.13.1, PyTorch 2.8.0 and Matplotlib 3.9.4 on
macOS (arm64). Bit-for-bit identical numbers are guaranteed only for the same library versions
and hardware. Other platforms may differ slightly in floating point.

### Tests

- [tests/test_black_scholes.py](tests/test_black_scholes.py): a textbook value, put–call parity, no-arbitrage bounds, the T → 0, σ → 0, large-σ and extreme-strike limits, exact prices passing all shape checks on the experiment grid, and input validation.
- [tests/test_checkpoint.py](tests/test_checkpoint.py): the selected checkpoint is the earliest minimum of the training-loss history, the stored weights reproduce that loss, the snapshot is independent of later updates, and training is deterministic.
- [tests/test_metrics.py](tests/test_metrics.py): monotonicity, convexity and calendar violation counting on hand-built arrays (including the tolerance boundary), comparison counts of 4,000 / 3,995 / 3,204, and the regression metrics.

## Project structure

```
option-pricing-arbitrage-baseline/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── black_scholes.py   # analytical BS call price
│   ├── model.py           # MLP, standardiser, prediction wrapper
│   ├── metrics.py         # RMSE/MAE and shape-violation counting
│   ├── plots.py           # figures
│   └── experiment.py      # end-to-end pipeline (entry point)
├── tests/
├── results/               # generated metrics, CSVs, weights
└── outputs/               # generated figures
```

## Limitations

- **Synthetic data only.** Prices come from one Black–Scholes parameter set with no noise. Real
  option quotes have bid–ask spreads, stale quotes and volatility smiles.
- **One seed, one architecture, one optimiser setting.** The violation counts are not
  statistics over seeds or architectures. Other seeds may give different counts. No
  hyperparameters were tuned.
- **Discrete checks.** Violations are measured with finite differences on a 0.1-strike grid and
  only at the five specified maturities. Calendar consistency was evaluated only between
  adjacent pairs of those five maturities, not across the continuous maturity range. Other
  conditions (put–call parity, upper bounds) were not tested. The C ≥ 0 bound is reported only
  as a supplementary observation.
- **Small magnitudes.** The worst violation is below 5e-4 price units per grid step. The
  violations show that shape consistency is not guaranteed. They are not evidence of
  exploitable market arbitrage.
- **Checkpoint rule adopted after the first run.** The lowest-training-loss rule replaced
  final-epoch selection after the first results were seen. It uses training loss only, and
  the final-epoch results are reported alongside it. Both give the same qualitative conclusions.
- No constrained or penalised model is compared here. This repository is only the
  unconstrained baseline.

## References

- Chen, Y. and Wan, J. W. L. (2020). Deep neural network framework based on backward stochastic
  differential equations for pricing and hedging American options in high dimensions.
  *Quantitative Finance*, 21(1), 45–67 (published online 2020; issue dated 2021).
  doi:[10.1080/14697688.2020.1788219](https://doi.org/10.1080/14697688.2020.1788219).
  Preprint: [arXiv:1909.11532](https://arxiv.org/abs/1909.11532).
- Dugas, C., Bengio, Y., Bélisle, F., Nadeau, C. and Garcia, R. (2009). Incorporating
  functional knowledge in neural networks. *Journal of Machine Learning Research*, 10,
  1239–1262. [jmlr.org/papers/v10/dugas09a.html](https://www.jmlr.org/papers/v10/dugas09a.html).
- Ackerer, D., Tagasovska, N. and Vatter, T. (2020). Deep smoothing of the implied volatility
  surface. *Advances in Neural Information Processing Systems 33* (NeurIPS 2020).
  [arXiv:1906.05065](https://arxiv.org/abs/1906.05065).
