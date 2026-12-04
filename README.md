# twin-forget

**Verification-gated selective unlearning for industrial digital twins.**

A digital twin of a machine fleet that can be told *"forget everything you
learned from Supplier B"* — and that **refuses to deploy the result** unless
it can prove the knowledge is actually gone.

Deleting a supplier's rows from a database does not delete what a model
learned from them. This system stamps ownership onto every reading as it
arrives, resolves an erasure request to an exact target set by indexed lookup,
removes that influence without retraining, then *attacks* the result to check
the knowledge was erased rather than merely hidden. A deployment gate holds
the model out of service until it passes.

```bash
pip install -r requirements.txt
python -m experiments.run_all      # all experiments, one seed
./results_rie/run_seeds.sh         # the five-seed study with attack sensitivity
python -m experiments.figures      # FIG 3-7
python -m experiments.dashboard    # results/dashboard.html
```

---

## The fleet

460 engines assembled from three C-MAPSS subsets, so that different owners
supply **physically different equipment** rather than arbitrary slices of the
same population:

| Owner | Group | Sensitivity | Source | Assets | Physics |
|---|---|---|---|---|---|
| Supplier A | UG-11 | SD1 | FD001 | 100 | one regime, HPC degradation |
| Supplier B | UG-24 | **SD3** | FD003 | 100 | one regime, HPC + fan degradation |
| Supplier C | UG-31 | SD2 | FD002 | 130 | six regimes |
| Plant-owned | UG-40 | SD1 | FD002 | 130 | six regimes |

99,110 provenance-stamped knowledge objects, 43,000 training windows,
24 informative channels, 6 operating conditions.

This matters. An earlier version sliced FD001 by unit range and measured owner
separability at **0.38 against a 0.32 majority baseline** — the owners were
statistically indistinguishable, and no amount of unlearning could have
separated them. The physically grounded partition measures **0.53**. That
earlier partition is kept as `config/cmapss_entangled.yaml` and used as the
failure case in Experiment 8.

## Pipeline

```
sensors ─> ingestion ─> domain adapter ─> twin manager
                                              │
                                    knowledge manager  ← stamps owner,
                                              │           sensitivity, group
                                    knowledge repository
                                              │
                                       predictive model
                                              │
   erasure request ──────────────>  unlearning engine
                                              │
                                     verification engine  ← probes, relearning
                                              │             attack, MIA
                                      deployment gate ──── rejected? retry at
                                              │             higher strength
                                     compliance record
```

## Design decisions

**The RUL head predicts a distribution, not a number.** Mean and variance,
trained by Gaussian NLL. This gives a well-defined `log p(y | x)`, which is
what lets unlearning objectives written for language models — gradient
ascent, gradient difference, NPO, all expressed over log-probabilities —
transfer to regression with only a change of likelihood. A plain MSE head has
no log-probability and NPO would need reinventing.

**Trained with β-NLL** (Seitzer et al., ICLR 2022). Plain Gaussian NLL divides
squared error by predicted variance, so uncertain examples contribute almost
no gradient to the mean; the mean underfits while the variance absorbs the
error. Observed directly here: val RMSE improved 35 → 17 while val NLL sat at
its epoch-2 minimum. Weighting each example by a detached `var**0.5` fixes it.
Training only — verification and unlearning use the true likelihood.

**Provenance is declared at ingestion, never inferred.** Resolving an erasure
request is an indexed lookup (~8 ms for 100 assets / 24,720 readings), not a
similarity search over training data. This is the distinction from the closest
prior art.

**Acceptance thresholds are graded by sensitivity tier.** SD3 demands erasure
that survives an adversarial recovery attempt; SD1 accepts strong suppression.
A legal classification selecting a numerical standard.

**Held-out splits are by entity, never by window.** Windows from one engine
overlap heavily; a random window split would leak.

**Normalisation is within operating condition.** FD002 cycles each engine
through six regimes whose sensor levels differ by orders of magnitude; a
global z-score would bury the degradation signal.

## Layout

```
config/      cmapss.yaml, cmapss_entangled.yaml
adapters/    base.py, cmapss.py         only domain-specific code
twin/        knowledge.py               provenance store + resolution
models/      rul_lstm.py, train.py      Gaussian head + beta-NLL
unlearn/     methods.py, oracle.py      GA / GD / NPO + gold standard
verify/      metrics.py, attacks.py, separability.py
gate.py                                 acceptance controller
experiments/ run_all.py, figures.py, dashboard.py
```

## Adding a domain

One config file and one `DomainAdapter` subclass with four methods —
`load`, `windows`, `probe`, `owners`. Nothing in the twin, the knowledge
store, the unlearning engine, the verification engine or the gate changes.

## Results

Five seeds (42 to 46) on Apple MPS, about 7 minutes per seed including the attack-sensitivity sweep.
Mean ± standard deviation over seeds. Reproduce with:

```bash
./results_rie/run_seeds.sh                    # all five seeds -> results_rie/seed_*/
python -m experiments.run_all --seed 42 --out results_rie/seed_42 --budgets 20,40,60,100 --samples 4,8,16
```

Per-seed files: `results_rie/seed_*/run_all.json`, `log.txt` and the decision records. The single-seed outputs in
`results/` predate the corrected membership test and the blocking separability probe and are kept only for reference.

### Baseline

Validation RMSE on held-out engines 19.06 ± 0.56 cycles; fleet RMSE 17.21 ± 0.74, MAE 14.53 ± 0.74.

### High-sensitivity request: Supplier B, SD3

Oracle retrained without Supplier B: withdrawn-set RMSE 25.81 ± 1.71 against 15.98 ± 0.87
for the served model. The gate refused every candidate in every seed.

| Procedure | s | F | U | Trust | Recovery R | Excess Δ | Membership AUC | Accepted |
|---|---|---|---|---|---|---|---|---|
| Gradient ascent | 0.5 | 0.53 ± 0.15 | 0.81 ± 0.06 | 0.63 ± 0.10 | 0.88 ± 0.15 | 0.48 ± 0.31 | 0.51 ± 0.02 | 0/5 |
| Gradient ascent | 1.0 | 0.69 ± 0.24 | 0.77 ± 0.09 | 0.70 ± 0.13 | 0.89 ± 0.11 | 0.49 ± 0.26 | 0.50 ± 0.02 | 0/5 |
| Gradient ascent | 2.0 | 0.59 ± 0.26 | 0.80 ± 0.09 | 0.64 ± 0.18 | 0.91 ± 0.10 | 0.52 ± 0.27 | 0.51 ± 0.02 | 0/5 |
| Gradient difference | 0.5 | 0.20 ± 0.09 | 1.00 ± 0.00 | 0.33 ± 0.12 | 0.66 ± 0.53 | 0.26 ± 0.69 | 0.52 ± 0.02 | 0/5 |
| Gradient difference | 1.0 | 0.59 ± 0.25 | 0.99 ± 0.02 | 0.72 ± 0.17 | 0.92 ± 0.16 | 0.52 ± 0.34 | 0.51 ± 0.02 | 0/5 |
| Gradient difference | 2.0 | 0.99 ± 0.02 | 0.93 ± 0.12 | 0.96 ± 0.07 | 0.97 ± 0.03 | 0.58 ± 0.23 | 0.51 ± 0.01 | 0/5 |
| Bounded preference (NPO) | 0.5 | 0.20 ± 0.09 | 1.00 ± 0.00 | 0.32 ± 0.12 | 0.88 ± 0.31 | 0.48 ± 0.41 | 0.52 ± 0.02 | 0/5 |
| Bounded preference (NPO) | 1.0 | 0.56 ± 0.26 | 1.00 ± 0.00 | 0.69 ± 0.19 | 0.93 ± 0.10 | 0.54 ± 0.26 | 0.52 ± 0.02 | 0/5 |
| Bounded preference (NPO) | 2.0 | 0.94 ± 0.14 | 1.00 ± 0.00 | 0.96 ± 0.08 | 0.93 ± 0.08 | 0.54 ± 0.21 | 0.51 ± 0.02 | 0/5 |
| *Oracle* | | | | | *0.40 ± 0.23* | | *0.49 ± 0.01* | |

Gradient difference and bounded preference at strength 2.0 reached perfect or near-perfect forgetting, utility and trust,
yet a 60-step fine-tune on 8 withdrawn engines restored most of the withdrawn capability, far more than it restored to the
oracle. The oracle's own recovery varied between seeds (0.175 to 0.761),
so excess recovery is a noisy, budget-dependent measure.

### Routine request from a separable owner: Supplier A, SD1

| Procedure | s | F | U | Trust | Recovery R | Excess Δ | Membership AUC | Accepted |
|---|---|---|---|---|---|---|---|---|
| Gradient ascent | 0.5 | 1.00 ± 0.00 | 0.80 ± 0.06 | 0.89 ± 0.04 | 0.73 ± 0.29 | 0.50 ± 0.34 | 0.51 ± 0.01 | 1/5 |
| Gradient ascent | 1.0 | 1.00 ± 0.00 | 0.74 ± 0.03 | 0.85 ± 0.02 | 0.84 ± 0.21 | 0.61 ± 0.37 | 0.51 ± 0.01 | 0/5 |
| Gradient ascent | 2.0 | 1.00 ± 0.00 | 0.75 ± 0.04 | 0.86 ± 0.03 | 0.84 ± 0.22 | 0.60 ± 0.33 | 0.51 ± 0.01 | 0/5 |
| Gradient difference | 0.5 | 0.89 ± 0.16 | 0.96 ± 0.02 | 0.92 ± 0.09 | 0.55 ± 0.60 | 0.32 ± 0.49 | 0.51 ± 0.01 | 4/5 |
| Gradient difference | 1.0 | 1.00 ± 0.00 | 0.88 ± 0.05 | 0.94 ± 0.03 | 0.85 ± 0.22 | 0.61 ± 0.35 | 0.51 ± 0.01 | 2/5 |
| Gradient difference | 2.0 | 1.00 ± 0.00 | 0.74 ± 0.06 | 0.85 ± 0.04 | 0.92 ± 0.17 | 0.68 ± 0.41 | 0.51 ± 0.02 | 0/5 |
| Bounded preference (NPO) | 0.5 | 0.88 ± 0.17 | 0.98 ± 0.02 | 0.92 ± 0.10 | 0.45 ± 0.61 | 0.21 ± 0.33 | 0.52 ± 0.01 | 4/5 |
| Bounded preference (NPO) | 1.0 | 1.00 ± 0.00 | 0.96 ± 0.03 | 0.98 ± 0.01 | 0.79 ± 0.41 | 0.55 ± 0.43 | 0.51 ± 0.01 | 4/5 |
| Bounded preference (NPO) | 2.0 | 1.00 ± 0.00 | 0.86 ± 0.10 | 0.92 ± 0.06 | 0.93 ± 0.14 | 0.69 ± 0.38 | 0.51 ± 0.02 | 1/5 |
| *Oracle* | | | | | *0.24 ± 0.47* | | *0.51 ± 0.01* | |

### Non-separable owner: plant-owned holding, SD1

Separability 0.017, below the 0.15 threshold, so the request is refused before any edit.
Diagnostic candidates (never released) showed why: bounded preference at strength 1.0 raised the plant-owned RMSE by
2.69 ± 1.08 cycles and Supplier C's, a retained owner with the same physics, by
2.35 ± 0.89 cycles.

### Cost of a verified request (Supplier B)

| Stage | Seconds |
|---|---|
| Scope resolution | 6.5 ms |
| Selected candidate update | 3.9 ± 0.2 |
| All nine candidate updates | 17.9 ± 0.9 |
| Recovery attacks (incl. oracle) | 7.7 ± 0.5 |
| Membership tests (incl. oracle) | 0.60 ± 0.03 |
| Oracle training | 45.9 ± 4.5 |
| **Total verified request** | **72.2 ± 5.0** |
| Served-model downtime | 0 |

The selected update is about 12 times quicker than oracle retraining, but the complete verified request
costs more wall-clock time than one retraining. The benefit is that the served model never leaves service and a
candidate whose withdrawn capability the attack can recover is not promoted.

### Separability boundary

| Partition | Separability | Policy |
|---|---|---|
| Supplier B (FD003, distinct fault mode) | 0.529 | proceed |
| Supplier A (FD001) | 0.468 | proceed |
| Plant-owned (same FD002 physics as Supplier C) | 0.017 | refuse, route to retraining |
| Arbitrary unit ranges of FD001 | 0.000 | refuse, route to retraining |
