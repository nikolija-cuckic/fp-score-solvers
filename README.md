# Deep ensemble UQ for score-based Fokker-Planck solvers

This repository compares three score-based solvers for the Fokker-Planck equation and checks whether a deep ensemble gives a useful estimate of their error.

The benchmark is the anisotropic Ornstein-Uhlenbeck process

```
dx_t = -x_t / 2 dt + Sigma^{1/2} dW_t,  p_0 = N(0, I_d)
```

from Hu et al. (2024). Its solution is Gaussian and known in closed form, so the learned score can be compared with the exact one in any dimension.

## Methods

- **SM**: conditional score matching. Regresses onto the score of the transition kernel, needs no derivatives of the network.
- **SSM**: sliced score matching (Song et al., 2020). Needs only samples from p_t and one derivative of the network.
- **Score-PINN** (Hu et al., 2024): minimises the residual of the PDE for the score. Needs second derivatives of the network.

All three use the same network, by default with the hard constraint `s(x, t) = NN(x, t) * t - x`, which satisfies the initial condition `s(x, 0) = -x` exactly.

For uncertainty, each method is trained as a deep ensemble of M networks from different random initialisations. The epistemic variance (disagreement between members) needs no ground truth, so the question is whether it follows the true score error, which here can be computed exactly.

## Metrics

- Relative L2 error of the ensemble mean against the exact score
- Epistemic variance of the ensemble
- Spearman and Pearson correlation between variance and error
- KL divergence and W2 distance between the Gaussian implied by the learned score and the true marginal

## Results

Ensembles of M = 5 networks with the hard constraint, averaged over evaluation times t in [0.05, 1]:

| d | SM rel. L2 | SSM rel. L2 | Score-PINN rel. L2 |
|---|---|---|---|
| 10 | 4.2e-3 | 4.7e-3 | 1.3e-4 |
| 50 | 5.8e-3 | 7.6e-3 | 1.8e-4 |
| 100 | 7.4e-3 | 9.9e-3 | 2.6e-4 |
| 200 | 9.2e-3 | 1.3e-2 | 5.1e-4 |
| 1000 | 1.9e-2 | 2.0e-2 | 1.1e-2 |

Score-PINN is the most accurate method, but it is also the slowest, about 4 to 5 times fewer training steps per second than SM.

All evaluation results are in [results/all_results.json](results/all_results.json) and [results/evaluations](results/evaluations), the per run figures are in [results/figures](results/figures), and the figures for the paper and the poster are shown in [plots.ipynb](plots.ipynb). Figure labels are in Serbian.

![Score error against dimension](results/figures/error_vs_dimension_hc.png)

## Repository structure

| File | Content |
|---|---|
| `config.py` | All settings and the command line interface |
| `problem.py` | OU process: exact solution, scores and sampling |
| `models.py` | Score network |
| `losses.py` | SM, SSM and Score-PINN losses |
| `train.py` | Training loop with early stopping |
| `validation.py` | Fixed validation set for early stopping |
| `ensemble.py` | Training and loading of a deep ensemble |
| `metrics.py` | Score error, epistemic variance, KL and W2 |
| `evaluate.py` | Evaluation of a trained ensemble |
| `plot.py` | Figures |
| `run_experiment.py` | Shared runner used by the scripts in `experiments/` |
| `smoke_test.py` | Correctness checks against the analytical solution |
| `uq-fp.ipynb` | Running the whole study on Kaggle with two GPUs |
| `plots.ipynb` | Figures and tables for the paper and the poster |

## Usage

```
pip install -r requirements.txt
```

Run the correctness checks first:

```
python smoke_test.py --no-train
python smoke_test.py --device cuda:0
```

Train and evaluate one ensemble:

```
python -m experiments.run_sm --d 50 --n-ensemble 5 --device cuda:0
python -m experiments.run_ssm --d 50 --n-ensemble 5 --device cuda:0
python -m experiments.run_scorepinn --d 50 --n-ensemble 5 --device cuda:1
```

Every field of `Config` in `config.py` can be set from the command line, for example `--hidden-dim 512` or `--no-hard-constraint`. Add `--pilot` to only estimate the training time. Each run is saved in `results/checkpoints/<method>_d<d>_<hc|nohc>_M<M>/`.

Rebuild the cross run figures from the saved evaluations:

```
python plot.py
```

## References

- Z. Hu, Z. Zhang, G. E. Karniadakis, K. Kawaguchi. Score-based physics-informed neural networks for high-dimensional Fokker-Planck equations. SIAM Journal on Scientific Computing 46 (2024).
- Y. Song, S. Garg, J. Shi, S. Ermon. Sliced score matching: a scalable approach to density and score estimation. UAI 2020.
- B. Lakshminarayanan, A. Pritzel, C. Blundell. Simple and scalable predictive uncertainty estimation using deep ensembles. NeurIPS 2017.
