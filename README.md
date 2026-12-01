<p align="center">
  <img src="assets/social-preview.png" alt="chemRL: crystallization process design by proximal policy optimization" width="100%">
</p>

# chemRL

**Crystallization process design by proximal policy optimization.**

chemRL trains a deep reinforcement learning agent to design the temperature protocol of an unseeded **batch cooling crystallization of paracetamol in ethanol**. The agent sees the particle size distribution, the temperature and the elapsed time. At each step it chooses how much to heat or cool, and it learns which protocols grow large crystals without giving up yield.

In simulation, the learned protocol produces particles with an average size of **623 µm** at **96 %** of the maximum yield within **12 h**. That is about **60 % larger** than a linear cooling profile designed by a human.

---

## What the agent learns

The learned policy does not use the textbook linear cooling ramp. It finds a three-phase strategy:

| Phase | What the agent does | Why it works |
| --- | --- | --- |
| **1 · Ignite** | Cools quickly to about 10 °C | Drives supersaturation to ~1.6 to set off one burst of primary nucleation |
| **2 · Reheat** | Heats back up to ~28 °C | Stops further nucleation, so the solute is shared among fewer crystals |
| **3 · Grow** | Cools slowly along the solubility curve (S ≈ 1) until the end of the batch | Keeps the particles growing while holding back secondary nucleation |

### Results compared with the benchmark designs

| Design approach | Particles µ₀ | Avg. size d̄ (µm) | Yield m (kg/kg) |
| --- | ---: | ---: | ---: |
| Naive: cool straight to minimum (precipitation) | 1.3 × 10⁶ | 350 | 0.100 |
| Human-level: linear ramp, then plateau | 1.1 × 10⁶ | 392 | 0.096 |
| **PPO agent (this work)** | **3.2 × 10⁵** | **623** | **0.096** |

The agent forms about 3.4× fewer nuclei than the human-level design. Each crystal therefore gets more solute and grows larger.

---

## How it works

```
        ┌──────────────────┐   action: heating / cooling H ∈ [−1, 1] °C/min   ┌───────────────────────────┐
        │    PPO agent     │ ───────────────────────────────────────────────▶ │   Crystallizer simulation │
        │  actor + critic  │                                                  │  population balance + ODE │
        │      (MLPs)      │ ◀─────────────────────────────────────────────── │  paracetamol in ethanol   │
        └──────────────────┘   state: n(d), T, t        reward: particle size └───────────────────────────┘
```

### The environment: a Markov decision process

- **State:** 402 dimensions in total: the number density *n* in 400 size bins (5 µm each, from 0 to 2000 µm), plus the temperature *T* and the time *t*.
- **Action:** the heating or cooling rate *H*. The policy samples it from a continuous Bernoulli distribution on [0, 1] and rescales it to [−1, 1] °C/min.
- **Dynamics:** a population balance equation with primary and secondary nucleation, growth and dissolution kinetics, from [Kim et al., 2023](https://doi.org/10.1021/acs.iecr.2c03465). It is discretized with a finite-volume scheme and integrated with `scipy.integrate.odeint`.
- **Episode:** 1440 steps of Δt = 0.5 min, which is 12 h. Every episode starts at 60 °C with c₀ = 0.25 kg/kg and no crystals.
- **Reward:**
  - Before crystals appear, cooling is rewarded.
  - After that, the agent earns a base reward plus terms for the average particle size and its growth, and a small bonus for cooling.
  - Leaving the 10–70 °C window is penalized. Going more than 10 °C beyond it ends the episode.

### The algorithm: proximal policy optimization

The training loop in `main.py` is a from-scratch PPO implementation in PyTorch. It includes:

- clipped surrogate objective with entropy regularization
- generalized advantage estimation (γ = 0.99, λ = 0.9)
- clipped value-function loss for the critic
- early stopping of policy updates when the KL divergence passes a threshold
- gradient-norm clipping and exponential learning-rate decay

---

## Repository structure

| File | Contents |
| --- | --- |
| `main.py` | `train()`: the PPO training loop and all hyperparameters |
| `environment.py` | `BatchCoolingCrystallization`: solubility curve, kinetics, population-balance dynamics, reward function |
| `agent.py` | `Actor` (continuous Bernoulli policy), `Critic` (value network), `Operator` (wraps both around the environment) |
| `buffer.py` | Trajectory buffer with discounted returns and GAE advantages |
| `plotter.py` | Evaluates the current policy (50 rollouts) and saves trajectory and particle size distribution plots |
| `helper.py` | Weight initialization and an optional online observation standardizer |

---

## Getting started

### Requirements

- Python 3.9+
- [PyTorch](https://pytorch.org/) (developed with v2.1.0)
- NumPy, SciPy, Matplotlib

```bash
git clone https://github.com/gtancev/chemRL.git
cd chemRL
pip install torch numpy scipy matplotlib
```

### Train an agent

```bash
python main.py
```

The defaults reproduce the setup from the paper: 5000 epochs of 5000 transitions each. Training runs on the CPU and takes a long time. For a quick test, call `train()` with smaller values:

```python
from main import train

agent = train(n_epochs=200, steps_per_epoch=2000, snapshot=50)
```

### Outputs

Each run writes to `runs/<timestamp>/`:

| File | Contents |
| --- | --- |
| `exp_settings.pkl`, `env_settings.pkl` | The hyperparameters and environment settings used |
| `epoch_<N>.png` | Average trajectory every `snapshot` epochs: yield, size, concentration, supersaturation, temperature, action |
| `psd_epoch_<N>.png` | Particle size distribution at the end of the batch |
| `trajectory_epoch_<N>.npy` | The averaged trajectory as raw data |
| `summary.pkl` | Learning curves: return, actor and critic loss, KL divergence |

### Key hyperparameters

| Parameter | Value |
| --- | --- |
| Learning rate (actor / critic) | 3 × 10⁻⁴, decay 0.9995 per epoch |
| Gradient steps per epoch | 10 |
| Clipping ε (actor / critic) | 0.2 / 20 |
| Entropy coefficient α | 1 × 10⁻⁵ |
| KL threshold | 3 × 10⁻³ |
| Discount γ / trace decay λ | 0.99 / 0.9 |
| Adam β₁, β₂ | 0.9, 0.9 |
| Max. gradient norm | 0.5 |

All of these are keyword arguments of `train()`. The network sizes and activations are set in `Operator` (`agent.py`), and the process conditions in `BatchCoolingCrystallization` (`environment.py`).

---

## Limitations and outlook

- **Simulation only.** The results come from a numerical model. How the policy performs on a real crystallizer is still untested.
- **Shaped reward.** The reward was designed by hand and does not reward finishing early. Natural extensions are a time penalty, a target particle size, or a narrower size distribution.
- **Safe exploration.** The final policy stays within the temperature limits, but violations occur during training. Running on real equipment would need model-based or safe-exploration RL.

---

## Citation

If you use this code, please cite:

```bibtex
@article{tancev_crystallization_ppo,
  author  = {Tancev, Georgi},
  title   = {Crystallization Process Design by Proximal Policy Optimization},
  journal = {IEEE Transactions on Artificial Intelligence},
  note    = {Manuscript}
}
```

## Acknowledgments

The crystallization kinetics and parameters come from Kim, Kawajiri, Rousseau & Grover, *Ind. Eng. Chem. Res.* 62, 2866–2881 (2023). Thanks to Max Eggersdorfer for his input.
