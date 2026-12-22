# CMPS458: Reinforcement Learning — Assignment 4 Report
**Policy Gradient & Actor-Critic (PPO, Discrete SAC, A2C)**

**Team Members:**
* **Belal Mohamed** — ID: `1220042`
* **Mohamed Magdy** — ID: `1220021`

---

## Outcome Summary

We implemented **PPO-Clipped**, **Discrete SAC**, and **A2C (bonus)** in PyTorch and tuned each model over a grid of discount factors $\gamma \in \{0.5, 0.7, 0.9\}$ and learning rates $\text{lr} \in \{10^{-3}, 10^{-4}, 10^{-5}\}$ across `CartPole-v1`, `Acrobot-v1`, and `MountainCar-v0`. The best model for each `(environment, algorithm)` was evaluated over **100 test episodes** and recorded using `RecordVideo` (saved in `videos/`).

| Environment | Model | Best $(\gamma, \text{lr})$ | Train Time (s) | 100-Test Duration (Mean ± Std) | Goal |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`CartPole-v1`** | **PPO** | `(0.9, 1e-3)` | `65.3` | **`500.0 ± 0.0`** | Higher = better (max 500) |
| | **SAC** | `(0.9, 1e-3)` | `152.5` | `264.6 ± 48.5` | |
| | **A2C** | `(0.7, 1e-3)` | `55.2` | `184.2 ± 18.0` | |
| **`Acrobot-v1`** | **A2C** | `(0.5, 1e-3)` | `97.1` | **`83.3 ± 13.3`** | Lower = better (max 500) |
| | **PPO** | `(0.9, 1e-4)` | `155.5` | **`85.0 ± 23.0`** | |
| | **SAC** | `(0.5, 1e-3)` | `488.7` | `500.0 ± 0.0` | |
| **`MountainCar-v0`** | **A2C** | `(0.5, 1e-3)`* | `94.0` | `200.0 ± 0.0` | Lower = better (max 200) |
| | **PPO** | `(0.5, 1e-3)`* | `144.9` | `200.0 ± 0.0` | |
| | **SAC** | `(0.5, 1e-3)`* | `205.4` | `200.0 ± 0.0` | |

*\*All 9 configs on `MountainCar-v0` tied at `-200.0` return (200-step timeout).*

![Training Time Comparison](charts/training_time_comparison.png)

---

## Question 1: Per-Environment Analysis

### 1. CartPole-v1

![CartPole Training Curves](charts/CartPole-v1_training_curves.png)
![CartPole Hyperparameter Heatmap](charts/CartPole-v1_hyperparam_heatmap.png)
![CartPole 100-Episode Test Stability](charts/CartPole-v1_test_stability.png)

* **1.1 Training Time & Performance:**
  * **Training time:** `A2C (55.2s) < PPO (65.3s) < SAC (152.5s)`. SAC is slowest because it samples from a replay buffer and updates twin Q-networks plus target networks.
  * **Performance:** **PPO** solved the environment cleanly (`500.0` steps, early-stopping in 159 episodes), outperforming **SAC** (`264.6` steps) and **A2C** (`184.2` steps).
* **1.2 Stability:**
  * **PPO** is completely stable (`500.0 ± 0.0` across all 100 test episodes).
  * **A2C** has moderate variance (`184.2 ± 18.0`), while **SAC** has the widest spread (`264.6 ± 48.5`).
* **1.3 Suitability of Policy Gradient:**
  * **Very well-suited.** `CartPole-v1` gives a dense `+1` reward at every step, providing a clear advantage signal that lets PPO converge quickly and smoothly.

---

### 2. Acrobot-v1

![Acrobot Training Curves](charts/Acrobot-v1_training_curves.png)
![Acrobot Hyperparameter Heatmap](charts/Acrobot-v1_hyperparam_heatmap.png)
![Acrobot 100-Episode Test Stability](charts/Acrobot-v1_test_stability.png)

* **1.1 Training Time & Performance:**
  * **Training time:** `A2C (97.1s) < PPO (155.5s) < SAC (488.7s)`.
  * **Performance:** Both **A2C** (`83.3` steps) and **PPO** (`85.0` steps) solved `Acrobot-v1` well below the 100-step benchmark. **SAC** failed to solve it in deterministic testing (`500.0` steps), only reaching `-361.8` during training.
* **1.2 Stability:**
  * **A2C** (`83.3 ± 13.3`) and **PPO** (`85.0 ± 23.0`) are both stable, with A2C showing slightly tighter spread and fewer outliers.
  * **SAC** stayed at `500.0 ± 0.0` (consistent timeout).
* **1.3 Suitability of Policy Gradient:**
  * **Well-suited.** On-policy Actor-Critic methods (PPO and A2C) learned the swing-up momentum control reliably and fast.

---

### 3. MountainCar-v0

![MountainCar Training Curves](charts/MountainCar-v0_training_curves.png)
![MountainCar Hyperparameter Heatmap](charts/MountainCar-v0_hyperparam_heatmap.png)
![MountainCar 100-Episode Test Stability](charts/MountainCar-v0_test_stability.png)

* **1.1 Training Time & Performance:**
  * **Training time:** `A2C (94.0s) < PPO (144.9s) < SAC (205.4s)`.
  * **Performance:** All three models failed to reach the flag within the 200-step limit (`200.0` steps, `-200.0` return across all configs).
* **1.2 Stability:**
  * All three show `200.0 ± 0.0` because every test episode timed out at 200 steps.
* **1.3 Suitability of Policy Gradient:**
  * **Poorly suited under raw sparse rewards.** Because every step returns `-1` until the flag is reached, trajectories that never hit the flag have identical returns (`-200`), giving zero advantage signal to update the policy. Solving it with Policy Gradient requires reward shaping, higher $\gamma$ (e.g., `0.99`), or explicit exploration bonuses.

---

## Question 2: Comparison to DDQN (Assignment 3)

* **Stability & Performance (`CartPole-v1` & `Acrobot-v1`):** **PPO** achieved higher stability (`500.0 ± 0.0` on CartPole, `85.0 ± 23.0` on Acrobot) than value-based DQN/DDQN, because optimizing the policy directly with clipping avoids Q-value maximization bias and sudden performance drops.
* **Sparse Rewards (`MountainCar-v0`):** In Assignment 3, off-policy value-based methods with $\epsilon$-greedy exploration and a replay buffer had a better chance of discovering and reusing rare goal transitions on `MountainCar-v0`, whereas Policy Gradient failed completely under raw rewards and $\gamma \le 0.9$.
* **Training Speed:** On-policy **A2C** and **PPO** trained faster per episode than off-policy replay-buffer methods (**SAC** and **DDQN**).

---

## Question 3: Hyperparameter Tuning vs. Assignment 3

* **Discount Factor ($\gamma$):** Higher $\gamma$ (`0.9`) generally performed best (PPO on `CartPole-v1` and `Acrobot-v1`, SAC on `CartPole-v1`), which matches DDQN's preference for high $\gamma$ to capture long-horizon returns. Lower $\gamma$ (`0.5`) was too short-sighted in most runs, though A2C worked well with `0.5`/`0.7` due to lower variance in shorter returns.
* **Learning Rate ($\text{lr}$):**
  * `1e-5` failed across all models and environments (too slow to converge).
  * `1e-3` was the best learning rate in almost every environment/model (with `1e-4` winning for PPO on `Acrobot-v1`).
  * **Difference from DDQN:** DDQN typically requires a smaller learning rate (around `1e-4`) to keep bootstrapped Q-targets stable, whereas PPO's clipped objective safely tolerates `1e-3`.
