"""
models.py (v2 — Improved & Kaggle-Ready)
----------------------------------------
PyTorch implementations of A2C, PPO-Clipped, and Discrete SAC for CMPS458 Assignment 4.
Strictly aligned with:
  - Lecture 8 (08_Policy_Gradient_AC.pdf): Policy Gradient, Discrete Actor-Critic, A2C
  - Lecture 9 (09_Adv_Model_Free.pdf): Soft Actor-Critic (SAC) & PPO-Clipped
"""

from __future__ import annotations

import random
from collections import deque
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Use CUDA if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# Shared Building Blocks
# =============================================================================

class MLP(nn.Module):
    """2-hidden-layer MLP used by Actor and Critic networks."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Off-policy Replay Memory for Discrete SAC (Lecture 9, Slide 37 & 42)."""

    def __init__(self, capacity: int = 50_000):
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.append((state, action, reward, next_state, float(done)))

    def sample(self, batch_size: int, device: torch.device):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.tensor(np.array(states), dtype=torch.float32, device=device),
            torch.tensor(actions, dtype=torch.long, device=device).unsqueeze(1),
            torch.tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1),
            torch.tensor(np.array(next_states), dtype=torch.float32, device=device),
            torch.tensor(dones, dtype=torch.float32, device=device).unsqueeze(1),
        )

    def __len__(self) -> int:
        return len(self.buffer)


# =============================================================================
# 1. Advantage Actor-Critic (A2C) — Bonus Model (Lecture 8, Slides 37, 50–54)
# =============================================================================

class A2CAgent:
    """
    On-policy Advantage Actor-Critic (A2C) for discrete action spaces.
    - Actor:  State s -> Categorical policy pi(a|s) (Lec 8, Slide 54)
    - Critic: State s -> Value V(s) (Lec 8, Slide 53)
    - Advantage: A(s, a) = R_t - V(s_t) using n-step discounted returns (Lec 8, Slides 37 & 50)
    - Critic loss: 0.5 * (R_t - V(s_t))^2.mean()
    - Actor loss:  (-log_prob * normalized_advantage.detach()).mean() - entropy_coef * entropy
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.9,
        hidden_dim: int = 64,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        device: torch.device | None = None,
    ):
        self.device = device or get_device()
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm

        self.actor = MLP(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic = MLP(state_dim, 1, hidden_dim).to(self.device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> Tuple[int, float]:
        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits = self.actor(s)
            probs = F.softmax(logits, dim=-1)
            if deterministic:
                action = int(torch.argmax(probs, dim=-1).item())
                log_prob = float(torch.log(probs[0, action] + 1e-8).item())
            else:
                dist = Categorical(probs)
                a_tensor = dist.sample()
                action = int(a_tensor.item())
                log_prob = float(dist.log_prob(a_tensor).item())
        return action, log_prob

    def update(self, rollout: List[Tuple[np.ndarray, int, float, np.ndarray, bool]]) -> Dict[str, float]:
        """Update Actor and Critic on a freshly collected on-policy n-step rollout."""
        states, actions, rewards, next_states, dones = zip(*rollout)

        s = torch.tensor(np.array(states), dtype=torch.float32, device=self.device)
        a = torch.tensor(actions, dtype=torch.long, device=self.device)
        r = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        s_last = torch.tensor(np.array(next_states[-1]), dtype=torch.float32, device=self.device).unsqueeze(0)
        d = torch.tensor(dones, dtype=torch.float32, device=self.device)

        # Compute n-step discounted returns R_t (bootstrapping from V(s_last) if non-terminal)
        with torch.no_grad():
            next_val = 0.0 if dones[-1] else float(self.critic(s_last).item())
            returns = torch.zeros_like(r)
            R = next_val
            for t in reversed(range(len(r))):
                R = r[t] + self.gamma * (1.0 - d[t]) * R
                returns[t] = R

        values = self.critic(s).squeeze(-1)
        advantage = returns - values

        # Normalize advantage for stable actor updates
        adv_norm = advantage.detach()
        if len(adv_norm) > 1:
            adv_norm = (adv_norm - adv_norm.mean()) / (adv_norm.std() + 1e-8)

        logits = self.actor(s)
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(a)
        entropy = dist.entropy().mean()

        critic_loss = self.value_coef * advantage.pow(2).mean()
        actor_loss = -(log_probs * adv_norm).mean() - self.entropy_coef * entropy

        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
        self.actor_opt.step()

        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
        self.critic_opt.step()

        return {
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float(critic_loss.item()),
            "entropy": float(entropy.item()),
        }

    def save(self, path: str) -> None:
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])


# =============================================================================
# 2. Proximal Policy Optimization (PPO-Clipped) (Lecture 9, Slides 53–62)
# =============================================================================

class PPOAgent:
    """
    On-policy PPO-Clipped for discrete action spaces.
    - Policy ratio: r(theta) = pi_theta(a|s) / pi_old(a|s) (Lec 9, Slide 57)
    - Clipped objective: min(r(theta)*A, clip(r(theta), 1-eps, 1+eps)*A) (Lec 9, Slide 59)
    - Critic loss: MSE(V(s), R_hat) (Lec 9, Slide 61)
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.9,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        update_epochs: int = 10,
        minibatch_size: int = 64,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        hidden_dim: int = 64,
        max_grad_norm: float = 0.5,
        device: torch.device | None = None,
    ):
        self.device = device or get_device()
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.update_epochs = update_epochs
        self.minibatch_size = minibatch_size
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm

        self.actor = MLP(state_dim, action_dim, hidden_dim).to(self.device)
        self.critic = MLP(state_dim, 1, hidden_dim).to(self.device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> Tuple[int, float]:
        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits = self.actor(s)
            probs = F.softmax(logits, dim=-1)
            if deterministic:
                action = int(torch.argmax(probs, dim=-1).item())
                log_prob = float(torch.log(probs[0, action] + 1e-8).item())
            else:
                dist = Categorical(probs)
                a_tensor = dist.sample()
                action = int(a_tensor.item())
                log_prob = float(dist.log_prob(a_tensor).item())
        return action, log_prob

    def update(self, rollout: List[Tuple[np.ndarray, int, float, float, np.ndarray, bool]]) -> Dict[str, float]:
        """rollout entries: (state, action, old_log_prob, reward, next_state, done)"""
        states, actions, old_log_probs, rewards, next_states, dones = zip(*rollout)

        s = torch.tensor(np.array(states), dtype=torch.float32, device=self.device)
        a = torch.tensor(actions, dtype=torch.long, device=self.device)
        old_lp = torch.tensor(old_log_probs, dtype=torch.float32, device=self.device)
        r = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        s_next = torch.tensor(np.array(next_states), dtype=torch.float32, device=self.device)
        d = torch.tensor(dones, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            values = self.critic(s).squeeze(-1)
            next_values = self.critic(s_next).squeeze(-1)
            deltas = r + self.gamma * (1.0 - d) * next_values - values

            advantages = torch.zeros_like(r)
            gae = 0.0
            for t in reversed(range(len(r))):
                gae = deltas[t] + self.gamma * self.gae_lambda * (1.0 - d[t]) * gae
                advantages[t] = gae

            returns = advantages + values
            if len(advantages) > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        n = len(r)
        indices = np.arange(n)
        total_actor_loss, total_critic_loss, total_entropy = 0.0, 0.0, 0.0
        n_updates = 0

        for _ in range(self.update_epochs):
            np.random.shuffle(indices)
            for start in range(0, n, self.minibatch_size):
                mb_idx = indices[start : start + self.minibatch_size]
                mb_s = s[mb_idx]
                mb_a = a[mb_idx]
                mb_old_lp = old_lp[mb_idx]
                mb_adv = advantages[mb_idx]
                mb_ret = returns[mb_idx]

                logits = self.actor(mb_s)
                dist = Categorical(logits=logits)
                new_lp = dist.log_prob(mb_a)
                entropy = dist.entropy().mean()

                ratio = torch.exp(new_lp - mb_old_lp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_adv

                actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy

                v_pred = self.critic(mb_s).squeeze(-1)
                critic_loss = self.value_coef * F.mse_loss(v_pred, mb_ret)

                self.actor_opt.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_opt.step()

                self.critic_opt.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_opt.step()

                total_actor_loss += float(actor_loss.item())
                total_critic_loss += float(critic_loss.item())
                total_entropy += float(entropy.item())
                n_updates += 1

        return {
            "actor_loss": total_actor_loss / max(n_updates, 1),
            "critic_loss": total_critic_loss / max(n_updates, 1),
            "entropy": total_entropy / max(n_updates, 1),
        }

    def save(self, path: str) -> None:
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])


# =============================================================================
# 3. Discrete Soft Actor-Critic (SAC) (Lecture 9, Slides 34–44)
# =============================================================================

class DiscreteSACAgent:
    """
    Off-policy Discrete Soft Actor-Critic (SAC).
    Matches Lecture 9, Slides 38–44 (alternate version for discrete action spaces):
    - 3 main networks: 1 Actor pi(a|s) + Twin Critics Q1(s, a), Q2(s, a) (+ soft target critics)
    - Replay Buffer for off-policy sample efficiency
    - Entropy Regularization: Q = E[R + gamma * (min(Q1', Q2') - alpha * log pi)]
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-3,
        gamma: float = 0.9,
        tau: float = 0.005,
        buffer_size: int = 50_000,
        batch_size: int = 64,
        hidden_dim: int = 64,
        target_entropy_ratio: float = 0.35,
        device: torch.device | None = None,
    ):
        self.device = device or get_device()
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size

        self.actor = MLP(state_dim, action_dim, hidden_dim).to(self.device)
        self.q1 = MLP(state_dim, action_dim, hidden_dim).to(self.device)
        self.q2 = MLP(state_dim, action_dim, hidden_dim).to(self.device)

        self.q1_target = MLP(state_dim, action_dim, hidden_dim).to(self.device)
        self.q2_target = MLP(state_dim, action_dim, hidden_dim).to(self.device)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.q1_opt = torch.optim.Adam(self.q1.parameters(), lr=lr)
        self.q2_opt = torch.optim.Adam(self.q2.parameters(), lr=lr)

        self.target_entropy = -target_entropy_ratio * np.log(1.0 / action_dim)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

        self.replay_buffer = ReplayBuffer(capacity=buffer_size)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def select_action(self, state: np.ndarray, deterministic: bool = False) -> Tuple[int, float]:
        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits = self.actor(s)
            probs = F.softmax(logits, dim=-1)
            if deterministic:
                action = int(torch.argmax(probs, dim=-1).item())
                log_prob = float(torch.log(probs[0, action] + 1e-8).item())
            else:
                dist = Categorical(probs)
                a_tensor = dist.sample()
                action = int(a_tensor.item())
                log_prob = float(dist.log_prob(a_tensor).item())
        return action, log_prob

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.replay_buffer.push(state, action, reward, next_state, done)

    def update(self) -> Dict[str, float] | None:
        if len(self.replay_buffer) < self.batch_size:
            return None

        s, a, r, s_next, d = self.replay_buffer.sample(self.batch_size, self.device)
        alpha = self.alpha.detach()

        # 1. Update Twin Q-Critics (Lec 9, Slide 44)
        with torch.no_grad():
            next_logits = self.actor(s_next)
            next_probs = F.softmax(next_logits, dim=-1)
            next_log_probs = F.log_softmax(next_logits, dim=-1)

            q1_next = self.q1_target(s_next)
            q2_next = self.q2_target(s_next)
            min_q_next = torch.min(q1_next, q2_next)

            v_next = (next_probs * (min_q_next - alpha * next_log_probs)).sum(dim=-1, keepdim=True)
            q_target = r + self.gamma * (1.0 - d) * v_next

        q1_val = self.q1(s).gather(1, a)
        q2_val = self.q2(s).gather(1, a)

        q1_loss = F.mse_loss(q1_val, q_target)
        q2_loss = F.mse_loss(q2_val, q_target)

        self.q1_opt.zero_grad()
        q1_loss.backward()
        self.q1_opt.step()

        self.q2_opt.zero_grad()
        q2_loss.backward()
        self.q2_opt.step()

        # 2. Update Actor (Lec 9, Slide 44)
        logits = self.actor(s)
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)

        with torch.no_grad():
            min_q = torch.min(self.q1(s), self.q2(s))

        actor_loss = (probs * (alpha * log_probs - min_q)).sum(dim=-1).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # 3. Update Entropy Temperature alpha
        entropy = -(probs * log_probs).sum(dim=-1).detach()
        alpha_loss = (self.log_alpha * (entropy - self.target_entropy)).mean()

        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # 4. Soft-update Target Critics
        with torch.no_grad():
            for p, tp in zip(self.q1.parameters(), self.q1_target.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
            for p, tp in zip(self.q2.parameters(), self.q2_target.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

        return {
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float(0.5 * (q1_loss.item() + q2_loss.item())),
            "entropy": float(entropy.mean().item()),
            "alpha": float(self.alpha.item()),
        }

    def save(self, path: str) -> None:
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "q1": self.q1.state_dict(),
                "q2": self.q2.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(ckpt["actor"])
        self.q1.load_state_dict(ckpt["q1"])
        self.q2.load_state_dict(ckpt["q2"])
        self.q1_target.load_state_dict(ckpt["q1"])
        self.q2_target.load_state_dict(ckpt["q2"])
        self.log_alpha.data.copy_(ckpt["log_alpha"].to(self.device))
