# -*- coding: utf-8 -*-
"""面向在线强化学习的增量式RSSM世界模型与解析路径梯度控制仿真。

运行环境：Python 3.9+、numpy、matplotlib、torch
安装依赖：python -m pip install numpy matplotlib torch
运行方式：python incremental_rssm_online_rl.py

脚本会在当前目录下生成 results/ 文件夹，包含训练曲线、模型误差图、
控制轨迹图和实验指标。仿真为一维连续控制教学示例，不代表真实机械臂实验。
"""

from __future__ import annotations
import os
import json
import random
from dataclasses import dataclass
from typing import List, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt


# ------------------------------ 1. 全局配置 ------------------------------
SEED = 7
DT = 0.1
EPISODE_HORIZON = 50
TARGET_POSITION = 0.0
NUM_EPISODES = 40
MODEL_UPDATES_PER_EPISODE = 20
ACTOR_UPDATES_PER_EPISODE = 8
IMAGINATION_HORIZON = 40
GAMMA = 0.98
RESULT_DIR = "results"
DEVICE = torch.device("cpu")  # 为保证普通电脑可运行，默认使用CPU


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------ 2. 仿真环境 ------------------------------
@dataclass
class Episode:
    states: np.ndarray   # [T+1, 2]，状态为[位置, 速度]
    actions: np.ndarray  # [T, 1]
    rewards: np.ndarray  # [T]


def env_step(state: np.ndarray, action: float) -> np.ndarray:
    """未知的一维非线性运动对象。算法只通过交互数据学习该动力学。"""
    position, velocity = float(state[0]), float(state[1])
    action = float(np.clip(action, -1.0, 1.0))
    # 速度含阻尼、控制输入和弱非线性扰动
    next_velocity = 0.90 * velocity + 0.15 * action + 0.015 * np.sin(1.3 * position)
    next_position = position + DT * next_velocity
    return np.asarray([next_position, next_velocity], dtype=np.float32)


def reward_np(next_state: np.ndarray, action: float) -> float:
    """目标：位置和速度趋近于零，同时避免过大的控制输入。"""
    return float(-(next_state[0] ** 2 + 0.08 * next_state[1] ** 2 + 0.015 * action ** 2))


def reward_torch(state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    return -(state[..., 0] ** 2 + 0.08 * state[..., 1] ** 2 + 0.015 * action[..., 0] ** 2)


# ------------------------------ 3. 增量式RSSM ------------------------------
class IncrementalRSSM(nn.Module):
    """确定性简化RSSM：GRU记忆 + 增量状态预测。

    h_t = GRU([s_t, a_t], h_{t-1})
    delta_s_hat = g([s_t, h_t])
    s_hat_{t+1} = s_t + delta_s_hat

    这里直接使用低维状态作为确定性潜在表示，便于复现实验；
    未实现图像编码器和随机潜变量的KL正则项。
    """
    def __init__(self, hidden_size: int = 32):
        super().__init__()
        self.hidden_size = hidden_size
        self.gru = nn.GRUCell(input_size=3, hidden_size=hidden_size)
        self.delta_head = nn.Sequential(
            nn.Linear(hidden_size + 2, 64),
            nn.Tanh(),
            nn.Linear(64, 2),
        )

    def step(self, state: torch.Tensor, action: torch.Tensor,
             hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gru_input = torch.cat([state, action], dim=-1)
        next_hidden = self.gru(gru_input, hidden)
        delta_state = self.delta_head(torch.cat([state, next_hidden], dim=-1))
        next_state = state + delta_state
        return next_state, next_hidden


# ------------------------------ 4. 策略 ------------------------------
class PDActor(nn.Module):
    """可微分的低维策略：a_t=tanh(-k_p*x_t-k_d*v_t)。"""
    def __init__(self, kp: float = 0.5, kd: float = 0.2):
        super().__init__()
        self.kp = nn.Parameter(torch.tensor(float(kp)))
        self.kd = nn.Parameter(torch.tensor(float(kd)))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        raw_action = -self.kp * state[..., 0:1] - self.kd * state[..., 1:2]
        return torch.tanh(raw_action)


# ------------------------------ 5. 在线交互与经验回放 ------------------------------
def collect_episode(actor: PDActor, noise_std: float) -> Episode:
    position = np.random.uniform(-1.0, 1.0)
    velocity = np.random.uniform(-0.2, 0.2)
    states = [np.asarray([position, velocity], dtype=np.float32)]
    actions, rewards = [], []

    for _ in range(EPISODE_HORIZON):
        state = states[-1]
        with torch.no_grad():
            policy_action = float(actor(torch.tensor(state).view(1, 2)).item())

        # 温和的稳定控制器用于早期安全探索；随着训练，策略自身作用逐渐增强。
        safety_action = float(np.clip(-1.2 * state[0] - 0.9 * state[1], -1.0, 1.0))
        behavior_action = 0.65 * policy_action + 0.35 * safety_action
        behavior_action += np.random.normal(0.0, noise_std)
        behavior_action = float(np.clip(behavior_action, -1.0, 1.0))

        next_state = env_step(state, behavior_action)
        reward = reward_np(next_state, behavior_action)
        actions.append([behavior_action])
        rewards.append(reward)
        states.append(next_state)

    return Episode(
        states=np.asarray(states, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32),
    )


def sample_sequences(episodes: List[Episode], batch_size: int = 32,
                     sequence_length: int = 12):
    valid_starts = []
    for episode in episodes:
        for start in range(len(episode.actions) - sequence_length + 1):
            valid_starts.append((episode, start))
    selected = random.choices(valid_starts, k=batch_size)

    initial_states = np.stack([ep.states[start] for ep, start in selected])
    target_states = np.stack(
        [ep.states[start + 1:start + sequence_length + 1] for ep, start in selected],
        axis=1,
    )  # [L, B, 2]
    actions = np.stack(
        [ep.actions[start:start + sequence_length] for ep, start in selected],
        axis=1,
    )  # [L, B, 1]

    return (
        torch.tensor(initial_states, dtype=torch.float32, device=DEVICE),
        torch.tensor(target_states, dtype=torch.float32, device=DEVICE),
        torch.tensor(actions, dtype=torch.float32, device=DEVICE),
    )


# ------------------------------ 6. 世界模型训练 ------------------------------
def train_world_model(model: IncrementalRSSM, optimizer: optim.Optimizer,
                      replay_buffer: List[Episode], updates: int) -> float:
    model.train()
    losses = []
    for _ in range(updates):
        state, target_states, actions = sample_sequences(replay_buffer)
        hidden = torch.zeros(state.shape[0], model.hidden_size, device=DEVICE)
        total_loss = 0.0

        # 多步序列监督；训练时使用真实状态作为下一步输入（teacher forcing）。
        for t in range(actions.shape[0]):
            predicted_state, hidden = model.step(state, actions[t], hidden)
            total_loss = total_loss + torch.mean((predicted_state - target_states[t]) ** 2)
            state = target_states[t]

        total_loss = total_loss / actions.shape[0]
        optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        losses.append(float(total_loss.detach().cpu()))

    return float(np.mean(losses))


# ------------------------------ 7. 模型想象与解析路径梯度 ------------------------------
def train_actor_with_path_gradient(model: IncrementalRSSM, actor: PDActor,
                                   optimizer: optim.Optimizer,
                                   replay_buffer: List[Episode], updates: int,
                                   horizon: int = IMAGINATION_HORIZON) -> float:
    """冻结世界模型参数，但保留从模型输出到动作/策略参数的计算图。"""
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    start_states_np = np.stack([ep.states[0] for ep in random.choices(replay_buffer, k=32)])
    start_states = torch.tensor(start_states_np, dtype=torch.float32, device=DEVICE)
    objective_values = []

    for _ in range(updates):
        imagined_state = start_states.clone()
        hidden = torch.zeros(imagined_state.shape[0], model.hidden_size, device=DEVICE)
        imagined_return = torch.zeros((), device=DEVICE)

        for t in range(horizon):
            action = actor(imagined_state)
            imagined_state, hidden = model.step(imagined_state, action, hidden)
            reward = reward_torch(imagined_state, action)
            imagined_return = imagined_return + (GAMMA ** t) * reward.mean()

        loss = -imagined_return
        optimizer.zero_grad()
        loss.backward()  # BPTT即对模型想象轨迹进行自动微分
        torch.nn.utils.clip_grad_norm_(actor.parameters(), max_norm=2.0)
        optimizer.step()
        with torch.no_grad():
            actor.kp.clamp_(0.05, 5.0)
            actor.kd.clamp_(0.0, 4.0)
        objective_values.append(float(imagined_return.detach().cpu()))

    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return float(np.mean(objective_values))


# ------------------------------ 8. 评估 ------------------------------
def make_test_states(n: int = 200, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([
        rng.uniform(-1.0, 1.0, size=n),
        rng.uniform(-0.2, 0.2, size=n),
    ], axis=1).astype(np.float32)


def evaluate_actor(actor: PDActor, initial_states: np.ndarray) -> Tuple[float, float]:
    returns = []
    for initial_state in initial_states:
        state = initial_state.copy()
        episode_return = 0.0
        for _ in range(EPISODE_HORIZON):
            with torch.no_grad():
                action = float(actor(torch.tensor(state).view(1, 2)).item())
            next_state = env_step(state, action)
            episode_return += reward_np(next_state, action)
            state = next_state
        returns.append(episode_return)
    return float(np.mean(returns)), float(np.std(returns))


def make_validation_episodes(n: int = 12, seed: int = 999) -> List[Episode]:
    rng = np.random.default_rng(seed)
    episodes = []
    for _ in range(n):
        state = np.asarray([rng.uniform(-1.0, 1.0), rng.uniform(-0.2, 0.2)], dtype=np.float32)
        states, actions, rewards = [state.copy()], [], []
        for _ in range(EPISODE_HORIZON):
            action = float(rng.uniform(-1.0, 1.0))
            next_state = env_step(state, action)
            actions.append([action])
            rewards.append(reward_np(next_state, action))
            states.append(next_state)
            state = next_state
        episodes.append(Episode(np.asarray(states, np.float32),
                                np.asarray(actions, np.float32),
                                np.asarray(rewards, np.float32)))
    return episodes


def evaluate_model(model: IncrementalRSSM, validation_episodes: List[Episode],
                   rollout_horizon: int = 15) -> Tuple[float, float]:
    model.eval()
    one_step_errors, rollout_errors = [], []
    with torch.no_grad():
        for episode in validation_episodes:
            # 一步预测：每一步输入真实状态
            state = torch.tensor(episode.states[0:1], dtype=torch.float32, device=DEVICE)
            hidden = torch.zeros(1, model.hidden_size, device=DEVICE)
            for t in range(len(episode.actions)):
                action = torch.tensor(episode.actions[t:t + 1], dtype=torch.float32, device=DEVICE)
                predicted, hidden = model.step(state, action, hidden)
                true_next = torch.tensor(episode.states[t + 1:t + 2], dtype=torch.float32, device=DEVICE)
                one_step_errors.append(float(torch.mean((predicted - true_next) ** 2).item()))
                state = true_next

            # 多步自由滚动：后续输入使用模型自己的预测状态
            state = torch.tensor(episode.states[0:1], dtype=torch.float32, device=DEVICE)
            hidden = torch.zeros(1, model.hidden_size, device=DEVICE)
            for t in range(min(rollout_horizon, len(episode.actions))):
                action = torch.tensor(episode.actions[t:t + 1], dtype=torch.float32, device=DEVICE)
                state, hidden = model.step(state, action, hidden)
                true_next = torch.tensor(episode.states[t + 1:t + 2], dtype=torch.float32, device=DEVICE)
                rollout_errors.append(float(torch.mean((state - true_next) ** 2).item()))

    return float(np.sqrt(np.mean(one_step_errors))), float(np.sqrt(np.mean(rollout_errors)))


def rollout_trajectory(actor: PDActor, initial_state: np.ndarray) -> np.ndarray:
    state = initial_state.copy()
    trajectory = [state.copy()]
    for _ in range(EPISODE_HORIZON):
        with torch.no_grad():
            action = float(actor(torch.tensor(state).view(1, 2)).item())
        state = env_step(state, action)
        trajectory.append(state.copy())
    return np.asarray(trajectory)


# ------------------------------ 9. 绘图与主程序 ------------------------------
def save_figures(history: Dict, model_errors: Dict, trajectories: Dict,
                 metrics: Dict) -> None:
    os.makedirs(RESULT_DIR, exist_ok=True)

    # 图1：在线策略性能
    plt.figure(figsize=(8, 4.8))
    plt.plot(history["episodes"], history["returns"], marker="o", label="Incremental RSSM + path gradient")
    plt.axhline(metrics["initial_policy_return"], linestyle="--", label="Initial policy")
    plt.axhline(metrics["fixed_pd_return"], linestyle=":", label="Fixed PD baseline")
    plt.xlabel("Online training episodes")
    plt.ylabel("Mean episode return")
    plt.title("Online policy improvement")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, "fig1_training_return.png"), dpi=180)
    plt.close()

    # 图2：模型预测误差
    plt.figure(figsize=(8, 4.8))
    plt.plot(model_errors["episodes"], model_errors["one_step"], marker="o", label="One-step RMSE")
    plt.plot(model_errors["episodes"], model_errors["rollout"], marker="s", label="15-step rollout RMSE")
    plt.xlabel("Online training episodes")
    plt.ylabel("Prediction RMSE")
    plt.title("Incremental RSSM prediction error")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, "fig2_model_error.png"), dpi=180)
    plt.close()

    # 图3：不同策略的位置轨迹
    plt.figure(figsize=(8, 4.8))
    time_axis = np.arange(EPISODE_HORIZON + 1) * DT
    for name, trajectory in trajectories.items():
        plt.plot(time_axis, trajectory[:, 0], label=name)
    plt.axhline(0.0, linestyle="--", label="Target position")
    plt.xlabel("Time (s)")
    plt.ylabel("Position")
    plt.title("Position tracking from the same initial state")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULT_DIR, "fig3_position_trajectory.png"), dpi=180)
    plt.close()

    with open(os.path.join(RESULT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)


def main() -> None:
    set_seed(SEED)
    os.makedirs(RESULT_DIR, exist_ok=True)

    model = IncrementalRSSM().to(DEVICE)
    actor = PDActor(kp=0.5, kd=0.2).to(DEVICE)
    model_optimizer = optim.Adam(model.parameters(), lr=1e-3)
    actor_optimizer = optim.Adam(actor.parameters(), lr=3e-2)

    test_states = make_test_states()
    validation_episodes = make_validation_episodes()
    initial_return, initial_std = evaluate_actor(actor, test_states)

    initial_actor = PDActor(kp=0.5, kd=0.2).to(DEVICE)
    fixed_pd = PDActor(kp=1.2, kd=0.9).to(DEVICE)
    fixed_pd_return, fixed_pd_std = evaluate_actor(fixed_pd, test_states)

    replay_buffer: List[Episode] = []
    history = {"episodes": [], "returns": []}
    model_errors = {"episodes": [], "one_step": [], "rollout": []}

    for episode_index in range(NUM_EPISODES):
        exploration_noise = max(0.05, 0.30 * (1.0 - episode_index / 50.0))
        new_episode = collect_episode(actor, exploration_noise)
        replay_buffer.append(new_episode)

        if len(replay_buffer) >= 2:
            train_world_model(model, model_optimizer, replay_buffer,
                              updates=MODEL_UPDATES_PER_EPISODE)
            train_actor_with_path_gradient(model, actor, actor_optimizer,
                                           replay_buffer, updates=ACTOR_UPDATES_PER_EPISODE)

        if (episode_index + 1) % 2 == 0:
            mean_return, _ = evaluate_actor(actor, test_states)
            one_step_rmse, rollout_rmse = evaluate_model(model, validation_episodes)
            history["episodes"].append(episode_index + 1)
            history["returns"].append(mean_return)
            model_errors["episodes"].append(episode_index + 1)
            model_errors["one_step"].append(one_step_rmse)
            model_errors["rollout"].append(rollout_rmse)
            print(
                f"Episode {episode_index + 1:02d}/{NUM_EPISODES} | "
                f"return={mean_return:.4f} | one-step RMSE={one_step_rmse:.5f} | "
                f"kp={actor.kp.item():.3f}, kd={actor.kd.item():.3f}"
            )

    final_return, final_std = evaluate_actor(actor, test_states)
    final_one_step, final_rollout = evaluate_model(model, validation_episodes)

    fixed_initial_state = np.asarray([-0.8, 0.15], dtype=np.float32)
    trajectories = {
        "Initial policy": rollout_trajectory(initial_actor, fixed_initial_state),
        "Fixed PD baseline": rollout_trajectory(fixed_pd, fixed_initial_state),
        "Learned policy": rollout_trajectory(actor, fixed_initial_state),
    }

    metrics = {
        "seed": SEED,
        "training_episodes": NUM_EPISODES,
        "episode_horizon": EPISODE_HORIZON,
        "initial_policy_return": initial_return,
        "initial_policy_std": initial_std,
        "fixed_pd_return": fixed_pd_return,
        "fixed_pd_std": fixed_pd_std,
        "learned_policy_return": final_return,
        "learned_policy_std": final_std,
        "learned_kp": float(actor.kp.detach().cpu()),
        "learned_kd": float(actor.kd.detach().cpu()),
        "final_one_step_rmse": final_one_step,
        "final_15_step_rollout_rmse": final_rollout,
        "return_improvement_vs_initial_percent": float(
            (final_return - initial_return) / max(abs(initial_return), 1e-8) * 100.0
        ),
    }

    save_figures(history, model_errors, trajectories, metrics)
    print("\nFinal metrics:")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\nFigures and metrics are saved in: {os.path.abspath(RESULT_DIR)}")


if __name__ == "__main__":
    main()
