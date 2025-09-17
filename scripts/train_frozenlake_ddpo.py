import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.distributions import Categorical
import wandb
from gymnasium.envs.toy_text.frozen_lake import generate_random_map

# Configuration
config = {
    "env_name": "FrozenLake-v1",
    "is_slippery": False, # True
    "learning_rate": 1e-2,
    "gamma": 0.99,
    "num_episodes": 1000,
    "batch_size": 10,
    "clip_range": 0.2,
    "max_grad_norm": 0.5,
    "adv_clip_max": 5.0,
    "hidden_size": 64,
    "log_interval": 50,
    "use_wandb": True,
}

if config["use_wandb"]:
    wandb.init(project="frozenlake-ddpo", config=config)

class PolicyNet(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, config["hidden_size"]),
            nn.Tanh(),
            nn.Linear(config["hidden_size"], act_dim)
        )

    def forward(self, x):
        logits = self.net(x)
        return Categorical(logits=logits)

def one_hot(idx, dim):
    return torch.eye(dim)[idx]

def rollout(env, policy, max_steps=100):
    obs, _ = env.reset()
    obs = one_hot(obs, env.observation_space.n)
    traj = {"obs": [], "actions": [], "log_probs": [], "rewards": []}
    for _ in range(max_steps):
        dist = policy(obs)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        traj["obs"].append(obs)
        traj["actions"].append(action)
        traj["log_probs"].append(log_prob)

        next_obs, reward, terminated, truncated, _ = env.step(action.item())
        traj["rewards"].append(reward)
        if terminated or truncated:
            break
        obs = one_hot(next_obs, env.observation_space.n)
    return traj

def compute_returns(rewards, gamma):
    R = 0
    returns = []
    for r in reversed(rewards):
        R = r + gamma * R
        returns.insert(0, R)
    return returns

def log_frozenlake_rollout_video(env, policy, tag="rollout_video", max_steps=50):
    obs, _ = env.reset()
    frames = []
    done = False

    for _ in range(max_steps):
        frame = env.render()
        frames.append(frame)  # (H, W, C)

        obs_tensor = one_hot(obs, env.observation_space.n).unsqueeze(0).float()
        dist = policy(obs_tensor)
        action = dist.sample().item()

        obs, reward, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break

    # Convert to (T, C, H, W)
    frames_np = np.stack(frames)  # (T, H, W, C)
    frames_np = frames_np.transpose(0, 3, 1, 2)  # (T, C, H, W)
    frames_np = frames_np.astype(np.uint8)

    wandb.log({tag: wandb.Video(frames_np, fps=4, format="mp4")})

def train():
    env = gym.make(config["env_name"], desc=generate_random_map(size=8), render_mode="rgb_array", is_slippery=config["is_slippery"])
    policy = PolicyNet(obs_dim=env.observation_space.n, act_dim=env.action_space.n)
    optimizer = optim.Adam(policy.parameters(), lr=config["learning_rate"])

    for episode in range(config["num_episodes"]):
        trajectories = [rollout(env, policy) for _ in range(config["batch_size"])]

        obs = torch.cat([torch.stack(t["obs"]) for t in trajectories])
        actions = torch.cat([torch.stack(t["actions"]) for t in trajectories])
        old_log_probs = torch.cat([torch.stack(t["log_probs"]) for t in trajectories])
        returns = torch.cat([
            torch.tensor(compute_returns(t["rewards"], config["gamma"]))
            for t in trajectories
        ])

        advantages = (returns - returns.mean()) / (returns.std() + 1e-8)
        advantages = torch.clamp(advantages, -config["adv_clip_max"], config["adv_clip_max"])

        dist = policy(obs)
        new_log_probs = dist.log_prob(actions)
        ratio = torch.exp(new_log_probs - old_log_probs.detach())
        clipped_ratio = torch.clamp(ratio, 1 - config["clip_range"], 1 + config["clip_range"])
        loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), config["max_grad_norm"])
        optimizer.step()

        mean_reward = np.mean([sum(t["rewards"]) for t in trajectories])
        if config["use_wandb"]:
            wandb.log({"mean_reward": mean_reward, "loss": loss.item(), "episode": episode})
            if episode % 100 == 0:
                log_frozenlake_rollout_video(env, policy)
        if episode % config["log_interval"] == 0:
            print(f"Ep {episode:04d} | Mean Reward: {mean_reward:.3f} | Loss: {loss.item():.4f}")

    env.close()

if __name__ == "__main__":
    train()
