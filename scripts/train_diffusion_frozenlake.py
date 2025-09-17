import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
import matplotlib.pyplot as plt
import imageio
from collections import deque


######################## Settings  ########################
SEED = 0
ENV_NAME = "FrozenLake-v1"

# Adjust these to control environment properties (slippery or not, map size, etc.)
env_kwargs = {
    "is_slippery": True,   # If True, the environment dynamics become stochastic ("slippery ice")
    "map_name": "4x4",      # Can be "4x4" or "8x8"
}

# Diffusion hyperparameters
T = 50                # Number of diffusion (noise) steps
beta_start = 1e-4
beta_end = 0.02

# Training loop params
epochs = 100 #Higher epochs may be needed for larger maps => Overfitting on 8x8 map  
batch_size = 64
learning_rate = 1e-3
action_embed_dim = 4  # Size of the continuous action embeddings

# Expert dataset collection
NUM_EXPERT_EPISODES = 2000
EVAL_EPISODES = 10
RENDER_ROLLOUT_STEPS = 30

# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

###############################################################################
#                            Beta schedule & Forward Diffusion
###############################################################################
def make_beta_schedule(timesteps, start, end):
    """
    Generates a simple linear schedule of betas that go from `start` to `end`
    across `timesteps` steps.
    """
    return torch.linspace(start, end, timesteps)

class DiffusionForward:
    """
    This class handles the "forward" diffusion process: 
    we take a clean action embedding x0 and add noise to obtain x_t.
    """
    def __init__(self, betas: torch.Tensor):
        # betas is a 1D tensor of shape [T], containing all betas
        self.betas = betas
        self.alphas = 1.0 - betas
        # alpha_bars[t] = product of alphas from 0 up to t
        self.alpha_bars = torch.cumprod(self.alphas, dim=0).to(device)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor):
        """
        Takes a clean embedding x0 and returns x_t by adding Gaussian noise
        according to the alpha_bar at time t.
        """
        # alpha_bar_t shape: [batch_size, 1]
        alpha_bar_t = self.alpha_bars[t].unsqueeze(-1)
        # Sample random noise of the same shape as x0
        eps = torch.randn_like(x0)
        # x_t = sqrt(alpha_bar_t)*x0 + sqrt(1-alpha_bar_t)*eps
        return torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1 - alpha_bar_t) * eps

###############################################################################
#                            Models
###############################################################################
class ActionEmbedding(nn.Module):
    """
    This module maps discrete actions (e.g., 0,1,2,3 for FrozenLake) into 
    continuous embeddings of dimension `embed_dim`. We can also retrieve 
    the discrete action whose embedding is closest (in Euclidean distance) 
    to an arbitrary continuous vector.
    """
    def __init__(self, n_actions: int, embed_dim: int):
        super().__init__()
        self.emb = nn.Embedding(n_actions, embed_dim)
        # Initialize the embedding weights with small random values
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.1)

    def forward(self, action_idx: torch.Tensor):
        # Convert discrete action indices into continuous embeddings
        return self.emb(action_idx)

    def closest_action(self, x: torch.Tensor):
        """
        Given a continuous vector x, find the discrete action that has 
        the smallest Euclidean distance to x.
        """
        emb_weight = self.emb.weight  # shape: [n_actions, embed_dim]
        # Expand x and weight so we can compute all pairwise distances at once:
        x_expanded = x.unsqueeze(1)        # shape: [batch_size, 1, embed_dim]
        w_expanded = emb_weight.unsqueeze(0)  # shape: [1, n_actions, embed_dim]
        # Compute squared distance
        dist = torch.sum((x_expanded - w_expanded)**2, dim=-1)  # shape: [batch_size, n_actions]
        # Pick the discrete action that has minimum distance
        actions = torch.argmin(dist, dim=1)  # shape: [batch_size]
        return actions

class DenoiseModel(nn.Module):
    """
    A neural network that, given a state index, a noisy embedding x_t, and
    a time step t, predicts the noise that was added at that step.
    """
    def __init__(self, state_dim: int, action_embed_dim: int, hidden_dim: int=256):
        super().__init__()
        # We use an embedding for the time step, and another for the discrete state
        self.t_embed = nn.Embedding(T+1, 16)    # For time steps 0..T
        self.state_embed = nn.Embedding(state_dim, 16)

        # Simple MLP that takes (x_t, state_emb, time_emb) and outputs eps_pred
        self.net = nn.Sequential(
            nn.Linear(action_embed_dim + 16 + 16, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_embed_dim)
        )

    def forward(self, state_idx: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor):
        # Embed time and state
        t_emb = self.t_embed(t)
        s_emb = self.state_embed(state_idx)
        # Concatenate and run through the MLP
        inp = torch.cat([x_t, s_emb, t_emb], dim=-1)
        eps_pred = self.net(inp)
        return eps_pred

###############################################################################
#                  Value Iteration Expert (to collect demonstration data)
###############################################################################
def value_iteration(env, gamma=0.99, theta=1e-8, max_iterations=5000):
    """
    Standard Value Iteration to find an optimal policy for a discrete MDP.
    Returns:
      - V: the state-value function
      - policy: a dictionary mapping state -> best action
    """
    nS = env.observation_space.n
    nA = env.action_space.n

    # Initialize value function to zero
    V = np.zeros(nS)

    for i in range(max_iterations):
        delta = 0
        # For each state, find the best action by maxing Q(s,a)
        for s in range(nS):
            old_v = V[s]
            # Evaluate each action
            action_values = []
            for a in range(nA):
                q_sa = 0
                for (prob, next_s, reward, done) in env.P[s][a]:
                    q_sa += prob * (reward + gamma * V[next_s] * (not done))
                action_values.append(q_sa)
            # Best possible action-value
            V[s] = max(action_values)
            # Track largest difference for stopping criteria
            delta = max(delta, abs(old_v - V[s]))
        if delta < theta:
            # If we've converged enough, break early
            break

    # Now extract a policy by choosing the argmax action in each state
    policy = {}
    for s in range(nS):
        action_values = []
        for a in range(nA):
            q_sa = 0
            for (prob, next_s, reward, done) in env.P[s][a]:
                q_sa += prob * (reward + gamma * V[next_s] * (not done))
            action_values.append(q_sa)
        best_a = np.argmax(action_values)
        policy[s] = best_a

    return V, policy

def collect_expert_data(env_name, env_kwargs, n_episodes=2000):
    """
    Collect (state, action) pairs using a policy derived via Value Iteration.
    """
    env = gym.make(env_name, **env_kwargs)
    # Run Value Iteration to get a near-optimal policy
    _, policy_dict = value_iteration(env.unwrapped, gamma=0.99, theta=1e-8)
    transitions = []

    for _ in range(n_episodes):
        s, _ = env.reset(seed=SEED)
        done = False
        while not done:
            a = policy_dict[s]
            s_next, r, terminated, truncated, info = env.step(a)
            # Store the (state, action) in our transitions
            transitions.append((s, a))
            s = s_next
            if terminated or truncated:
                done = True

    env.close()
    return transitions

###############################################################################
#                               DataLoader
###############################################################################
def create_dataloader(dataset, batch_size=32, shuffle=True):
    """
    Convert the list of (state, action) pairs into Tensors and yield mini-batches.
    """
    states = torch.tensor([s for (s,a) in dataset], dtype=torch.long)
    actions = torch.tensor([a for (s,a) in dataset], dtype=torch.long)
    n = len(dataset)
    idxs = list(range(n))
    if shuffle:
        random.shuffle(idxs)

    for i in range(0, n, batch_size):
        batch_idx = idxs[i:i+batch_size]
        yield states[batch_idx], actions[batch_idx]

###############################################################################
#                      Reverse Diffusion (Action Sampling)
###############################################################################
def sample_action(state_idx, model, action_emb, forward_diff, betas):
    """
    For a single state s, sample an action by starting from x_T ~ Normal(0, I)
    and going backward to x_0 using the denoising model.
    """
    with torch.no_grad():
        # Convert the single integer state into a batch of size 1
        state_idx = torch.tensor([state_idx], dtype=torch.long, device=device)
        # Start from random Gaussian noise
        x_t = torch.randn((1, action_embed_dim), device=device)

        alpha_bars = forward_diff.alpha_bars
        alphas = 1.0 - betas

        # Go backwards from t=T-1 to t=0
        for t_ in reversed(range(T)):
            t_batch = torch.tensor([t_], device=device)
            # Predict the noise that was added
            eps_pred = model(state_idx, x_t, t_batch)
            alpha_t = alphas[t_]
            alpha_bar_t = alpha_bars[t_]

            # "DDIM-like" deterministic update
            if t_ > 0:
                x_0_est = (x_t - torch.sqrt(1 - alpha_bar_t)*eps_pred) / torch.sqrt(alpha_bar_t)
                x_t = torch.sqrt(alpha_t)*x_0_est + torch.sqrt(1 - alpha_t)*eps_pred
            else:
                # Last step: we directly estimate x_0
                x_0_est = (x_t - torch.sqrt(1 - alpha_bar_t)*eps_pred) / torch.sqrt(alpha_bar_t)
                x_t = x_0_est

        # Convert the final embedding to a discrete action
        action_discrete = action_emb.closest_action(x_t).item()
        return action_discrete

def evaluate_policy(env_name, env_kwargs, model, action_emb, forward_diff, betas, n_episodes=10):
    """
    Roll out the diffusion-based policy in the environment and compute average reward.
    """
    env = gym.make(env_name, **env_kwargs)
    total_rewards = []

    for _ in range(n_episodes):
        s, _ = env.reset(seed=SEED)
        done = False
        ep_reward = 0
        while not done:
            # For each step, sample an action via reverse diffusion
            a = sample_action(s, model, action_emb, forward_diff, betas)
            s, r, terminated, truncated, info = env.step(a)
            ep_reward += r
            if terminated or truncated:
                done = True
        total_rewards.append(ep_reward)

    env.close()
    return np.mean(total_rewards)

###############################################################################
#                         Training the Diffusion Model
###############################################################################
def train_diffusion_model(dataset):
    """
    Trains the diffusion model on the collected expert dataset. 
    We measure MSE for denoising accuracy and evaluate the success rate 
    on the actual FrozenLake environment each epoch.
    """
    # Temporarily create an env to figure out the number of states & actions
    env_tmp = gym.make(ENV_NAME, **env_kwargs)
    n_states = env_tmp.observation_space.n
    n_actions = env_tmp.action_space.n
    env_tmp.close()

    # Create the forward-diffusion instance and our neural networks
    betas = make_beta_schedule(T, beta_start, beta_end).to(device)
    forward_diff = DiffusionForward(betas)
    action_emb = ActionEmbedding(n_actions, action_embed_dim).to(device)
    model = DenoiseModel(n_states, action_embed_dim).to(device)

    # Use Adam optimizer on both the denoiser and the embedding layer
    optimizer = optim.Adam(
        list(model.parameters()) + list(action_emb.parameters()), 
        lr=learning_rate
    )

    # We will store stats here
    train_loss_per_epoch = []
    eval_reward_per_epoch = []

    # Main training loop
    for epoch in range(epochs):
        dataloader = create_dataloader(dataset, batch_size=batch_size, shuffle=True)
        total_loss = 0
        count = 0

        for states_batch, actions_batch in dataloader:
            # Move the data to GPU if available
            states_batch = states_batch.to(device)
            actions_batch = actions_batch.to(device)

            # x0 is the ground-truth expert embedding for these actions
            x0 = action_emb(actions_batch)

            # Randomly pick diffusion times for each sample
            t = torch.randint(0, T, (states_batch.shape[0],), device=device)

            # Forward diffusion: produce x_t from x0
            x_t = forward_diff.q_sample(x0, t)

            # The real noise that was added is (x_t - sqrt(alpha_bar_t)*x0)/sqrt(1-alpha_bar_t)
            alpha_bar_t = forward_diff.alpha_bars[t].unsqueeze(-1)
            eps = (x_t - torch.sqrt(alpha_bar_t)*x0) / torch.sqrt(1 - alpha_bar_t)

            # Predict that noise
            eps_pred = model(states_batch, x_t, t)

            # MSE loss
            loss = F.mse_loss(eps_pred, eps)

            # Gradient descent
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            count += 1

        # Average training loss for this epoch
        avg_loss = total_loss / count
        train_loss_per_epoch.append(avg_loss)

        # Evaluate the policy by actually rolling out episodes
        avg_reward = evaluate_policy(
            ENV_NAME, env_kwargs, model, action_emb, forward_diff, betas,
            n_episodes=EVAL_EPISODES
        )
        eval_reward_per_epoch.append(avg_reward)

        # Print progress
        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | EvalReward: {avg_reward:.2f}")

    return model, action_emb, forward_diff, betas, train_loss_per_epoch, eval_reward_per_epoch

###############################################################################
#                          Rendering to GIF
###############################################################################
def render_diffusion_agent_gif(env_name, env_kwargs, model, action_emb, forward_diff, betas,
                               max_steps=30, out_gif="frozenlake_diffusion.gif"):
    """
    Creates a GIF of the trained policy acting in the environment.
    """
    env = gym.make(env_name, **env_kwargs, render_mode="rgb_array")
    frames = []
    s, _ = env.reset(seed=SEED)

    for _ in range(max_steps):
        # Capture the current frame
        frame = env.render()
        frames.append(frame)

        # Sample an action with our diffusion-based policy
        a = sample_action(s, model, action_emb, forward_diff, betas)
        s, r, terminated, truncated, info = env.step(a)

        # If the episode ends, grab one more frame and break
        if terminated or truncated:
            frames.append(env.render())
            break

    env.close()

    # Save the frames as a GIF
    imageio.mimsave(out_gif, frames, fps=4)
    print(f"Saved rollout to {out_gif}")

###############################################################################
#                                   Main
###############################################################################
if __name__ == "__main__":
    print("Collecting expert data via Value Iteration...")
    dataset = collect_expert_data(ENV_NAME, env_kwargs, n_episodes=NUM_EXPERT_EPISODES)
    print("Expert transitions gathered:", len(dataset))

    print("Training diffusion policy...")
    model, action_emb, forward_diff, betas, train_losses, eval_rewards = train_diffusion_model(dataset)

    # Plot the training/evaluation curves
    plt.figure(figsize=(10,4))
    
    # 1) Training loss over epochs
    plt.subplot(1,2,1)
    plt.plot(train_losses, label="Train Loss")
    plt.title("Training Loss (MSE)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    # 2) Evaluation reward over epochs
    plt.subplot(1,2,2)
    plt.plot(eval_rewards, label="Eval Reward", color='orange')
    plt.title("Evaluation Reward")
    plt.xlabel("Epoch")
    plt.ylabel("Avg Reward")
    plt.legend()

    plt.tight_layout()
    # Save the figure directly to a file
    plt.savefig("training_curves.png")
    plt.show()

    # Optionally, render a GIF to see the final policy
    render_diffusion_agent_gif(
        ENV_NAME, env_kwargs, model, action_emb,
        forward_diff, betas,
        max_steps=RENDER_ROLLOUT_STEPS,
        out_gif="frozenlake_diffusion.gif"
    )

    print("Done. Check out 'training_curves.png' for training plots and 'frozenlake_diffusion.gif' for a policy rollout.")
