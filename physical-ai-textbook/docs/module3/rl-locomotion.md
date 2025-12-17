# Reinforcement Learning for Humanoid Locomotion

## Overview
This module explores the application of reinforcement learning techniques specifically for humanoid robot locomotion. We'll cover deep RL algorithms, curriculum learning, sim-to-real transfer, and advanced training strategies for complex humanoid behaviors.

## Learning Objectives
By the end of this module, students will be able to:
- Apply deep reinforcement learning to humanoid locomotion tasks
- Implement curriculum learning for complex robot behaviors
- Address sim-to-real transfer challenges in RL
- Design reward functions for locomotion tasks
- Optimize RL training for humanoid robots

## Table of Contents
1. [Deep RL for Locomotion](#deep-rl-for-locomotion)
2. [Curriculum Learning for Complex Behaviors](#curriculum-learning-for-complex-behaviors)
3. [Sim-to-Real Transfer in RL](#sim-to-real-transfer-in-rl)
4. [Advanced Training Techniques](#advanced-training-techniques)
5. [Hands-On: Training a Walking Policy](#hands-on-training-a-walking-policy)

## Deep RL for Locomotion

### Deep Deterministic Policy Gradient (DDPG) for Continuous Control

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random

class ActorNetwork(nn.Module):
    """
    Actor network for humanoid robot control (deterministic policy)
    """
    def __init__(self, state_dim, action_dim, action_bound, hidden_sizes=[400, 300]):
        super(ActorNetwork, self).__init__()
        
        self.fc_layers = nn.ModuleList()
        prev_size = state_dim
        
        for hidden_size in hidden_sizes:
            self.fc_layers.append(nn.Linear(prev_size, hidden_size))
            self.fc_layers.append(nn.ReLU())
            prev_size = hidden_size
        
        # Output layer for actions
        self.action_out = nn.Linear(prev_size, action_dim)
        self.action_bound = action_bound
        
        # Apply Xavier initialization
        for layer in self.fc_layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.constant_(layer.bias, 0.0)
        
        # Initialize action output layer with smaller weights
        nn.init.uniform_(self.action_out.weight, -3e-3, 3e-3)
        nn.init.constant_(self.action_out.bias, 0.0)
    
    def forward(self, state):
        """
        Forward pass through actor network
        """
        x = state
        for layer in self.fc_layers:
            x = layer(x)
        
        # Output action and scale to action bounds
        action = torch.tanh(self.action_out(x))
        action_scaled = action * self.action_bound
        return action_scaled

class CriticNetwork(nn.Module):
    """
    Critic network for Q-value estimation (state-action value function)
    """
    def __init__(self, state_dim, action_dim, hidden_sizes=[400, 300]):
        super(CriticNetwork, self).__init__()
        
        # State processing layers
        self.fc1 = nn.Linear(state_dim, hidden_sizes[0])
        
        # Combine state and action
        self.fc2 = nn.Linear(hidden_sizes[0] + action_dim, hidden_sizes[1])
        self.fc3 = nn.Linear(hidden_sizes[1], 1)
        
        # Initialize with Xavier
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.constant_(self.fc1.bias, 0.0)
        
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, 0.0)
        
        # Initialize output layer with smaller weights
        nn.init.uniform_(self.fc3.weight, -3e-3, 3e-3)
        nn.init.constant_(self.fc3.bias, 0.0)
    
    def forward(self, state, action):
        """
        Forward pass through critic network
        """
        # Process state
        state_out = nn.ReLU()(self.fc1(state))
        
        # Concatenate state and action
        q_input = torch.cat([state_out, action], dim=1)
        
        # Hidden layers
        q_hidden = nn.ReLU()(self.fc2(q_input))
        
        # Output Q-value
        q_value = self.fc3(q_hidden)
        
        return q_value

class DDPGAgent:
    """
    Deep Deterministic Policy Gradient agent for humanoid locomotion
    """
    def __init__(self, state_dim, action_dim, action_bound, config):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.action_bound = action_bound
        
        # Hyperparameters
        self.actor_lr = config.get('actor_lr', 1e-4)
        self.critic_lr = config.get('critic_lr', 1e-3)
        self.gamma = config.get('gamma', 0.99)
        self.tau = config.get('tau', 0.005)  # Soft update parameter
        self.batch_size = config.get('batch_size', 128)
        self.noise_std = config.get('noise_std', 0.2)
        
        # Device setup
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize networks
        self.actor = ActorNetwork(
            state_dim, action_dim, action_bound, 
            config.get('actor_hidden_sizes', [400, 300])
        ).to(self.device)
        
        self.critic = CriticNetwork(
            state_dim, action_dim, 
            config.get('critic_hidden_sizes', [400, 300])
        ).to(self.device)
        
        # Target networks
        self.actor_target = ActorNetwork(
            state_dim, action_dim, action_bound, 
            config.get('actor_hidden_sizes', [400, 300])
        ).to(self.device)
        
        self.critic_target = CriticNetwork(
            state_dim, action_dim, 
            config.get('critic_hidden_sizes', [400, 300])
        ).to(self.device)
        
        # Initialize target networks with same weights
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=self.critic_lr)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(
            config.get('buffer_size', 1000000)
        )
        
        # Noise for exploration
        self.noise_process = OrnsteinUhlenbeckProcess(
            size=action_dim,
            theta=config.get('ou_theta', 0.15),
            mu=config.get('ou_mu', 0),
            sigma=config.get('ou_sigma', 0.2)
        )
    
    def get_action(self, state, add_noise=True):
        """
        Get action from policy (with optional exploration noise)
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action = self.actor(state_tensor).cpu().numpy()[0]
        
        if add_noise:
            noise = self.noise_process.sample()
            action = np.clip(action + noise, -self.action_bound, self.action_bound)
        
        return action
    
    def train(self):
        """
        Train the agent on a batch of experiences
        """
        if len(self.replay_buffer) < self.batch_size:
            return  # Not enough experiences to train
        
        # Sample batch from replay buffer
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).unsqueeze(1).to(self.device)
        
        # Critic update
        # Calculate target Q-values
        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            next_q_values = self.critic_target(next_states, next_actions)
            target_q_values = rewards + (self.gamma * next_q_values * ~dones)
        
        # Current Q-values
        current_q_values = self.critic(states, actions)
        
        # Critic loss
        critic_loss = nn.MSELoss()(current_q_values, target_q_values)
        
        # Update critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        # Clip gradients to prevent explosion
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()
        
        # Actor update (policy gradient)
        predicted_actions = self.actor(states)
        actor_loss = -self.critic(states, predicted_actions).mean()
        
        # Update actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        # Clip gradients
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()
        
        # Soft update target networks
        self._soft_update_targets()
        
        return {
            'actor_loss': actor_loss.item(),
            'critic_loss': critic_loss.item()
        }
    
    def _soft_update_targets(self):
        """
        Soft update target networks using Polyak averaging
        """
        # Update actor target
        for target_param, param in zip(self.actor_target.parameters(), self.actor.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
        
        # Update critic target
        for target_param, param in zip(self.critic_target.parameters(), self.critic.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
    
    def save_model(self, filepath):
        """Save model parameters"""
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_target_state_dict': self.actor_target.state_dict(),
            'critic_target_state_dict': self.critic_target.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict()
        }, filepath)
    
    def load_model(self, filepath):
        """Load model parameters"""
        checkpoint = torch.load(filepath)
        
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.actor_target.load_state_dict(checkpoint['actor_target_state_dict'])
        self.critic_target.load_state_dict(checkpoint['critic_target_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])

class OrnsteinUhlenbeckProcess:
    """
    Ornstein-Uhlenbeck process for generating temporally correlated noise
    Good for exploration in continuous control tasks
    """
    def __init__(self, size, theta=0.15, mu=0, sigma=0.2, dt=0.01):
        self.size = size
        self.theta = theta
        self.mu = mu
        self.sigma = sigma
        self.dt = dt
        self.reset()
    
    def reset(self):
        """Reset the noise process"""
        self.x = np.zeros(self.size)
    
    def sample(self):
        """Generate noise sample"""
        dx = self.theta * (self.mu - self.x) * self.dt + \
             self.sigma * np.sqrt(self.dt) * np.random.randn(*self.size)
        self.x += dx
        return self.x

class ReplayBuffer:
    """
    Experience replay buffer for storing and sampling experiences
    """
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def add(self, state, action, reward, next_state, done):
        """Add experience to buffer"""
        experience = (state, action, reward, next_state, done)
        self.buffer.append(experience)
    
    def sample(self, batch_size):
        """Sample batch of experiences"""
        batch = random.sample(self.buffer, batch_size)
        
        states, actions, rewards, next_states, dones = zip(*batch)
        
        return (
            np.array(states),
            np.array(actions), 
            np.array(rewards),
            np.array(next_states),
            np.array(dones)
        )
    
    def __len__(self):
        """Get buffer size"""
        return len(self.buffer)

def create_ddpg_config():
    """
    Configuration for DDPG agent
    """
    return {
        'actor_lr': 1e-4,
        'critic_lr': 1e-3,
        'gamma': 0.99,
        'tau': 0.005,
        'batch_size': 128,
        'buffer_size': 100000,
        'noise_std': 0.2,
        'ou_theta': 0.15,
        'ou_mu': 0.0,
        'ou_sigma': 0.2,
        'actor_hidden_sizes': [400, 300],
        'critic_hidden_sizes': [400, 300]
    }
```

### Twin Delayed Deep Deterministic Policy Gradient (TD3)

```python
class TD3Agent:
    """
    Twin Delayed Deep Deterministic Policy Gradient agent
    Addresses overestimation bias in DDPG
    """
    def __init__(self, state_dim, action_dim, action_bound, config):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.action_bound = action_bound
        
        # TD3-specific hyperparameters
        self.actor_lr = config.get('actor_lr', 1e-4)
        self.critic_lr = config.get('critic_lr', 1e-3)
        self.gamma = config.get('gamma', 0.99)
        self.tau = config.get('tau', 0.005)
        self.batch_size = config.get('batch_size', 128)
        self.policy_noise = config.get('policy_noise', 0.2)  # Noise added to target policy
        self.noise_clip = config.get('noise_clip', 0.5)      # Clip for target policy noise
        self.policy_freq = config.get('policy_freq', 2)      # Update actor every 2 critic updates
        
        self.total_it = 0  # Counter for policy delay
        
        # Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Networks
        self.actor = ActorNetwork(
            state_dim, action_dim, action_bound,
            config.get('actor_hidden_sizes', [400, 300])
        ).to(self.device)
        
        self.actor_target = ActorNetwork(
            state_dim, action_dim, action_bound,
            config.get('actor_hidden_sizes', [400, 300])
        ).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        
        # Critic networks (twin networks for TD3)
        self.critic_1 = CriticNetwork(
            state_dim, action_dim,
            config.get('critic_hidden_sizes', [400, 300])
        ).to(self.device)
        
        self.critic_2 = CriticNetwork(
            state_dim, action_dim,
            config.get('critic_hidden_sizes', [400, 300])
        ).to(self.device)
        
        self.critic_target_1 = CriticNetwork(
            state_dim, action_dim,
            config.get('critic_hidden_sizes', [400, 300])
        ).to(self.device)
        self.critic_target_1.load_state_dict(self.critic_1.state_dict())
        
        self.critic_target_2 = CriticNetwork(
            state_dim, action_dim,
            config.get('critic_hidden_sizes', [400, 300])
        ).to(self.device)
        self.critic_target_2.load_state_dict(self.critic_2.state_dict())
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic_1_optimizer = optim.Adam(self.critic_1.parameters(), lr=self.critic_lr)
        self.critic_2_optimizer = optim.Adam(self.critic_2.parameters(), lr=self.critic_lr)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(config.get('buffer_size', 1000000))
        
        # Noise for exploration
        self.exploration_noise = GaussianNoise(
            size=action_dim,
            std_dev=config.get('exploration_noise_std', 0.1)
        )
    
    def get_action(self, state, add_noise=True):
        """
        Get action from policy with optional exploration noise
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action = self.actor(state_tensor).cpu().numpy()[0]
        
        if add_noise:
            noise = self.exploration_noise.sample()
            action = np.clip(action + noise, -self.action_bound, self.action_bound)
        
        return action
    
    def train(self):
        """
        Train TD3 agent
        """
        if len(self.replay_buffer) < self.batch_size:
            return {}
        
        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).unsqueeze(1).to(self.device)
        
        # Select next actions with added noise (for target policy smoothing)
        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            
            # Add noise to target actions
            noise = torch.FloatTensor(np.random.normal(0, self.policy_noise, size=(self.batch_size, self.action_dim))).to(self.device)
            noise = noise.clamp(-self.noise_clip, self.noise_clip)
            
            next_actions = next_actions + noise
            next_actions = next_actions.clamp(-self.action_bound, self.action_bound)
            
            # Target Q-values using minimum of both critics (clipped double Q-learning)
            target_q1 = self.critic_target_1(next_states, next_actions)
            target_q2 = self.critic_target_2(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2)
            
            target_q = rewards + (self.gamma * target_q * ~dones)
        
        # Critic loss (using both critics)
        current_q1 = self.critic_1(states, actions)
        current_q2 = self.critic_2(states, actions)
        
        critic_1_loss = nn.MSELoss()(current_q1, target_q)
        critic_2_loss = nn.MSELoss()(current_q2, target_q)
        
        # Update critics
        self.critic_1_optimizer.zero_grad()
        critic_1_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_1.parameters(), 1.0)
        self.critic_1_optimizer.step()
        
        self.critic_2_optimizer.zero_grad()
        critic_2_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_2.parameters(), 1.0)
        self.critic_2_optimizer.step()
        
        # Delayed policy updates
        self.total_it += 1
        
        if self.total_it % self.policy_freq == 0:
            # Actor update
            actor_actions = self.actor(states)
            actor_loss = -self.critic_1(states, actor_actions).mean()
            
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_optimizer.step()
            
            # Soft update target networks
            self._soft_update_targets()
            
            return {
                'actor_loss': actor_loss.item(),
                'critic_1_loss': critic_1_loss.item(),
                'critic_2_loss': critic_2_loss.item()
            }
        else:
            return {
                'critic_1_loss': critic_1_loss.item(),
                'critic_2_loss': critic_2_loss.item()
            }
    
    def _soft_update_targets(self):
        """Soft update target networks"""
        # Update actor target
        for target_param, param in zip(self.actor_target.parameters(), self.actor.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
        
        # Update critic targets
        for target_param, param in zip(self.critic_target_1.parameters(), self.critic_1.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
        
        for target_param, param in zip(self.critic_target_2.parameters(), self.critic_2.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )

class GaussianNoise:
    """
    Simple Gaussian noise for exploration
    """
    def __init__(self, size, std_dev, seed=42):
        self.size = size
        self.std_dev = std_dev
        np.random.seed(seed)
    
    def sample(self):
        """Generate noise sample"""
        return np.random.normal(scale=self.std_dev, size=self.size)

def create_td3_config():
    """
    Configuration for TD3 agent
    """
    return {
        'actor_lr': 1e-4,
        'critic_lr': 1e-3,
        'gamma': 0.99,
        'tau': 0.005,
        'batch_size': 100,
        'buffer_size': 100000,
        'policy_noise': 0.2,
        'noise_clip': 0.5,
        'policy_freq': 2,
        'exploration_noise_std': 0.1,
        'actor_hidden_sizes': [256, 256],
        'critic_hidden_sizes': [256, 256]
    }
```

### Soft Actor-Critic (SAC) for Maximum Entropy RL

```python
class SACAgent:
    """
    Soft Actor-Critic agent implementation
    Maximizes expected reward plus entropy of the policy
    """
    def __init__(self, state_dim, action_dim, action_bound, config):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.action_bound = action_bound
        
        # SAC-specific hyperparameters
        self.actor_lr = config.get('actor_lr', 3e-4)
        self.critic_lr = config.get('critic_lr', 3e-4)
        self.alpha_lr = config.get('alpha_lr', 3e-4)  # Learning rate for temperature parameter
        self.gamma = config.get('gamma', 0.99)
        self.tau = config.get('tau', 0.005)
        self.batch_size = config.get('batch_size', 256)
        self.target_entropy = config.get('target_entropy', -action_dim)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize networks
        self.actor = StochasticActorNetwork(
            state_dim, action_dim, action_bound,
            config.get('actor_hidden_sizes', [256, 256])
        ).to(self.device)
        
        self.critic_1 = CriticNetwork(
            state_dim, action_dim,
            config.get('critic_hidden_sizes', [256, 256])
        ).to(self.device)
        
        self.critic_2 = CriticNetwork(
            state_dim, action_dim,
            config.get('critic_hidden_sizes', [256, 256])
        ).to(self.device)
        
        self.critic_target_1 = CriticNetwork(
            state_dim, action_dim,
            config.get('critic_hidden_sizes', [256, 256])
        ).to(self.device)
        self.critic_target_1.load_state_dict(self.critic_1.state_dict())
        
        self.critic_target_2 = CriticNetwork(
            state_dim, action_dim,
            config.get('critic_hidden_sizes', [256, 256])
        ).to(self.device)
        self.critic_target_2.load_state_dict(self.critic_2.state_dict())
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=self.actor_lr)
        self.critic_1_optimizer = optim.Adam(self.critic_1.parameters(), lr=self.critic_lr)
        self.critic_2_optimizer = optim.Adam(self.critic_2.parameters(), lr=self.critic_lr)
        
        # Automatic entropy tuning
        self.alpha = config.get('alpha', 0.2)  # Temperature parameter
        self.log_alpha = torch.log(torch.tensor(self.alpha)).to(self.device)
        self.log_alpha.requires_grad_(True)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=self.alpha_lr)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(config.get('buffer_size', 1000000))
    
    def get_action(self, state, deterministic=False):
        """
        Get action from stochastic policy
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action, _ = self.actor.sample(state_tensor)
        
        if deterministic:
            action = self.actor.forward(state_tensor)  # Mean action
        
        return action.cpu().numpy()[0]
    
    def train(self):
        """
        Train SAC agent
        """
        if len(self.replay_buffer) < self.batch_size:
            return {}
        
        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.BoolTensor(dones).unsqueeze(1).to(self.device)
        
        # Alpha (temperature) parameter
        alpha = self.log_alpha.exp().item()
        
        # Critic update
        with torch.no_grad():
            # Sample next action from target policy
            next_actions, next_log_probs = self.actor.sample(next_states)
            
            # Calculate target Q-values using minimum
            target_q1 = self.critic_target_1(next_states, next_actions)
            target_q2 = self.critic_target_2(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2)
            
            # Subtract entropy term for target
            target_q = rewards + (self.gamma * target_q - alpha * next_log_probs) * ~dones
        
        # Current Q-values
        current_q1 = self.critic_1(states, actions)
        current_q2 = self.critic_2(states, actions)
        
        # Critic losses
        critic_1_loss = nn.MSELoss()(current_q1, target_q)
        critic_2_loss = nn.MSELoss()(current_q2, target_q)
        
        # Update critics
        self.critic_1_optimizer.zero_grad()
        critic_1_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_1.parameters(), 1.0)
        self.critic_1_optimizer.step()
        
        self.critic_2_optimizer.zero_grad()
        critic_2_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_2.parameters(), 1.0)
        self.critic_2_optimizer.step()
        
        # Actor update
        sampled_actions, log_probs = self.actor.sample(states)
        q1 = self.critic_1(states, sampled_actions)
        q2 = self.critic_2(states, sampled_actions)
        q_min = torch.min(q1, q2)
        
        # Actor loss: expectimax under current policy minus entropy
        actor_loss = (alpha * log_probs - q_min).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()
        
        # Update temperature parameter (if using automatic entropy tuning)
        if self.log_alpha.requires_grad:
            alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
            
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            alpha = self.log_alpha.exp().item()
        
        # Soft update target networks
        self._soft_update_targets()
        
        return {
            'actor_loss': actor_loss.item(),
            'critic_1_loss': critic_1_loss.item(),
            'critic_2_loss': critic_2_loss.item(),
            'alpha': alpha,
            'alpha_loss': alpha_loss.item() if self.log_alpha.requires_grad else 0.0
        }
    
    def _soft_update_targets(self):
        """Soft update target networks"""
        for target_param, param in zip(self.critic_target_1.parameters(), self.critic_1.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
        
        for target_param, param in zip(self.critic_target_2.parameters(), self.critic_2.parameters()):
            target_param.data.copy_(
                self.tau * param.data + (1 - self.tau) * target_param.data
            )
    
    def save_model(self, filepath):
        """Save model parameters"""
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_1_state_dict': self.critic_1.state_dict(),
            'critic_2_state_dict': self.critic_2.state_dict(),
            'critic_target_1_state_dict': self.critic_target_1.state_dict(),
            'critic_target_2_state_dict': self.critic_target_2.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_1_optimizer_state_dict': self.critic_1_optimizer.state_dict(),
            'critic_2_optimizer_state_dict': self.critic_2_optimizer.state_dict(),
            'log_alpha': self.log_alpha,
            'alpha_optimizer_state_dict': self.alpha_optimizer.state_dict()
        }, filepath)
    
    def load_model(self, filepath):
        """Load model parameters"""
        checkpoint = torch.load(filepath)
        
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic_1.load_state_dict(checkpoint['critic_1_state_dict'])
        self.critic_2.load_state_dict(checkpoint['critic_2_state_dict'])
        self.critic_target_1.load_state_dict(checkpoint['critic_target_1_state_dict'])
        self.critic_target_2.load_state_dict(checkpoint['critic_target_2_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        self.critic_1_optimizer.load_state_dict(checkpoint['critic_1_optimizer_state_dict'])
        self.critic_2_optimizer.load_state_dict(checkpoint['critic_2_optimizer_state_dict'])
        
        self.log_alpha = checkpoint['log_alpha']
        self.alpha_optimizer.load_state_dict(checkpoint['alpha_optimizer_state_dict'])

class StochasticActorNetwork(nn.Module):
    """
    Stochastic actor network for SAC
    Outputs mean and std of Gaussian policy
    """
    def __init__(self, state_dim, action_dim, action_bound, hidden_sizes=[256, 256]):
        super(StochasticActorNetwork, self).__init__()
        
        self.fc_layers = nn.ModuleList()
        prev_size = state_dim
        
        for hidden_size in hidden_sizes:
            self.fc_layers.append(nn.Linear(prev_size, hidden_size))
            self.fc_layers.append(nn.ReLU())
            prev_size = hidden_size
        
        # Mean and log_std outputs
        self.mean_layer = nn.Linear(prev_size, action_dim)
        self.log_std_layer = nn.Linear(prev_size, action_dim)
        
        # Initialize layers
        for layer in self.fc_layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.constant_(layer.bias, 0.0)
        
        # Initialize output layers with smaller weights
        nn.init.uniform_(self.mean_layer.weight, -3e-3, 3e-3)
        nn.init.constant_(self.mean_layer.bias, 0.0)
        
        nn.init.uniform_(self.log_std_layer.weight, -3e-3, 3e-3)
        nn.init.constant_(self.log_std_layer.bias, 0.0)
        
        self.action_bound = action_bound
        self.min_log_std = -20
        self.max_log_std = 2
    
    def forward(self, state):
        """
        Forward pass - returns mean of action distribution
        """
        x = state
        for layer in self.fc_layers:
            x = layer(x)
        
        mean = torch.tanh(self.mean_layer(x)) * self.action_bound
        return mean
    
    def sample(self, state):
        """
        Sample action from current policy and return log probability
        """
        x = state
        for layer in self.fc_layers:
            x = layer(x)
        
        mean = torch.tanh(self.mean_layer(x)) * self.action_bound
        log_std = torch.clamp(self.log_std_layer(x), self.min_log_std, self.max_log_std)
        std = torch.exp(log_std)
        
        # Sample from Gaussian
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()  # Reparameterization trick
        y_t = torch.tanh(x_t)
        action = y_t * self.action_bound
        
        # Calculate log probability with change of variable formula
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log((1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        
        return action, log_prob

def create_sac_config():
    """
    Configuration for SAC agent
    """
    return {
        'actor_lr': 3e-4,
        'critic_lr': 3e-4,
        'alpha_lr': 3e-4,
        'gamma': 0.99,
        'tau': 0.005,
        'batch_size': 256,
        'buffer_size': 1000000,
        'target_entropy': None,  # Will be calculated as -action_dim if None
        'alpha': 0.2,
        'actor_hidden_sizes': [256, 256],
        'critic_hidden_sizes': [256, 256]
    }
```

## Curriculum Learning for Complex Behaviors

### Progressive Skill Acquisition

```python
class CurriculumLearningScheduler:
    """
    Manages curriculum learning from simple to complex behaviors
    """
    def __init__(self, tasks_order, difficulty_schedule):
        self.tasks_order = tasks_order  # Order of tasks
        self.difficulty_schedule = difficulty_schedule  # Schedule for increasing difficulty
        self.current_task_index = 0
        self.current_difficulty = 0
        self.performance_history = {}
        self.task_thresholds = {}
        
        # Initialize task thresholds
        for task in tasks_order:
            self.performance_history[task] = deque(maxlen=100)
            self.task_thresholds[task] = difficulty_schedule[task].get('initial_threshold', 0.5)
    
    def evaluate_task_performance(self, task_name, episode_rewards, success_rate=None):
        """
        Evaluate performance on current task
        """
        # Calculate average performance
        avg_reward = np.mean(episode_rewards)
        
        # Update performance history
        self.performance_history[task_name].append(avg_reward)
        
        # Calculate moving average
        if len(self.performance_history[task_name]) >= 10:
            moving_avg = np.mean(list(self.performance_history[task_name])[-10:])
            
            if self._should_advance_task(task_name, moving_avg):
                self.advance_to_next_task()
                return True  # Ready to advance
        
        return False
    
    def _should_advance_task(self, task_name, moving_avg):
        """
        Determine if performance is good enough to advance
        """
        threshold = self.task_thresholds[task_name]
        recent_successes = sum(1 for perf in list(self.performance_history[task_name])[-5:] 
                              if perf >= threshold)
        
        return recent_successes >= 4  # 4 out of 5 recent episodes above threshold
    
    def advance_to_next_task(self):
        """
        Advance to next task in curriculum
        """
        if self.current_task_index < len(self.tasks_order) - 1:
            self.current_task_index += 1
            print(f"Advancing to next task: {self.tasks_order[self.current_task_index]}")
        
    def get_current_task(self):
        """
        Get current task name
        """
        return self.tasks_order[self.current_task_index]
    
    def get_task_config(self, task_name=None):
        """
        Get configuration for current or specified task
        """
        if task_name is None:
            task_name = self.get_current_task()
        
        return self.difficulty_schedule.get(task_name, {})

class LocomotionCurriculum:
    """
    Curriculum learning for humanoid locomotion
    """
    def __init__(self):
        self.curriculum_tasks = [
            'balance_still',      # Stand still
            'balance_sway',       # Gentle balance sway
            'step_forward',       # Single step forward
            'step_backward',      # Single step backward
            'lateral_step',       # Step sideways
            'turn_in_place',      # Turn left/right
            'walk_basic',         # Basic walking
            'walk_speed',         # Walk at different speeds
            'walk_turn',          # Walk while turning
            'walk_uneven',        # Walk on uneven terrain
            'walk_obstacles',     # Walk over obstacles
            'walk_dynamic',       # Walk with dynamic obstacles
            'run_basic',          # Basic running
            'jump_small',         # Small jumps
            'jump_over_obstacle', # Jump over obstacles
            'complex_locomotion'  # Complex combined movements
        ]
        
        self.task_specifications = {
            'balance_still': {
                'reward_function': self._balance_still_reward,
                'termination_conditions': ['fall'],
                'difficulty_params': {
                    'com_stability_threshold': 0.1,
                    'base_termination_threshold': 0.3
                }
            },
            'balance_sway': {
                'reward_function': self._balance_sway_reward,
                'termination_conditions': ['excessive_sway', 'fall'],
                'difficulty_params': {
                    'max_sway_distance': 0.2,
                    'sway_frequency': 0.5,
                    'com_stability_threshold': 0.15
                }
            },
            'step_forward': {
                'reward_function': self._step_forward_reward,
                'termination_conditions': ['fall', 'excessive_energy'],
                'difficulty_params': {
                    'step_distance': 0.1,
                    'step_height': 0.05,
                    'step_accuracy_threshold': 0.05
                }
            },
            'walk_basic': {
                'reward_function': self._basic_walk_reward,
                'termination_conditions': ['fall', 'drifting', 'stuck'],
                'difficulty_params': {
                    'walk_distance': 1.0,
                    'forward_velocity': 0.2,
                    'stability_threshold': 0.08
                }
            },
            'walk_uneven': {
                'reward_function': self._walk_uneven_reward,
                'termination_conditions': ['fall', 'excessive_slip'],
                'difficulty_params': {
                    'terrain_roughness': 0.05,
                    'height_variation': 0.02,
                    'friction_variance': 0.1
                }
            }
        }
    
    def _balance_still_reward(self, state, action, next_state):
        """
        Reward function for balance still task
        """
        reward = 0.0
        
        # Stability reward (higher for keeping CoM centered)
        com_pos = next_state['com_position']
        stability_penalty = -10.0 * (com_pos[0]**2 + com_pos[1]**2)
        reward += stability_penalty
        
        # Upright orientation reward
        orientation = next_state['orientation']  # [roll, pitch, yaw]
        upright_penalty = -50.0 * (orientation[0]**2 + orientation[1]**2)  # Penalize roll and pitch
        reward += upright_penalty
        
        # Small action penalty (encourage minimal control effort)
        action_penalty = -0.1 * np.sum(np.square(action))
        reward += action_penalty
        
        # Positive reward for staying upright
        reward += 1.0
        
        return reward
    
    def _balance_sway_reward(self, state, action, next_state, desired_sway_pos):
        """
        Reward function for balance sway task
        """
        reward = 0.0
        
        # Track desired sway position
        com_pos = next_state['com_position']
        sway_error = np.linalg.norm(com_pos[:2] - desired_sway_pos[:2])
        sway_reward = -sway_error  # Negative error = higher reward
        reward += sway_reward * 10.0
        
        # Maintain upright posture
        orientation = next_state['orientation']
        upright_penalty = -50.0 * (orientation[0]**2 + orientation[1]**2)
        reward += upright_penalty
        
        # Action efficiency
        action_penalty = -0.1 * np.sum(np.square(action))
        reward += action_penalty
        
        # Time bonus for continuing
        reward += 0.1
        
        return reward
    
    def _step_forward_reward(self, state, action, next_state, target_position):
        """
        Reward function for stepping forward
        """
        reward = 0.0
        
        # Get current position
        current_pos = next_state['com_position']
        
        # Progress toward target
        progress = target_position[0] - current_pos[0]  # Assuming forward is +ve X
        reward += progress * 10.0 if progress > 0 else 0.0
        
        # Proximity to target
        distance_to_target = np.linalg.norm(current_pos - target_position)
        proximity_bonus = 1.0 / (1.0 + distance_to_target)
        reward += proximity_bonus * 5.0
        
        # Maintain stability during step
        stability_penalty = -10.0 * (com_pos[1]**2 + com_pos[2]**2)  # Lateral and vertical stability
        reward += stability_penalty
        
        # Upright posture
        orientation = next_state['orientation']
        upright_penalty = -50.0 * (orientation[0]**2 + orientation[1]**2)
        reward += upright_penalty
        
        # Action smoothness
        action_penalty = -0.1 * np.sum(np.square(action))
        reward += action_penalty
        
        # Success reward if close to target
        if distance_to_target < 0.05:  # Within 5cm
            reward += 10.0
        
        return reward
    
    def _basic_walk_reward(self, state, action, next_state):
        """
        Reward function for basic walking
        """
        reward = 0.0
        
        # Forward velocity reward
        com_vel = next_state['com_velocity']
        forward_vel = com_vel[0]  # X component is forward
        if forward_vel > 0:
            reward += forward_vel * 10.0
        else:
            reward += forward_vel * 5.0  # Higher penalty for backward movement
        
        # Stability maintenance
        com_pos = next_state['com_position']
        stability_penalty = -20.0 * (com_pos[1]**2 + abs(com_pos[2] - 0.8))  # Lateral stability + height maintenance
        reward += stability_penalty
        
        # Upright posture
        orientation = next_state['orientation']
        upright_penalty = -100.0 * (orientation[0]**2 + orientation[1]**2)
        reward += upright_penalty
        
        # Smooth walking pattern
        # Reward for consistent gait
        if hasattr(self, 'previous_com_vel'):
            velocity_consistency = -5.0 * np.linalg.norm(com_vel - self.previous_com_vel)
            reward += velocity_consistency
        self.previous_com_vel = com_vel.copy()
        
        # Energy efficiency (penalize excessive joint velocities)
        joint_velocities = next_state.get('joint_velocities', np.zeros(len(action)))
        energy_penalty = -0.05 * np.sum(np.square(joint_velocities))
        reward += energy_penalty
        
        # Action smoothness
        action_penalty = -0.05 * np.sum(np.square(action))
        reward += action_penalty
        
        return reward
    
    def _walk_uneven_reward(self, state, action, next_state, terrain_map):
        """
        Reward function for walking on uneven terrain
        """
        reward = 0.0
        
        # Forward progress reward
        com_vel = next_state['com_velocity']
        forward_vel = com_vel[0]
        if forward_vel > 0:
            reward += forward_vel * 8.0
        else:
            reward += forward_vel * 3.0
        
        # Stability on uneven terrain
        com_pos = next_state['com_position']
        # Account for terrain height variation
        terrain_height_at_position = self._get_terrain_height(com_pos[0], com_pos[1], terrain_map)
        height_deviation = abs(com_pos[2] - terrain_height_at_position - self.robot_height_offset)
        stability_penalty = -15.0 * height_deviation
        reward += stability_penalty
        
        # Upright posture (still important on uneven terrain)
        orientation = next_state['orientation']
        upright_penalty = -80.0 * (orientation[0]**2 + orientation[1]**2)
        reward += upright_penalty
        
        # Foot-ground contact management
        # Reward for maintaining proper contact
        foot_contacts = next_state.get('foot_contacts', {})
        if foot_contacts.get('left', False) and foot_contacts.get('right', False):
            # Both feet on ground - stable but not dynamic
            reward += -2.0  # Slight penalty for double support during walking
        elif foot_contacts.get('left', False) or foot_contacts.get('right', False):
            # Single support - good for walking
            reward += 1.0
        
        # Energy efficiency (penalize excessive energy on difficult terrain)
        joint_velocities = next_state.get('joint_velocities', np.zeros(len(action)))
        energy_penalty = -0.08 * np.sum(np.square(joint_velocities))
        reward += energy_penalty
        
        # Adaptation to terrain (reward for adjusting gait appropriately)
        terrain_adaptation_reward = self._calculate_terrain_adaptation(
            com_pos, com_vel, foot_contacts, terrain_map
        )
        reward += terrain_adaptation_reward
        
        return reward
    
    def _get_terrain_height(self, x, y, terrain_map):
        """
        Get height of terrain at position (x, y)
        terrain_map: 2D array representing height field
        """
        # Convert world coordinates to map indices
        map_resolution = terrain_map.get('resolution', 0.05)  # meters per cell
        origin_x = terrain_map.get('origin_x', 0.0)
        origin_y = terrain_map.get('origin_y', 0.0)
        
        idx_x = int((x - origin_x) / map_resolution)
        idx_y = int((y - origin_y) / map_resolution)
        
        # Check bounds
        height_map = terrain_map['height_field']
        if 0 <= idx_x < height_map.shape[1] and 0 <= idx_y < height_map.shape[0]:
            return height_map[idx_y, idx_x]
        else:
            return 0.0  # Default height outside map
    
    def _calculate_terrain_adaptation(self, com_pos, com_vel, foot_contacts, terrain_map):
        """
        Calculate reward for proper terrain adaptation
        """
        adaptation_reward = 0.0
        
        # Check if robot adjusts stance width based on terrain roughness
        terrain_roughness = self._estimate_local_terrain_roughness(
            com_pos[0], com_pos[1], terrain_map
        )
        
        if terrain_roughness > 0.1:  # Rough terrain
            # Encourage wider stance for stability
            foot_separation = abs(com_pos[1] - 0.0)  # Simplified: measure foot position from center
            if foot_separation > 0.15:  # Wider stance on rough terrain
                adaptation_reward += 2.0
            else:
                adaptation_reward += -1.0  # Penalty for narrow stance on rough terrain
        
        # Check if robot adjusts step height appropriately
        terrain_variation = self._estimate_local_height_variation(
            com_pos[0], com_pos[1], terrain_map
        )
        
        if terrain_variation > 0.05:  # Significant height variation
            # Should have appropriate foot clearance
            left_foot_height = com_pos[2] + 0.05  # Simplified foot height
            right_foot_height = com_pos[2] + 0.05
            
            if min(left_foot_height, right_foot_height) > terrain_variation + 0.02:
                adaptation_reward += 1.5  # Adequate clearance
            else:
                adaptation_reward += -1.0  # Insufficient clearance
        
        return adaptation_reward
    
    def _estimate_local_terrain_roughness(self, x, y, terrain_map, neighborhood_size=3):
        """
        Estimate local terrain roughness around a point
        """
        height_map = terrain_map['height_field']
        map_resolution = terrain_map.get('resolution', 0.05)
        origin_x = terrain_map.get('origin_x', 0.0)
        origin_y = terrain_map.get('origin_y', 0.0)
        
        idx_x = int((x - origin_x) / map_resolution)
        idx_y = int((y - origin_y) / map_resolution)
        
        roughness = 0.0
        count = 0
        
        for dx in range(-neighborhood_size, neighborhood_size + 1):
            for dy in range(-neighborhood_size, neighborhood_size + 1):
                nx, ny = idx_x + dx, idx_y + dy
                if 0 <= nx < height_map.shape[1] and 0 <= ny < height_map.shape[0]:
                    height = height_map[ny, nx]
                    # Calculate height differences with neighbors
                    for ndx in [-1, 1, 0]:
                        for ndy in [-1, 1, 0]:
                            if ndx == 0 and ndy == 0:
                                continue
                            nnx, nny = nx + ndx, ny + ndy
                            if 0 <= nnx < height_map.shape[1] and 0 <= nny < height_map.shape[0]:
                                neighbor_height = height_map[nny, nnx]
                                roughness += abs(height - neighbor_height)
                                count += 1
        
        if count > 0:
            roughness = roughness / count
        return roughness

class AdaptiveDifficultyManager:
    """
    Dynamically adjusts task difficulty based on performance
    """
    def __init__(self):
        self.level_history = {
            'success_rate': deque(maxlen=20),
            'episode_length': deque(maxlen=20),
            'reward_per_step': deque(maxlen=20),
            'stability_metrics': deque(maxlen=20)
        }
        
        self.difficulty_levels = {
            'beginner': {
                'reward_scaling': 1.0,
                'termination_thresholds': {'fall_angle': 0.3, 'drift_distance': 0.5},
                'action_noise': 0.1
            },
            'intermediate': {
                'reward_scaling': 1.2,
                'termination_thresholds': {'fall_angle': 0.2, 'drift_distance': 0.3},
                'action_noise': 0.05
            },
            'advanced': {
                'reward_scaling': 1.5,
                'termination_thresholds': {'fall_angle': 0.15, 'drift_distance': 0.2},
                'action_noise': 0.02
            },
            'expert': {
                'reward_scaling': 2.0,
                'termination_thresholds': {'fall_angle': 0.1, 'drift_distance': 0.1},
                'action_noise': 0.01
            }
        }
        
        self.current_level = 'beginner'
    
    def evaluate_performance(self, episode_results):
        """
        Evaluate performance and adjust difficulty
        """
        success_rate = episode_results.get('success_rate', 0.0)
        avg_reward = episode_results.get('avg_reward', 0.0)
        episode_length = episode_results.get('episode_length', 0)
        stability_score = episode_results.get('stability_score', 0.0)
        
        # Store results
        self.level_history['success_rate'].append(success_rate)
        self.level_history['episode_length'].append(episode_length)
        self.level_history['reward_per_step'].append(avg_reward / max(episode_length, 1))
        self.level_history['stability_metrics'].append(stability_score)
        
        # Check if ready to advance
        if self._should_advance_level():
            self._increase_difficulty()
        elif self._should_decrease_difficulty():
            self._decrease_difficulty()
        
        return self.current_level
    
    def _should_advance_level(self):
        """
        Check if performance warrants advancing difficulty
        """
        if len(self.level_history['success_rate']) < 10:
            return False
        
        recent_success = np.mean(list(self.level_history['success_rate'])[-5:])
        recent_stability = np.mean(list(self.level_history['stability_metrics'])[-5:])
        
        # Require high success rate and good stability to advance
        return recent_success > 0.9 and recent_stability > 0.8
    
    def _should_decrease_difficulty(self):
        """
        Check if performance warrants decreasing difficulty
        """
        if len(self.level_history['success_rate']) < 10:
            return False
        
        recent_success = np.mean(list(self.level_history['success_rate'])[-5:])
        
        # If consistently failing, decrease difficulty
        return recent_success < 0.3
    
    def _increase_difficulty(self):
        """
        Increase task difficulty
        """
        levels = list(self.difficulty_levels.keys())
        current_idx = levels.index(self.current_level)
        
        if current_idx < len(levels) - 1:
            self.current_level = levels[current_idx + 1]
            print(f"Increasing difficulty to: {self.current_level}")
    
    def _decrease_difficulty(self):
        """
        Decrease task difficulty
        """
        levels = list(self.difficulty_levels.keys())
        current_idx = levels.index(self.current_level)
        
        if current_idx > 0:
            self.current_level = levels[current_idx - 1]
            print(f"Decreasing difficulty to: {self.current_level}")
    
    def get_parameters_for_level(self, level=None):
        """
        Get parameters for current or specified difficulty level
        """
        if level is None:
            level = self.current_level
        
        return self.difficulty_levels[level]

def demonstrate_curriculum_learning():
    """
    Demonstrate curriculum learning for humanoid locomotion
    """
    print("Demonstrating Curriculum Learning for Humanoid Locomotion...")
    
    # Define curriculum tasks and schedule
    curriculum = LocomotionCurriculum()
    
    curriculum_tasks = [
        'balance_still',
        'step_forward', 
        'walk_basic',
        'walk_uneven'
    ]
    
    difficulty_schedule = {
        'balance_still': {
            'duration': 50000,
            'initial_threshold': 0.7,
            'difficulty_increase_rate': 0.01
        },
        'step_forward': {
            'duration': 100000,
            'initial_threshold': 0.6,
            'difficulty_increase_rate': 0.005
        },
        'walk_basic': {
            'duration': 200000,
            'initial_threshold': 0.5,
            'difficulty_increase_rate': 0.002
        },
        'walk_uneven': {
            'duration': 300000,
            'initial_threshold': 0.4,
            'difficulty_increase_rate': 0.001
        }
    }
    
    curriculum_scheduler = CurriculumLearningScheduler(
        curriculum_tasks, 
        difficulty_schedule
    )
    
    # Create adaptive difficulty manager
    difficulty_manager = AdaptiveDifficultyManager()
    
    print(f"\nCurriculum Learning Initialized:")
    print(f"  Tasks: {curriculum_tasks}")
    print(f"  Current task: {curriculum_scheduler.get_current_task()}")
    print(f"  Current difficulty: {difficulty_manager.current_level}")
    
    # Define reward function for current task
    current_task = curriculum_scheduler.get_current_task()
    reward_function = curriculum.task_specifications[current_task]['reward_function']
    
    print(f"\nTask specification for '{current_task}':")
    print(f"  Reward function: {reward_function.__name__}")
    print(f"  Termination conditions: {curriculum.task_specifications[current_task]['termination_conditions']}")
    
    # Show how difficulty parameters change
    task_config = curriculum_scheduler.get_task_config()
    print(f"  Difficulty parameters: {task_config}")
    
    # Demonstrate performance evaluation
    mock_episode_results = {
        'success_rate': 0.85,
        'avg_reward': 45.2,
        'episode_length': 200,
        'stability_score': 0.88
    }
    
    new_level = difficulty_manager.evaluate_performance(mock_episode_results)
    print(f"\nPerformance evaluation:")
    print(f"  Success rate: {mock_episode_results['success_rate']}")
    print(f"  Stability score: {mock_episode_results['stability_score']}")
    print(f"  New difficulty level: {new_level}")
    
    # Show parameters for current level
    level_params = difficulty_manager.get_parameters_for_level()
    print(f"  Parameters for {new_level}:")
    print(f"    Reward scaling: {level_params['reward_scaling']}")
    print(f"    Termination thresholds: {level_params['termination_thresholds']}")
    print(f"    Action noise: {level_params['action_noise']}")

demonstrate_curriculum_learning()
```

## Sim-to-Real Transfer in Reinforcement Learning

### Domain Randomization and Transfer Techniques

```python
class DomainRandomization:
    """
    Domain randomization for improving sim-to-real transfer
    """
    def __init__(self, simulation_params):
        self.sim_params = simulation_params
        self.randomization_ranges = self._define_randomization_ranges()
        
    def _define_randomization_ranges(self):
        """
        Define ranges for randomizing simulation parameters
        """
        return {
            'robot_parameters': {
                'mass': (0.8, 1.2),  # 20% mass variation
                'com_offset': (0.01, 0.05),  # COM offset up to 5cm
                'inertia': (0.9, 1.1),  # 10% inertia variation
                'joint_friction': (0.0, 0.1),  # Friction coefficient
                'joint_damping': (0.8, 1.2)  # Damping coefficient variation
            },
            'environment_parameters': {
                'gravity': (9.7, 9.9),  # Gravity range
                'friction': (0.3, 0.9),  # Ground friction
                'restitution': (0.0, 0.3),  # Bounce properties
                'wind_force': (0.0, 10.0), # Wind disturbances
                'lighting': (0.5, 1.5)  # Lighting intensity
            },
            'sensor_parameters': {
                'noise_std': (0.001, 0.01),  # Sensor noise
                'bias_range': (-0.005, 0.005),  # Sensor bias
                'delay_range': (0.0, 0.02),  # Sensor delay (0-20ms)
                'dropout_probability': (0.0, 0.1)  # Sensor dropout chance
            },
            'actuator_parameters': {
                'max_torque': (0.8, 1.0),  # Torque scaling
                'control_delay': (0.001, 0.01),  # Control delay
                'force_noise': (0.9, 1.1),  # Force sensing noise
                'position_accuracy': (0.95, 1.05)  # Position accuracy
            }
        }
    
    def randomize_simulation(self):
        """
        Apply randomization to simulation parameters
        """
        randomized_params = {}
        
        # Randomize robot parameters
        for param_name, (min_val, max_val) in self.randomization_ranges['robot_parameters'].items():
            if param_name == 'mass':
                # Uniform randomization
                scale_factor = np.random.uniform(min_val, max_val)
                for link_name in self.sim_params['robot_masses']:
                    randomized_params[f'{link_name}_mass'] = self.sim_params['robot_masses'][link_name] * scale_factor
            elif param_name == 'com_offset':
                offset = np.random.uniform(-max_val, max_val, 3)
                randomized_params['com_offset'] = offset
            elif param_name == 'joint_friction':
                friction_coef = np.random.uniform(min_val, max_val)
                randomized_params['joint_friction'] = friction_coef
            elif param_name == 'joint_damping':
                scale = np.random.uniform(min_val, max_val)
                randomized_params['joint_damping_scale'] = scale
        
        # Randomize environment parameters
        for param_name, (min_val, max_val) in self.randomization_ranges['environment_parameters'].items():
            if param_name == 'gravity':
                gravity_magnitude = np.random.uniform(min_val, max_val)
                randomized_params['gravity'] = np.array([0, 0, -gravity_magnitude])
            elif param_name == 'friction':
                friction = np.random.uniform(min_val, max_val)
                randomized_params['ground_friction'] = friction
            elif param_name == 'wind_force':
                wind_force = np.random.uniform(0, max_val)
                wind_direction = np.random.uniform(0, 2*np.pi)
                wind_vector = wind_force * np.array([np.cos(wind_direction), np.sin(wind_direction), 0])
                randomized_params['wind_force'] = wind_vector
        
        # Randomize sensor parameters
        for param_name, (min_val, max_val) in self.randomization_ranges['sensor_parameters'].items():
            if param_name == 'noise_std':
                noise_level = np.random.uniform(min_val, max_val)
                randomized_params['sensor_noise_std'] = noise_level
            elif param_name == 'bias_range':
                bias = np.random.uniform(min_val, max_val)
                randomized_params['sensor_bias'] = bias
            elif param_name == 'delay_range':
                delay = np.random.uniform(min_val, max_val)
                randomized_params['sensor_delay'] = delay
        
        # Randomize actuator parameters
        for param_name, (min_val, max_val) in self.randomization_ranges['actuator_parameters'].items():
            if param_name == 'max_torque':
                torque_scale = np.random.uniform(min_val, max_val)
                randomized_params['torque_scale'] = torque_scale
            elif param_name == 'control_delay':
                delay = np.random.uniform(min_val, max_val)
                randomized_params['control_delay'] = delay
        
        return randomized_params
    
    def randomize_dynamics(self, robot_model):
        """
        Apply dynamic randomization to robot model parameters
        """
        # Randomize masses
        for i in range(robot_model.num_links):
            original_mass = robot_model.get_link_mass(i)
            mass_scale = np.random.uniform(0.9, 1.1)  # ±10% variation
            robot_model.set_link_mass(i, original_mass * mass_scale)
        
        # Randomize inertias
        for i in range(robot_model.num_links):
            original_inertia = robot_model.get_link_inertia(i)
            inertia_scale = np.random.uniform(0.9, 1.1)
            robot_model.set_link_inertia(i, original_inertia * inertia_scale)
        
        # Randomize joint properties
        for i in range(robot_model.num_joints):
            # Friction
            friction_base = robot_model.get_joint_friction(i)
            friction_variation = np.random.uniform(0.0, 0.1)
            robot_model.set_joint_friction(i, friction_base + friction_variation)
            
            # Damping
            damping_base = robot_model.get_joint_damping(i)
            damping_scale = np.random.uniform(0.8, 1.2)
            robot_model.set_joint_damping(i, damping_base * damping_scale)

class SystemIdentification:
    """
    System identification for sim-to-real transfer
    """
    def __init__(self):
        self.model_parameters = {}
        self.identified_params = {}
        self.parameter_bounds = {}
    
    def collect_system_data(self, robot, trajectories):
        """
        Collect system identification data from real robot
        """
        system_data = {
            'inputs': [],      # Joint torques/commands
            'outputs': [],     # Joint positions/velocities
            'states': [],      # Full robot states
            'disturbances': [] # Estimated disturbances
        }
        
        for trajectory in trajectories:
            for step in trajectory:
                system_data['inputs'].append(step['actions'])
                system_data['outputs'].append(step['joint_positions'])
                system_data['states'].append(step['full_state'])
                
                # Calculate disturbances by comparing model predictions to actual
                predicted_state = self._predict_state(
                    step['previous_state'], step['actions']
                )
                actual_state = step['full_state']
                disturbance = actual_state - predicted_state
                system_data['disturbances'].append(disturbance)
        
        return system_data
    
    def identify_dynamics(self, system_data):
        """
        Identify system dynamics parameters using collected data
        """
        # Use least squares or other system identification techniques
        # For simplicity, we'll use a black-box approach with neural networks
        
        # Prepare data
        inputs = np.array(system_data['inputs'])
        outputs = np.array(system_data['outputs'])
        states = np.array(system_data['states'])
        disturbances = np.array(system_data['disturbances'])
        
        # Simple approach: fit a neural network to predict next state
        self.dynamics_model = self._train_dynamics_model(
            inputs, states, outputs
        )
        
        # Extract identified parameters
        self.identified_params = self._extract_parameters()
        
        return self.identified_params
    
    def _train_dynamics_model(self, inputs, states, outputs):
        """
        Train dynamics model to predict robot behavior
        """
        # Create a simple neural network model
        import torch
        import torch.nn as nn
        
        class DynamicsNet(nn.Module):
            def __init__(self, state_dim, action_dim):
                super(DynamicsNet, self).__init__()
                self.net = nn.Sequential(
                    nn.Linear(state_dim + action_dim, 128),
                    nn.ReLU(),
                    nn.Linear(128, 64),
                    nn.ReLU(),
                    nn.Linear(64, state_dim)
                )
            
            def forward(self, state, action):
                combined = torch.cat([state, action], dim=-1)
                return self.net(combined)
        
        # Train the model (simplified implementation)
        # In practice, you'd use the collected data to train this model
        state_dim = states.shape[1]
        action_dim = inputs.shape[1]
        
        model = DynamicsNet(state_dim, action_dim)
        return model
    
    def adapt_simulation_parameters(self, identified_params):
        """
        Adapt simulation parameters to match real system
        """
        param_adaptations = {}
        
        # Adapt mass parameters
        if 'link_masses' in identified_params:
            for link_id, real_mass in identified_params['link_masses'].items():
                sim_mass = self.sim_params.get(link_id + '_mass', 1.0)
                adaptation = real_mass / sim_mass
                param_adaptations[f'{link_id}_mass_adaptation'] = adaptation
        
        # Adapt friction parameters
        if 'friction_params' in identified_params:
            for joint_id, real_friction in identified_params['friction_params'].items():
                sim_friction = self.sim_params.get(f'{joint_id}_friction', 0.0)
                adaptation = real_friction - sim_friction
                param_adaptations[f'{joint_id}_friction_adaptation'] = adaptation
        
        # Apply adaptations to simulation
        self._apply_param_adaptations(param_adaptations)
        
        return param_adaptations
    
    def _extract_parameters(self):
        """
        Extract identified parameters from trained model
        """
        # This would analyze the trained dynamics model to extract meaningful parameters
        # For now, return a placeholder structure
        return {
            'link_masses': {},
            'link_inertias': {},
            'joint_friction': {},
            'joint_damping': {},
            'actuator_dynamics': {},
            'sensor_characteristics': {}
        }
    
    def _apply_param_adaptations(self, adaptations):
        """
        Apply parameter adaptations to simulation
        """
        for param_name, adaptation in adaptations.items():
            if param_name.endswith('_mass_adaptation'):
                link_name = param_name.replace('_mass_adaptation', '')
                original_value = self.sim_params[link_name + '_mass']
                self.sim_params[link_name + '_mass'] = original_value * adaptation
            elif param_name.endswith('_friction_adaptation'):
                joint_name = param_name.replace('_friction_adaptation', '')
                original_value = self.sim_params.get(joint_name + '_friction', 0.0)
                self.sim_params[joint_name + '_friction'] = original_value + adaptation

class SimToRealTransferAgent:
    """
    Agent designed for sim-to-real transfer
    """
    def __init__(self, config):
        self.config = config
        self.domain_randomizer = DomainRandomization(config['simulation_params'])
        self.system_identifier = SystemIdentification()
        
        # Policy networks (can be shared between sim and real)
        self.policy_network = self._create_policy_network()
        self.policy_network_sim = self._create_policy_network()
        
        # Adaptation networks for sim-to-real mapping
        self.sim2real_adaptation = self._create_adaptation_network()
        
        # Training history
        self.sim_performance_history = []
        self.real_performance_history = []
        
    def _create_policy_network(self):
        """
        Create policy network (shared between sim and real when possible)
        """
        # This would create a neural network based on config
        # Placeholder for actual network creation
        if self.config.get('use_shared_policy', True):
            return self._create_shared_policy()
        else:
            return {
                'sim_policy': self._create_specific_policy('sim'),
                'real_policy': self._create_specific_policy('real')
            }
    
    def _create_shared_policy(self):
        """
        Create policy that can work in both sim and real with minimal adaptation
        """
        # Neural network that takes in state and outputs actions
        import torch
        import torch.nn as nn
        
        class SharedPolicy(nn.Module):
            def __init__(self, state_dim, action_dim):
                super(SharedPolicy, self).__init__()
                self.layers = nn.Sequential(
                    nn.Linear(state_dim, 256),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(256, 256),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(256, 128),
                    nn.ReLU(),
                    nn.Linear(128, action_dim),
                    nn.Tanh()  # Constrain actions to [-1, 1]
                )
            
            def forward(self, state):
                return self.layers(state)
        
        return SharedPolicy(self.config['state_dim'], self.config['action_dim'])
    
    def _create_adaptation_network(self):
        """
        Create network to adapt sim states/observations to real equivalents
        """
        import torch
        import torch.nn as nn
        
        class AdaptationNet(nn.Module):
            def __init__(self, sim_state_dim, real_state_dim):
                super(AdaptationNet, self).__init__()
                self.adaptation_layers = nn.Sequential(
                    nn.Linear(sim_state_dim, 128),
                    nn.ReLU(),
                    nn.Linear(128, 128),
                    nn.ReLU(),
                    nn.Linear(128, real_state_dim)
                )
            
            def forward(self, sim_state):
                return self.adaptation_layers(sim_state)
        
        return AdaptationNet(
            self.config['sim_state_dim'], 
            self.config['real_state_dim']
        )
    
    def train_in_simulation(self, num_episodes, randomize=True):
        """
        Train policy in simulation with domain randomization
        """
        episode_rewards = []
        
        for episode in range(num_episodes):
            # Randomize simulation parameters
            if randomize:
                rand_params = self.domain_randomizer.randomize_simulation()
            
            # Initialize episode
            state = self.reset_simulation()
            total_reward = 0.0
            
            for step in range(self.config['max_episode_steps']):
                # Get action from policy
                action = self.get_action(state)
                
                # Execute action in randomized simulation
                next_state, reward, done, info = self.simulation_step(state, action)
                
                # Store experience
                self.store_experience(state, action, reward, next_state, done)
                
                # Update state
                state = next_state
                total_reward += reward
                
                if done:
                    break
            
            episode_rewards.append(total_reward)
            
            # Periodically evaluate performance
            if episode % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:])
                self.sim_performance_history.append(avg_reward)
                print(f"Episode {episode}: Avg Reward = {avg_reward:.3f}")
        
        return episode_rewards
    
    def adapt_to_real_world(self, real_trajectories, adaptation_episodes=1000):
        """
        Adapt learned simulation policy to real world using collected data
        """
        print("Adapting policy to real world...")
        
        # First, identify real system dynamics
        real_system_data = self.collect_system_data(real_trajectories)
        identified_params = self.system_identifier.identify_dynamics(real_system_data)
        
        # Adapt simulation parameters to match real system
        adaptations = self.system_identifier.adapt_simulation_parameters(identified_params)
        
        # Retrain adaptation network using real data
        self._train_adaptation_network(real_trajectories)
        
        # Fine-tune policy with real-world data and adaptation
        self._fine_tune_with_real_data(real_trajectories, adaptation_episodes)
        
        print("Policy adaptation completed!")
        return adaptations
    
    def _train_adaptation_network(self, real_trajectories):
        """
        Train the sim-to-real adaptation network
        """
        # Prepare data for training adaptation network
        sim_states = []
        real_states = []
        
        for trajectory in real_trajectories:
            for step in trajectory:
                # Get corresponding sim state for real state
                sim_state = self._get_similar_state(step['real_state'])
                sim_states.append(sim_state)
                real_states.append(step['real_state'])
        
        sim_tensor = torch.FloatTensor(np.array(sim_states))
        real_tensor = torch.FloatTensor(np.array(real_states))
        
        # Train adaptation network
        optimizer = torch.optim.Adam(self.sim2real_adaptation.parameters(), lr=1e-3)
        
        for epoch in range(100):  # Training epochs
            optimizer.zero_grad()
            
            adapted_states = self.sim2real_adaptation(sim_tensor)
            loss = torch.nn.MSELoss()(adapted_states, real_tensor)
            
            loss.backward()
            optimizer.step()
        
        print(f"Adaptation network trained. Final loss: {loss.item():.6f}")
    
    def _fine_tune_with_real_data(self, real_trajectories, adaptation_episodes):
        """
        Fine-tune policy using real-world data
        """
        # Use RL fine-tuning methods like DAPG (Domain Adaptation Policy Gradient)
        # or other sim-to-real transfer techniques
        
        for episode in range(adaptation_episodes):
            # Use real trajectories to update policy
            # This is where advanced techniques like DAPG, PADA, or RMA come into play
            pass
        
        print(f"Fine-tuned for {adaptation_episodes} episodes")
    
    def get_action(self, state, domain='sim'):
        """
        Get action from policy (adapted for domain if needed)
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        
        if domain == 'real' and hasattr(self, 'sim2real_adaptation'):
            # Adapt action from sim-trained policy to real world
            sim_action = self.policy_network(state_tensor).detach().numpy()[0]
            # Apply domain adaptation if needed
            return self._adapt_action_for_real(sim_action, state)
        else:
            # Direct action from policy
            action = self.policy_network(state_tensor).detach().numpy()[0]
            return action
    
    def _adapt_action_for_real(self, sim_action, real_state):
        """
        Adapt simulation action for real-world execution
        """
        # Apply learned action adaptations
        # This could include:
        # - Action scaling for different actuator capabilities
        # - Compensation for sensor delays
        # - Adaptation for different dynamics
        
        # For now, apply simple scaling based on identified differences
        action_scale = self.config.get('action_scale', 1.0)
        action_offset = self.config.get('action_offset', 0.0)
        
        adapted_action = sim_action * action_scale + action_offset
        
        # Apply action limits
        adapted_action = np.clip(adapted_action, 
                               -self.config['action_bound'], 
                               self.config['action_bound'])
        
        return adapted_action

def create_sim2real_config():
    """
    Configuration for sim-to-real transfer
    """
    return {
        'simulation_params': {
            'robot_masses': {'torso': 10.0, 'hip': 2.0, 'knee': 1.5, 'ankle': 1.0},
            'gravity': [0, 0, -9.81],
            'friction': 0.5
        },
        'state_dim': 34,  # 34-dimensional state (7 joints * 4 values each + other states)
        'action_dim': 7,  # 7 joint commands for leg
        'action_bound': 1.0,
        'sim_state_dim': 34,
        'real_state_dim': 36,  # Real might have additional sensors
        'max_episode_steps': 1000,
        'use_shared_policy': True,
        'domain_randomization_range': 0.2,  # ±20% randomization
        'action_scale': 0.95,  # Real robot might be slightly weaker
        'action_offset': 0.01,  # Compensate for real-world biases
        'adaptation_learning_rate': 1e-4
    }

def demonstrate_sim2real_transfer():
    """
    Demonstrate sim-to-real transfer techniques
    """
    print("Demonstrating Sim-to-Real Transfer Techniques...")
    
    config = create_sim2real_config()
    agent = SimToRealTransferAgent(config)
    
    print(f"\nSim-to-Real Transfer System Initialized:")
    print(f"  State dimensions: {config['state_dim']}")
    print(f"  Action dimensions: {config['action_dim']}")
    print(f"  Simulation randomization range: ±{config['domain_randomization_range']*100}%")
    print(f"  Action scaling: {config['action_scale']}")
    print(f"  Shared policy: {config['use_shared_policy']}")
    
    # Train in simulation with domain randomization
    print(f"\nTraining in simulation...")
    sim_rewards = agent.train_in_simulation(num_episodes=1000, randomize=True)
    
    print(f"Simulation training completed. Last 10 episode avg: {np.mean(sim_rewards[-10:]):.3f}")
    
    # Simulate collecting real-world data
    print(f"\nCollecting real-world system identification data...")
    
    # In real-world, this would be actual trajectories from the physical robot
    # For simulation, we'll create mock data with added "real world differences"
    real_trajectories = []
    for i in range(50):  # Mock 50 trajectories
        trajectory = []
        for j in range(100):  # Each trajectory has 100 steps
            step = {
                'real_state': np.random.randn(config['real_state_dim']),  # Simulated real state
                'sim_state': np.random.randn(config['sim_state_dim']),   # Corresponding sim state
                'action': np.random.randn(config['action_dim']),         # Action taken
                'reward': np.random.randn()                              # Reward received
            }
            trajectory.append(step)
        real_trajectories.append(trajectory)
    
    print(f"Collected {len(real_trajectories)} trajectories from real world")
    
    # Adapt policy to real world
    print(f"\nAdapting policy to real world...")
    adaptations = agent.adapt_to_real_world(real_trajectories, adaptation_episodes=500)
    
    print(f"Adaptation completed:")
    for param, adaptation in adaptations.items():
        print(f"  {param}: {adaptation:.4f}")
    
    # Test adapted policy
    print(f"\nTesting adapted policy...")
    test_rewards = []
    for episode in range(20):
        # This would be executed on the real robot in practice
        state = np.random.randn(config['state_dim'])
        total_reward = 0.0
        
        for step in range(100):  # Short test episodes
            action = agent.get_action(state, domain='real')
            # In real implementation, execute action on real robot
            # For simulation, just calculate a mock reward
            mock_reward = np.random.randn()  # Placeholder
            total_reward += mock_reward
            
            # In reality, get next state from real robot sensors
            state = np.random.randn(config['state_dim'])  # Mock next state
        
        test_rewards.append(total_reward)
    
    print(f"Real-world testing completed. Avg reward: {np.mean(test_rewards):.3f}")
    print(f"Standard deviation: {np.std(test_rewards):.3f}")

demonstrate_sim2real_transfer()
```

## Advanced Training Techniques

### Multi-Task Learning for Locomotion

```python
class MultiTaskLocomotionLearner:
    """
    Multi-task learning for humanoid locomotion
    """
    def __init__(self, tasks, config):
        self.tasks = tasks
        self.config = config
        
        # Task-specific policies and critics
        self.task_policies = {}
        self.task_critics = {}
        self.shared_features = self._create_shared_feature_extractor()
        
        # Task encodings for conditioning policies
        self.task_encodings = self._create_task_encodings()
        
        # Optimizers
        self.policy_optimizers = {}
        self.critic_optimizers = {}
        self.shared_optimizer = optim.Adam(self.shared_features.parameters(), 
                                          lr=config.get('lr', 3e-4))
        
        # Task weights for curriculum and balancing
        self.task_weights = {task: 1.0 for task in tasks}
        self.task_success_rates = {task: 0.0 for task in tasks}
        
    def _create_shared_feature_extractor(self):
        """
        Create shared feature extractor across tasks
        """
        import torch.nn as nn
        
        class SharedFeatureExtractor(nn.Module):
            def __init__(self, state_dim, feature_dim=256):
                super().__init__()
                self.feature_layers = nn.Sequential(
                    nn.Linear(state_dim, 256),
                    nn.ReLU(),
                    nn.Linear(256, 512),
                    nn.ReLU(),
                    nn.Linear(512, feature_dim),
                    nn.ReLU()
                )
            
            def forward(self, state):
                return self.feature_layers(state)
        
        return SharedFeatureExtractor(self.config['state_dim'])
    
    def _create_task_encodings(self):
        """
        Create embeddings to represent different tasks
        """
        task_encodings = {}
        for i, task in enumerate(self.tasks):
            # Create learnable task embedding
            encoding = torch.nn.Embedding(len(self.tasks), self.config['task_encoding_dim'])
            task_encodings[task] = encoding
            
        return task_encodings
    
    def _create_task_specific_heads(self, task):
        """
        Create task-specific policy and critic heads
        """
        import torch.nn as nn
        
        class TaskPolicyHead(nn.Module):
            def __init__(self, feature_dim, action_dim):
                super().__init__()
                self.policy_head = nn.Sequential(
                    nn.Linear(feature_dim + self.config['task_encoding_dim'], 128),
                    nn.ReLU(),
                    nn.Linear(128, action_dim),
                    nn.Tanh()
                )
            
            def forward(self, features, task_encoding):
                combined = torch.cat([features, task_encoding], dim=-1)
                return self.policy_head(combined)
        
        class TaskCriticHead(nn.Module):
            def __init__(self, feature_dim, action_dim):
                super().__init__()
                self.critic_head = nn.Sequential(
                    nn.Linear(feature_dim + action_dim + self.config['task_encoding_dim'], 128),
                    nn.ReLU(),
                    nn.Linear(128, 1)
                )
            
            def forward(self, features, action, task_encoding):
                combined = torch.cat([features, action, task_encoding], dim=-1)
                return self.critic_head(combined)
        
        feature_dim = 256  # From shared extractor
        action_dim = self.config['action_dim']
        
        policy_head = TaskPolicyHead(feature_dim, action_dim)
        critic_head = TaskCriticHead(feature_dim, action_dim)
        
        return policy_head, critic_head
    
    def get_action(self, state, task_name):
        """
        Get action for specific task
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        task_idx = self.tasks.index(task_name)
        
        # Extract shared features
        features = self.shared_features(state_tensor)
        
        # Get task encoding
        task_encoding = self.task_encodings[task_name](torch.LongTensor([task_idx]))
        
        # Get action from task-specific policy
        action = self.task_policies[task_name](
            features, task_encoding
        ).squeeze(0)
        
        return action.detach().numpy()
    
    def train_step(self, batch_data):
        """
        Training step for multi-task learning
        batch_data: dict with task_name -> (states, actions, rewards, next_states, dones)
        """
        total_loss = 0.0
        
        for task_name, (states, actions, rewards, next_states, dones) in batch_data.items():
            # Convert to tensors
            states = torch.FloatTensor(states)
            actions = torch.FloatTensor(actions)
            rewards = torch.FloatTensor(rewards).unsqueeze(1)
            next_states = torch.FloatTensor(next_states)
            dones = torch.BoolTensor(dones).unsqueeze(1)
            
            task_idx = self.tasks.index(task_name)
            task_encoding = self.task_encodings[task_name](torch.LongTensor([task_idx]).expand(len(states)))
            
            # Extract shared features
            current_features = self.shared_features(states)
            next_features = self.shared_features(next_states)
            
            # Train critic
            with torch.no_grad():
                next_actions = self.task_policies[task_name](next_features, task_encoding)
                next_q_values = self.task_critics[task_name](next_features, next_actions, task_encoding)
                target_q_values = rewards + (self.config['gamma'] * next_q_values * ~dones)
            
            current_q_values = self.task_critics[task_name](current_features, actions, task_encoding)
            critic_loss = torch.nn.MSELoss()(current_q_values, target_q_values)
            
            # Train policy
            predicted_actions = self.task_policies[task_name](current_features, task_encoding)
            predicted_q_values = self.task_critics[task_name](current_features, predicted_actions, task_encoding)
            policy_loss = -predicted_q_values.mean()
            
            # Weight by task importance
            weighted_critic_loss = critic_loss * self.task_weights[task_name]
            weighted_policy_loss = policy_loss * self.task_weights[task_name]
            
            # Update networks
            self.critic_optimizers[task_name].zero_grad()
            weighted_critic_loss.backward(retain_graph=True)
            self.critic_optimizers[task_name].step()
            
            self.policy_optimizers[task_name].zero_grad()
            weighted_policy_loss.backward(retain_graph=True)
            self.policy_optimizers[task_name].step()
            
            total_loss += (weighted_critic_loss.item() + weighted_policy_loss.item())
        
        # Update shared features
        self.shared_optimizer.zero_grad()
        
        # Add regularization to encourage shared representation learning
        shared_reg_loss = self._calculate_shared_regularization()
        total_loss += shared_reg_loss
        
        total_loss.backward()
        self.shared_optimizer.step()
        
        return total_loss
    
    def _calculate_shared_regularization(self):
        """
        Calculate regularization to encourage shared representation learning
        """
        # Encourage features to be task-invariant where possible
        # but task-relevant where necessary
        reg_loss = 0.0
        
        # Add regularization terms (example: encourage feature diversity)
        for param in self.shared_features.parameters():
            reg_loss += 0.001 * torch.norm(param, 2)
        
        return reg_loss
    
    def update_task_weights(self, task_performance):
        """
        Update task weights based on performance (curriculum learning)
        """
        for task, performance in task_performance.items():
            self.task_success_rates[task] = performance
            
            # Adjust weights based on success rate
            # Lower-performing tasks get higher weights (more training focus)
            success_rate = performance.get('success_rate', 0.0)
            if success_rate < 0.5:
                self.task_weights[task] = 2.0  # Boost learning
            elif success_rate > 0.9:
                self.task_weights[task] = 0.5  # Reduce focus once mastered
            else:
                self.task_weights[task] = 1.0

class HierarchicalLocomotionLearner:
    """
    Hierarchical reinforcement learning for complex locomotion
    """
    def __init__(self, config):
        self.config = config
        
        # High-level goal selector
        self.goal_selector = self._create_goal_selector()
        
        # Low-level skill executer
        self.skill_executor = self._create_skill_executor()
        
        # Skill library
        self.skill_library = {
            'balance': self._create_balance_skill(),
            'step': self._create_step_skill(),
            'turn': self._create_turn_skill(),
            'navigate': self._create_navigation_skill(),
            'manipulate': self._create_manipulation_skill()
        }
        
        # Skill selection policy
        self.skill_selection_policy = self._create_skill_selection_policy()
        
    def _create_goal_selector(self):
        """
        High-level goal selection network
        """
        import torch.nn as nn
        
        class GoalSelector(nn.Module):
            def __init__(self, state_dim, goal_dim, hidden_dim=256):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(state_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, goal_dim),
                    nn.Tanh()
                )
            
            def forward(self, state):
                return self.net(state)
        
        return GoalSelector(
            self.config['state_dim'],
            self.config['goal_dim']
        )
    
    def _create_skill_executor(self):
        """
        Low-level skill execution policy
        """
        import torch.nn as nn
        
        class SkillExecutor(nn.Module):
            def __init__(self, state_dim, action_dim, skill_dim, hidden_dim=256):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(state_dim + skill_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, action_dim),
                    nn.Tanh()
                )
            
            def forward(self, state, skill):
                combined = torch.cat([state, skill], dim=-1)
                return self.net(combined)
        
        return SkillExecutor(
            self.config['state_dim'],
            self.config['action_dim'],
            self.config['skill_dim']
        )
    
    def _create_balance_skill(self):
        """
        Specialized skill for maintaining balance
        """
        return {
            'name': 'balance',
            'duration': 100,  # timesteps
            'subgoals': ['upright', 'stable_com'],
            'termination_conditions': ['fall', 'time_limit'],
            'reward_function': self._balance_reward
        }
    
    def _create_step_skill(self):
        """
        Specialized skill for taking a step
        """
        return {
            'name': 'step',
            'duration': 50,
            'subgoals': ['foot_down', 'weight_shift'],
            'termination_conditions': ['fall', 'step_completed'],
            'reward_function': self._step_reward
        }
    
    def _balance_reward(self, state, action, next_state):
        """
        Reward function for balance skill
        """
        reward = 0.0
        
        # Stability reward
        com_pos = next_state['com_position']
        stability_penalty = -10.0 * (com_pos[1]**2 + abs(com_pos[2] - 0.8))
        reward += stability_penalty
        
        # Upright orientation reward
        orientation = next_state['orientation']
        upright_penalty = -50.0 * (orientation[0]**2 + orientation[1]**2)
        reward += upright_penalty
        
        # Small action penalty
        action_penalty = -0.1 * np.sum(np.square(action))
        reward += action_penalty
        
        return reward
    
    def _step_reward(self, state, action, next_state):
        """
        Reward function for step skill
        """
        reward = 0.0
        
        # Progress toward step goal
        foot_pos = next_state.get('foot_position', [0, 0, 0])
        step_target = state.get('step_target', [0.1, 0, 0])
        
        progress = np.linalg.norm(np.array(step_target) - np.array(foot_pos))
        reward -= progress  # Negative distance = positive reward
        
        # Maintain balance during step
        com_pos = next_state['com_position']
        stability_penalty = -5.0 * (com_pos[1]**2 + abs(com_pos[2] - 0.8))
        reward += stability_penalty
        
        return reward
    
    def execute_skill(self, state, skill_name, skill_params):
        """
        Execute a specific skill for a number of timesteps
        """
        skill_def = self.skill_library[skill_name]
        
        skill_trajectory = []
        current_state = state.copy()
        
        for step in range(skill_def['duration']):
            # Get skill-specific action
            skill_embedding = self._encode_skill(skill_name, skill_params)
            action = self.skill_executor(
                torch.FloatTensor(current_state).unsqueeze(0),
                torch.FloatTensor(skill_embedding).unsqueeze(0)
            ).squeeze(0).detach().numpy()
            
            # Execute action (in simulation or real robot)
            next_state, reward, done, info = self._execute_action_in_environment(
                current_state, action
            )
            
            # Check termination conditions
            if self._check_termination_condition(next_state, skill_def['termination_conditions']):
                break
            
            skill_trajectory.append({
                'state': current_state,
                'action': action,
                'reward': reward,
                'next_state': next_state,
                'done': done
            })
            
            current_state = next_state
        
        return skill_trajectory, done
    
    def _encode_skill(self, skill_name, params):
        """
        Encode skill name and parameters into embedding
        """
        # Simple encoding scheme - in practice, this could be a learned embedding
        skill_codes = {
            'balance': [1, 0, 0, 0, 0],
            'step': [0, 1, 0, 0, 0],
            'turn': [0, 0, 1, 0, 0],
            'navigate': [0, 0, 0, 1, 0],
            'manipulate': [0, 0, 0, 0, 1]
        }
        
        code = skill_codes.get(skill_name, [0, 0, 0, 0, 0])
        return np.array(code + list(params) if isinstance(params, (list, tuple)) else code)
    
    def plan_with_skills(self, current_state, goal_state):
        """
        Plan using skills instead of primitive actions
        """
        # Select high-level goal
        high_level_goal = self.goal_selector(
            torch.FloatTensor(current_state).unsqueeze(0)
        ).squeeze(0).detach().numpy()
        
        # Determine needed skills based on goal and current state
        skills_sequence = self._select_skills_sequence(current_state, high_level_goal, goal_state)
        
        return skills_sequence
    
    def _select_skills_sequence(self, current_state, current_goal, target_goal):
        """
        Select sequence of skills to achieve goal
        """
        # Simple heuristic - in practice, this would use more sophisticated planning
        skills_needed = []
        
        # If significantly off balance, prioritize balance skill
        if self._is_unbalanced(current_state):
            skills_needed.append(('balance', {}))
        
        # If need to move, select navigation skills
        if self._needs_navigating(current_state, target_goal):
            distance = np.linalg.norm(
                np.array(target_goal[:2]) - np.array(current_state[:2])
            )
            
            if distance < 0.3:
                # Close goal - maybe just step
                skills_needed.append(('step', {'direction': self._calculate_step_direction(current_state, target_goal)}))
            else:
                # Far goal - navigate
                skills_needed.append(('navigate', {'target': target_goal}))
        
        # If at target but need specific action (like manipulating)
        if self._at_target(current_state, target_goal) and not self._goal_achieved(current_state, target_goal):
            skills_needed.append(('manipulate', {'target': target_goal}))
        
        return skills_needed
    
    def _is_unbalanced(self, state):
        """Check if robot is unbalanced"""
        orientation = state.get('orientation', [0, 0, 0])
        return abs(orientation[0]) > 0.2 or abs(orientation[1]) > 0.2

def create_multitask_learning_config():
    """
    Configuration for multi-task locomotion learning
    """
    return {
        'tasks': ['balance', 'walking', 'turning', 'stepping', 'manipulation'],
        'state_dim': 34,
        'action_dim': 7,
        'task_encoding_dim': 16,
        'goal_dim': 6,  # [x, y, z, roll, pitch, yaw goal]
        'skill_dim': 10,  # Combined skill encoding
        'gamma': 0.99,
        'lr': 3e-4,
        'batch_size': 128,
        'max_episode_steps': 1000
    }

def demonstrate_multitask_learning():
    """
    Demonstrate multi-task locomotion learning
    """
    print("Demonstrating Multi-Task Locomotion Learning...")
    
    config = create_multitask_learning_config()
    
    # Initialize multi-task learner
    multitask_learner = MultiTaskLocomotionLearner(config['tasks'], config)
    
    print(f"\nMulti-Task Learning System Initialized:")
    print(f"  Tasks: {config['tasks']}")
    print(f"  State dimension: {config['state_dim']}")
    print(f"  Action dimension: {config['action_dim']}")
    print(f"  Task encoding dimension: {config['task_encoding_dim']}")
    
    # Initialize hierarchical learner
    hierarchical_learner = HierarchicalLocomotionLearner(config)
    
    print(f"\nHierarchical Learning System:")
    print(f"  Skills available: {list(hierarchical_learner.skill_library.keys())}")
    
    # Demonstrate skill selection
    mock_state = np.random.randn(config['state_dim'])
    mock_goal = np.random.randn(config['goal_dim'])
    
    # Get hierarchical plan
    skills_sequence = hierarchical_learner.plan_with_skills(mock_state, mock_goal)
    print(f"\nSkill sequence for goal: {skills_sequence}")
    
    # Test multi-task action generation
    for task in config['tasks'][:3]:  # Test first 3 tasks
        action = multitask_learner.get_action(mock_state, task)
        print(f"  {task}: {action[:3]}...")  # Show first 3 action components
    
    # Show task weights
    print(f"\nTask weights (before update):")
    for task, weight in multitask_learner.task_weights.items():
        print(f"  {task}: {weight}")
    
    # Simulate performance update
    mock_performance = {
        task: {
            'success_rate': np.random.uniform(0.3, 0.9)
        } for task in config['tasks']
    }
    
    multitask_learner.update_task_weights(mock_performance)
    
    print(f"\nTask weights (after update):")
    for task, weight in multitask_learner.task_weights.items():
        print(f"  {task}: {weight}")

demonstrate_multitask_learning()
```

## Hands-On: Training a Walking Policy

### Complete End-to-End Training Example

```python
class CompleteWalkingTrainingExample:
    """
    Complete example of training a humanoid walking policy
    """
    def __init__(self):
        self.config = self._get_training_config()
        
        # Initialize components
        self.environment = self._create_simulation_environment()
        self.agent = SACAgent(
            state_dim=self.config['state_dim'],
            action_dim=self.config['action_dim'],
            action_bound=self.config['action_bound'],
            config=self.config['agent_config']
        )
        
        # Training monitoring
        self.episode_rewards = []
        self.episode_lengths = []
        self.success_rates = []
        
        # Visualization
        self.visualizer = WalkingTrainingVisualizer()
    
    def _get_training_config(self):
        """
        Get complete training configuration
        """
        return {
            'env_name': 'HumanoidWalk-v0',
            'state_dim': 34,  # Joint positions, velocities, IMU, etc.
            'action_dim': 14,  # 7 joints per leg
            'action_bound': 1.0,
            'max_episode_steps': 1000,
            'training_steps': 1000000,
            'eval_frequency': 10000,
            'checkpoint_frequency': 50000,
            
            'agent_config': {
                'actor_lr': 3e-4,
                'critic_lr': 3e-4,
                'alpha_lr': 3e-4,
                'gamma': 0.99,
                'tau': 0.005,
                'batch_size': 256,
                'buffer_size': 1000000,
                'target_entropy': -14,  # Negative of action dimension for continuous control
                'alpha': 0.2,
                'actor_hidden_sizes': [256, 256],
                'critic_hidden_sizes': [256, 256]
            },
            
            'reward_config': {
                'forward_velocity_weight': 1.0,
                'stability_weight': 2.0,
                'upright_weight': 1.0,
                'energy_efficiency_weight': 0.1,
                'survival_bonus': 0.1
            },
            
            'curriculum_config': {
                'enabled': True,
                'stages': [
                    {'name': 'balance', 'steps': 200000, 'threshold': 0.5},
                    {'name': 'step', 'steps': 300000, 'threshold': 0.4},
                    {'name': 'walk', 'steps': 500000, 'threshold': 0.3}
                ]
            }
        }
    
    def _create_simulation_environment(self):
        """
        Create humanoid walking simulation environment
        """
        # In practice, this would interface with Isaac Gym or similar
        # For this example, we'll create a mock environment
        class MockHumanoidEnv:
            def __init__(self, config):
                self.config = config
                self.state_dim = config['state_dim']
                self.action_dim = config['action_dim']
                self.action_bound = config['action_bound']
                self.max_episode_steps = config['max_episode_steps']
                self.step_count = 0
            
            def reset(self):
                """Reset environment to initial state"""
                # Return random initial state
                return np.random.uniform(-0.1, 0.1, self.state_dim)
            
            def step(self, action):
                """Execute one step in environment"""
                # Validate action bounds
                action = np.clip(action, -self.action_bound, self.action_bound)
                
                # Simulate physics (simplified)
                self.step_count += 1
                
                # Generate next state (simplified - in reality would involve physics simulation)
                noise = np.random.normal(0, 0.01, self.state_dim)
                next_state = np.random.uniform(-0.2, 0.2, self.state_dim) + noise
                
                # Calculate reward (simplified - in reality would be more complex)
                reward = self._calculate_reward(action, next_state)
                
                # Check termination conditions (simplified)
                done = self.step_count >= self.max_episode_steps
                if np.abs(next_state[0]) > 1.0:  # Excessive drift
                    done = True
                
                info = {'episode_success': True if self.step_count == self.max_episode_steps else False}
                
                return next_state, reward, done, info
            
            def _calculate_reward(self, action, state):
                """Calculate reward based on state and action"""
                # Forward velocity reward (simplified)
                forward_vel = np.random.uniform(0.0, 0.5)  # Simulated forward velocity
                vel_reward = forward_vel * self.config['reward_config']['forward_velocity_weight']
                
                # Stability reward (simplified)
                stability = max(0, 1.0 - np.abs(state[0:3]).mean())  # Assuming first 3 dims relate to stability
                stability_reward = stability * self.config['reward_config']['stability_weight']
                
                # Upright pose reward (simplified)
                orientation_penalty = np.abs(state[3:6]).mean()  # Assuming dims 3-5 are orientation
                upright_reward = max(0, (1.0 - orientation_penalty)) * self.config['reward_config']['upright_weight']
                
                # Energy efficiency (negative action magnitude)
                energy_penalty = -np.abs(action).mean() * self.config['reward_config']['energy_efficiency_weight']
                
                # Survival bonus
                survival_bonus = self.config['reward_config']['survival_bonus']
                
                total_reward = vel_reward + stability_reward + upright_reward + energy_penalty + survival_bonus
                return total_reward
        
        return MockHumanoidEnv(self.config)
    
    def train(self):
        """
        Main training loop
        """
        print("Starting Humanoid Walking Policy Training...")
        print(f"Configuration: {self.config['env_name']}")
        print(f"Total training steps: {self.config['training_steps']:,}")
        print(f"State dimension: {self.config['state_dim']}")
        print(f"Action dimension: {self.config['action_dim']}")
        
        # Initialize replay buffer with random experiences
        self._initialize_replay_buffer()
        
        # Training variables
        episode_count = 0
        episode_reward = 0.0
        episode_length = 0
        state = self.environment.reset()
        
        for step in range(self.config['training_steps']):
            # Get action from agent (with exploration noise)
            action = self.agent.get_action(state, add_noise=True)
            
            # Execute action in environment
            next_state, reward, done, info = self.environment.step(action)
            
            # Store experience in replay buffer
            self.agent.replay_buffer.add(state, action, reward, next_state, done)
            
            # Train agent
            if step % self.config['agent_config']['batch_size'] == 0:
                training_info = self.agent.train()
            
            # Update episode tracking
            episode_reward += reward
            episode_length += 1
            
            if done:
                # Episode completed
                self.episode_rewards.append(episode_reward)
                self.episode_lengths.append(episode_length)
                
                # Calculate success rate over recent episodes
                recent_successes = sum(1 for ep_info in info.get('episode_successes', [info.get('episode_success', False)]) if ep_info)
                recent_success_rate = recent_successes / max(len(self.episode_rewards), 1)
                self.success_rates.append(recent_success_rate)
                
                print(f"Step {step:,}: Episode {episode_count}, Reward: {episode_reward:.2f}, "
                      f"Length: {episode_length}, Success: {recent_success_rate:.3f}")
                
                # Reset for next episode
                state = self.environment.reset()
                episode_reward = 0.0
                episode_length = 0
                episode_count += 1
            else:
                state = next_state
            
            # Evaluation checkpoint
            if step > 0 and step % self.config['eval_frequency'] == 0:
                eval_reward = self.evaluate_agent()
                print(f"Evaluation at step {step:,}: Avg Reward: {eval_reward:.2f}")
                
                # Save checkpoint
                checkpoint_path = f"checkpoints/walking_policy_step_{step}.pth"
                self.agent.save_model(checkpoint_path)
                print(f"Checkpoint saved: {checkpoint_path}")
        
        print("Training completed!")
        return self._get_training_results()
    
    def _initialize_replay_buffer(self):
        """
        Initialize replay buffer with random exploration
        """
        print("Initializing replay buffer with random exploration...")
        
        buffer_size = min(10000, self.config['agent_config']['buffer_size'])
        state = self.environment.reset()
        
        for _ in range(buffer_size):
            action = np.random.uniform(
                -self.config['action_bound'], 
                self.config['action_bound'], 
                self.config['action_dim']
            )
            
            next_state, reward, done, _ = self.environment.step(action)
            
            self.agent.replay_buffer.add(state, action, reward, next_state, done)
            
            if done:
                state = self.environment.reset()
            else:
                state = next_state
    
    def evaluate_agent(self, num_episodes=10):
        """
        Evaluate trained agent
        """
        total_reward = 0.0
        
        for episode in range(num_episodes):
            state = self.environment.reset()
            episode_reward = 0.0
            done = False
            
            while not done:
                # Get action without exploration noise
                action = self.agent.get_action(state, deterministic=True)
                state, reward, done, _ = self.environment.step(action)
                episode_reward += reward
            
            total_reward += episode_reward
        
        avg_reward = total_reward / num_episodes
        return avg_reward
    
    def _get_training_results(self):
        """
        Get training results summary
        """
        results = {
            'final_average_reward': np.mean(self.episode_rewards[-100:]),
            'final_success_rate': np.mean(self.success_rates[-50:]) if self.success_rates else 0.0,
            'total_episodes': len(self.episode_rewards),
            'training_curve': {
                'rewards': self.episode_rewards,
                'success_rates': self.success_rates,
                'episode_lengths': self.episode_lengths
            }
        }
        
        return results
    
    def visualize_training(self, results):
        """
        Visualize training results
        """
        self.visualizer.plot_training_curves(results)

class WalkingTrainingVisualizer:
    """
    Visualization for walking training progress
    """
    def __init__(self):
        import matplotlib.pyplot as plt
        self.plt = plt
    
    def plot_training_curves(self, training_results):
        """
        Plot training curves
        """
        fig, axes = self.plt.subplots(2, 2, figsize=(15, 10))
        
        # Episode rewards
        ax1 = axes[0, 0]
        rewards = training_results['training_curve']['rewards']
        ax1.plot(rewards, alpha=0.7)
        # Add moving average
        window = min(100, len(rewards))
        if window > 0:
            moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
            ax1.plot(range(window-1, len(rewards)), moving_avg, color='red', linewidth=2, label=f'{window}-ep moving avg')
        ax1.set_title('Episode Rewards')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Reward')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Success rates
        ax2 = axes[0, 1]
        success_rates = training_results['training_curve']['success_rates']
        ax2.plot(success_rates, alpha=0.7, color='green')
        ax2.set_title('Success Rate Over Time')
        ax2.set_xlabel('Evaluation Interval')
        ax2.set_ylabel('Success Rate')
        ax2.grid(True, alpha=0.3)
        
        # Episode lengths
        ax3 = axes[1, 0]
        lengths = training_results['training_curve']['episode_lengths']
        ax3.plot(lengths, alpha=0.7)
        ax3.set_title('Episode Lengths')
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Length (steps)')
        ax3.grid(True, alpha=0.3)
        
        # Performance summary
        ax4 = axes[1, 1]
        ax4.text(0.1, 0.8, f"Final Average Reward: {training_results['final_average_reward']:.2f}", transform=ax4.transAxes)
        ax4.text(0.1, 0.7, f"Final Success Rate: {training_results['final_success_rate']:.2%}", transform=ax4.transAxes)
        ax4.text(0.1, 0.6, f"Total Episodes: {training_results['total_episodes']:,}", transform=ax4.transAxes)
        ax4.text(0.1, 0.5, f"Training Steps: {1000000:,}", transform=ax4.transAxes)
        ax4.set_title('Training Summary')
        ax4.axis('off')
        
        self.plt.tight_layout()
        self.plt.show()

def run_complete_walking_training():
    """
    Run the complete walking policy training example
    """
    print("="*60)
    print("COMPLETE HUMANOID WALKING POLICY TRAINING EXAMPLE")
    print("="*60)
    
    # Create and run training
    trainer = CompleteWalkingTrainingExample()
    
    # For demonstration purposes, reduce training steps
    # In real application, use full training
    original_steps = trainer.config['training_steps']
    trainer.config['training_steps'] = 1000  # Reduced for demo
    
    print("Training parameters have been adjusted for demonstration")
    print(f"Original steps: {original_steps:,} -> Demo steps: {trainer.config['training_steps']:,}")
    
    results = trainer.train()
    
    # Visualize results
    trainer.visualize_training(results)
    
    print(f"\nTRAINING SUMMARY:")
    print(f"  Final Average Reward: {results['final_average_reward']:.3f}")
    print(f"  Final Success Rate: {results['final_success_rate']:.3f}")
    print(f"  Total Episodes: {results['total_episodes']}")
    
    # Show training curve statistics
    if results['training_curve']['rewards']:
        max_reward = max(results['training_curve']['rewards'])
        min_reward = min(results['training_curve']['rewards'])
        reward_std = np.std(results['training_curve']['rewards'])
        
        print(f"  Reward Range: [{min_reward:.3f}, {max_reward:.3f}]")
        print(f"  Reward Std Dev: {reward_std:.3f}")
    
    print(f"\nTraining example completed successfully!")
    print("In a real implementation, you would:")
    print("  - Use a proper physics simulator (Isaac Gym, PyBullet, etc.)")
    print("  - Implement proper humanoid robot models")
    print("  - Use realistic reward functions")
    print("  - Apply curriculum learning techniques")
    print("  - Perform sim-to-real transfer experiments")

# Run the complete training example
run_complete_walking_training()
```

## Summary

This comprehensive module on Reinforcement Learning for Humanoid Locomotion covers:

1. **Deep RL Algorithms**: DDPG, TD3, and SAC for continuous control
2. **Curriculum Learning**: Progressive skill acquisition from simple to complex tasks
3. **Sim-to-Real Transfer**: Domain randomization, system identification, and adaptation techniques
4. **Advanced Training Methods**: Multi-task learning and hierarchical approaches
5. **Practical Implementation**: Complete training pipeline with evaluation

Key concepts covered:
- Deep reinforcement learning for continuous humanoid control
- Progressive learning through curriculum design
- Transfer learning from simulation to reality
- Hierarchical and multi-task learning approaches
- Practical implementation considerations for humanoid robots

The implementations provided demonstrate how to build sophisticated learning systems that can handle the complexity of humanoid locomotion while maintaining stability and efficiency.