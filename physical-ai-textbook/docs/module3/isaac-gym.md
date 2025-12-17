# Isaac Gym: Reinforcement Learning for Robotics

## Overview
Isaac Gym is NVIDIA's GPU-accelerated physics simulation environment for reinforcement learning in robotics. This section explores how to leverage Isaac Gym for training and developing AI-powered robotic systems with massive parallelization capabilities.

## Isaac Gym Architecture and Capabilities

### GPU-Accelerated Physics Simulation

Isaac Gym provides:
- Parallel physics simulation on GPU
- Up to 10,000+ environments running simultaneously
- Realistic PhysX physics engine integration
- Support for various reinforcement learning algorithms
- Integration with popular RL frameworks

### Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                CPU (Host)                                   │
│  RL Algorithm, Policy Network, Training Loop               │
├─────────────────────────────────────────────────────────────┤
│                GPU (Device)                                 │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐           │
│  │ Environment │ │ Environment │ │ Environment │           │
│  │    Set 1    │ │    Set 2    │ │    Set N    │           │
│  └─────────────┘ └─────────────┘ └─────────────┘           │
│  (Parallel Physics, Sensor Simulation, Control)            │
├─────────────────────────────────────────────────────────────┤
│         GPU Memory Management                              │
│  (State Tensors, Action Tensors, Reward Tensors)           │
└─────────────────────────────────────────────────────────────┘
```

### Isaac Gym vs Traditional RL Environments

| Aspect | Traditional RL | Isaac Gym |
|--------|----------------|-----------|
| Parallel Environments | 1-32 | Up to 10,000+ |
| Physics Simulation | CPU | GPU (PhysX) |
| Sensor Simulation | Approximate | Accurate |
| Rendering | CPU | GPU (Optix/RayTracing) |
| Training Speed | Hours/Days | Minutes/Hours |
| Memory Usage | System RAM | GPU Memory |

## Setting Up Isaac Gym Environments

### Installation and Requirements

```bash
# Isaac Gym requires specific installation
# Download from NVIDIA Developer portal
# Install with conda environment
conda create -n isaac_gym python=3.8
conda activate isaac_gym
cd isaac_gym/python
pip install -e .
```

### Basic Environment Structure

```python
import gym
from gym import spaces
import numpy as np
import torch
import torch.nn as nn
from isaacgym import gymapi
from isaacgym import gymtorch

class IsaacGymEnvironment:
    """Base class for Isaac Gym environments"""
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = self.cfg.device
        
        # Environment parameters
        self.num_envs = cfg.num_envs
        self.env_spacing = cfg.env_spacing
        self.max_episode_length = cfg.max_episode_length
        
        # Action and observation spaces
        self.num_actions = cfg.num_actions
        self.num_obs = cfg.num_obs
        
        # Initialize Isaac Gym physics simulation
        self.gym = gymapi.acquire_gym()
        self.sim = self._create_sim()
        
        # Create compute device tensors
        self._create_tensors()
    
    def _create_sim(self):
        """Create physics simulation"""
        # Set parameters for the simulation
        sim_params = gymapi.SimParams()
        sim_params.dt = 1.0 / 60.0
        sim_params.up_axis = gymapi.UP_AXIS_Z
        sim_params.gravity = gymapi.Vec3(0.0, 0.0, -9.81)
        
        # Set PhysX parameters
        sim_params.physx.solver_type = 1
        sim_params.physx.num_position_iterations = 8
        sim_params.physx.num_velocity_iterations = 1
        sim_params.physx.max_gpu_contact_pairs = 2**23
        sim_params.physx.num_threads = 4
        sim_params.physx.rest_offset = 0.0
        sim_params.physx.contact_offset = 0.02
        
        # Create simulation
        sim = self.gym.create_sim(
            self.device_id, 
            self.device_id, 
            gymapi.SIM_PHYSX, 
            sim_params
        )
        
        return sim
    
    def _create_tensors(self):
        """Create GPU tensors for environment data"""
        # Initialize tensors
        self.obs_buf = torch.zeros(
            (self.num_envs, self.num_obs), 
            device=self.device, 
            dtype=torch.float
        )
        
        self.rew_buf = torch.zeros(
            self.num_envs, 
            device=self.device, 
            dtype=torch.float
        )
        
        self.reset_buf = torch.zeros(
            self.num_envs, 
            device=self.device, 
            dtype=torch.long
        )
        
        self.progress_buf = torch.zeros(
            self.num_envs, 
            device=self.device, 
            dtype=torch.long
        )
        
        self.extras = {}

class FrankaCubeStackEnv(IsaacGymEnvironment):
    """Example environment: Franka robot stacking cubes"""
    def __init__(self, cfg):
        super().__init__(cfg)
        
        # Franka robot specific settings
        self.franka_dof_lower_limits = None
        self.franka_dof_upper_limits = None
        self.franka_num_dofs = 9  # 7 for arm + 2 for gripper
        
        # Cube settings
        self.cube_size = 0.05
        self.num_cubes = 3
        
        # Create environment instances
        self._create_envs()
    
    def _create_envs(self):
        """Create multiple environments"""
        # Create environment plane
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.distance = 0.0
        self.gym.add_ground(self.sim, plane_params)
        
        # Create environment assets
        self._create_robot_asset()
        self._create_cube_asset()
        
        # Create environments
        env_lower = gymapi.Vec3(-self.env_spacing, -self.env_spacing, 0.0)
        env_upper = gymapi.Vec3(self.env_spacing, self.env_spacing, self.env_spacing)
        
        self.envs = []
        for i in range(self.num_envs):
            env = self.gym.create_env(
                self.sim, env_lower, env_upper, 
                int(np.sqrt(self.num_envs))
            )
            
            self._create_env_elements(env, i)
            self.envs.append(env)
    
    def _create_robot_asset(self):
        """Create Franka robot asset"""
        # Load robot asset
        asset_root = "path/to/franka/assets"
        asset_file = "franka_description/robots/franka_panda.urdf"
        
        asset_options = gymapi.AssetOptions()
        asset_options.fix_base_link = True
        asset_options.flip_visual_attachments = True
        asset_options.armature = 0.01
        asset_options.inertia_combine_mode = gymapi.COMBINE_MODE_ADD
        asset_options.disable_gravity = False
        
        self.franka_asset = self.gym.load_asset(
            self.sim, 
            asset_root, 
            asset_file, 
            asset_options
        )
        
        # Get DOF properties
        self.franka_dof_props = self.gym.get_asset_dof_properties(self.franka_asset)
        
        # Set drive mode and stiffness/damping
        for i in range(self.franka_num_dofs):
            self.franka_dof_props['driveMode'][i] = gymapi.DOF_MODE_POS
            self.franka_dof_props['stiffness'][i] = 400.0
            self.franka_dof_props['damping'][i] = 40.0
    
    def _create_cube_asset(self):
        """Create cube asset for manipulation"""
        # Create box geometry
        self.cube_asset = self.gym.create_box(
            self.sim, 
            self.cube_size, 
            self.cube_size, 
            self.cube_size
        )
        
        # Set default cube properties
        self.cube_color = gymapi.Vec3(0.8, 0.1, 0.1)  # Red cubes
        self.cube_options = gymapi.AssetOptions()
        self.cube_options.density = 100.0

def create_isaac_gym_env(cfg):
    """Factory function to create Isaac Gym environment"""
    return FrankaCubeStackEnv(cfg)
```

## Advanced Isaac Gym Features

### Custom Reward Functions

```python
class AdvancedRewardFunction:
    """Advanced reward function for robotic manipulation"""
    
    def __init__(self, config):
        self.config = config
        self.weights = config.get('reward_weights', {
            'reach_target': 1.0,
            'lift_cube': 2.0,
            'place_correctly': 5.0,
            'avoid_collisions': -1.0,
            'time_penalty': -0.01,
            'energy_penalty': -0.001
        })
    
    def compute_reward(self, obs_dict, actions, info_dict):
        """Compute complex reward based on multiple factors"""
        reward = 0.0
        
        # Reach target reward
        reward += self._reach_target_reward(obs_dict) * self.weights['reach_target']
        
        # Lift cube reward
        reward += self._lift_cube_reward(obs_dict) * self.weights['lift_cube']
        
        # Placement reward
        reward += self._placement_reward(obs_dict) * self.weights['place_correctly']
        
        # Collision penalty
        reward += self._collision_penalty(obs_dict) * self.weights['avoid_collisions']
        
        # Time penalty
        reward += self.weights['time_penalty']
        
        # Energy penalty
        reward += self._energy_penalty(actions) * self.weights['energy_penalty']
        
        return reward
    
    def _reach_target_reward(self, obs_dict):
        """Reward for reaching target position"""
        # Example: Distance to target
        target_pos = obs_dict['target_pos']
        end_effector_pos = obs_dict['ee_pos']
        
        dist_to_target = torch.norm(target_pos - end_effector_pos, dim=-1)
        
        # Inverse reward - closer is better
        reach_reward = 1.0 / (1.0 + dist_to_target)
        
        return reach_reward
    
    def _lift_cube_reward(self, obs_dict):
        """Reward for lifting cube to desired height"""
        cube_pos = obs_dict['cube_pos']
        target_height = obs_dict['target_height']
        
        height_diff = cube_pos[:, 2] - target_height  # z-axis is up
        
        # Reward for being close to target height
        lift_reward = torch.exp(-torch.abs(height_diff))
        
        return lift_reward
    
    def _placement_reward(self, obs_dict):
        """Reward for correct placement"""
        placed_pos = obs_dict['placed_pos']
        desired_pos = obs_dict['desired_pos']
        
        dist_to_desired = torch.norm(placed_pos - desired_pos, dim=-1)
        
        # High reward for precise placement
        placement_reward = torch.exp(-dist_to_desired * 5.0)
        
        return placement_reward
    
    def _collision_penalty(self, obs_dict):
        """Penalty for collisions"""
        collides = obs_dict.get('collisions', torch.zeros_like(obs_dict['cube_pos'][:, 0]))
        
        return -collides  # Negative reward for collisions
    
    def _energy_penalty(self, actions):
        """Penalty for high energy consumption"""
        # Penalize large actions
        energy_penalty = torch.sum(torch.square(actions), dim=-1)
        
        return -energy_penalty

class CustomRewardEnv(FrankaCubeStackEnv):
    """Environment with custom reward function"""
    def __init__(self, cfg):
        super().__init__(cfg)
        self.reward_function = AdvancedRewardFunction(cfg.reward_config)
    
    def compute_reward(self):
        """Compute reward using custom function"""
        obs_dict = {
            'target_pos': self.target_pos,
            'ee_pos': self.ee_pos,
            'cube_pos': self.cube_pos,
            'target_height': self.target_height,
            'placed_pos': self.placed_pos,
            'desired_pos': self.desired_pos,
            'collisions': self.collisions
        }
        
        rewards = self.reward_function.compute_reward(
            obs_dict, 
            self.actions, 
            self.info_dict
        )
        
        self.rew_buf[:] = rewards

def create_reward_config():
    """Configuration for reward function"""
    config = {
        'reward_weights': {
            'reach_target': 1.0,
            'lift_cube': 2.0,
            'place_correctly': 5.0,
            'avoid_collisions': -1.0,
            'time_penalty': -0.01,
            'energy_penalty': -0.001
        }
    }
    return config
```

### Curriculum Learning

```python
class CurriculumLearningManager:
    """Manage curriculum learning for progressive skill acquisition"""
    
    def __init__(self, env_config):
        self.current_stage = 0
        self.stage_thresholds = env_config.get('stage_thresholds', [0.5, 0.7, 0.9])
        self.stage_parameters = env_config.get('stage_parameters', [
            {'difficulty': 'easy', 'cube_size': 0.08},
            {'difficulty': 'medium', 'cube_size': 0.06},
            {'difficulty': 'hard', 'cube_size': 0.05}
        ])
        self.performance_history = []
        self.performance_window = 100  # Track last 100 episodes
    
    def update_curriculum(self, episode_reward):
        """Update curriculum based on performance"""
        self.performance_history.append(episode_reward)
        
        # Keep only the last N performances
        if len(self.performance_history) > self.performance_window:
            self.performance_history.pop(0)
        
        # Calculate average performance
        if len(self.performance_history) > 0:
            avg_performance = sum(self.performance_history) / len(self.performance_history)
            
            # Check if ready to advance to next stage
            if (self.current_stage < len(self.stage_thresholds) and 
                avg_performance >= self.stage_thresholds[self.current_stage]):
                self.current_stage += 1
                print(f"Advancing to stage {self.current_stage + 1}")
                return True
        
        return False
    
    def get_current_parameters(self):
        """Get parameters for current curriculum stage"""
        if self.current_stage < len(self.stage_parameters):
            return self.stage_parameters[self.current_stage]
        else:
            return self.stage_parameters[-1]  # Return last stage parameters

class CurriculumEnv(FrankaCubeStackEnv):
    """Environment with curriculum learning capabilities"""
    def __init__(self, cfg):
        super().__init__(cfg)
        self.curriculum_manager = CurriculumLearningManager(cfg.curriculum_config)
        self._update_environment_params()
    
    def _update_environment_params(self):
        """Update environment parameters based on curriculum stage"""
        stage_params = self.curriculum_manager.get_current_parameters()
        
        # Update cube size
        if 'cube_size' in stage_params:
            self.cube_size = stage_params['cube_size']
        
        # Update other parameters as needed
        print(f"Updated environment for {stage_params['difficulty']} stage")
    
    def step(self, actions):
        """Step function with curriculum updates"""
        # Perform environment step
        obs, reward, done, info = super().step(actions)
        
        # Update curriculum
        curriculum_advanced = self.curriculum_manager.update_curriculum(
            reward.mean().item()
        )
        
        if curriculum_advanced:
            self._update_environment_params()
        
        return obs, reward, done, info

def create_curriculum_config():
    """Configuration for curriculum learning"""
    return {
        'stage_thresholds': [0.3, 0.6, 0.85],  # Performance thresholds
        'stage_parameters': [
            {
                'difficulty': 'easy',
                'cube_size': 0.10,
                'target_distance': 0.2
            },
            {
                'difficulty': 'medium', 
                'cube_size': 0.07,
                'target_distance': 0.3
            },
            {
                'difficulty': 'hard',
                'cube_size': 0.05,
                'target_distance': 0.4
            }
        ]
    }
```

### Domain Randomization

```python
import numpy as np

class DomainRandomizationManager:
    """Randomize environment parameters to improve sim-to-real transfer"""
    
    def __init__(self, randomization_config):
        self.config = randomization_config
        self.enabled = randomization_config.get('enable', True)
        
        # Define randomization ranges
        self.param_ranges = {
            'cube_mass_range': randomization_config.get('cube_mass_range', [0.05, 0.2]),
            'friction_range': randomization_config.get('friction_range', [0.1, 0.9]),
            'gravity_range': randomization_config.get('gravity_range', [-9.9, -9.7]),
            'lighting_range': randomization_config.get('lighting_range', [0.8, 1.2]),
            'texture_variations': randomization_config.get('texture_variations', 5)
        }
    
    def randomize_environment(self, env_ids):
        """Apply randomization to specified environments"""
        if not self.enabled:
            return
        
        for env_id in env_ids:
            # Randomize cube mass
            cube_mass = np.random.uniform(*self.param_ranges['cube_mass_range'])
            self._set_cube_mass(env_id, cube_mass)
            
            # Randomize friction
            friction = np.random.uniform(*self.param_ranges['friction_range'])
            self._set_friction(env_id, friction)
            
            # Randomize lighting conditions
            lighting = np.random.uniform(*self.param_ranges['lighting_range'])
            self._set_lighting(env_id, lighting)
            
            # Randomize textures
            texture_id = np.random.randint(0, self.param_ranges['texture_variations'])
            self._set_texture(env_id, texture_id)
    
    def _set_cube_mass(self, env_id, mass):
        """Set cube mass for specific environment"""
        # Implementation depends on specific environment
        pass
    
    def _set_friction(self, env_id, friction):
        """Set friction for specific environment"""
        # Implementation depends on specific environment
        pass
    
    def _set_lighting(self, env_id, lighting):
        """Set lighting for specific environment"""
        # Implementation depends on specific environment
        pass
    
    def _set_texture(self, env_id, texture_id):
        """Set texture for specific environment"""
        # Implementation depends on specific environment
        pass

class RandomizedEnv(FrankaCubeStackEnv):
    """Environment with domain randomization"""
    def __init__(self, cfg):
        super().__init__(cfg)
        self.domain_randomizer = DomainRandomizationManager(
            cfg.get('domain_randomization', {})
        )
        self.randomization_freq = cfg.get('randomization_freq', 100)
    
    def reset_idx(self, env_ids):
        """Reset specific environments with randomization"""
        super().reset_idx(env_ids)
        
        # Apply domain randomization
        if self.domain_randomizer.enabled:
            self.domain_randomizer.randomize_environment(env_ids)
    
    def step(self, actions):
        """Step function with periodic randomization"""
        obs, reward, done, info = super().step(actions)
        
        # Apply randomization periodically
        if (self.common_step_counter % self.randomization_freq == 0 and 
            self.domain_randomizer.enabled):
            self.domain_randomizer.randomize_environment(
                torch.arange(self.num_envs, device=self.device)
            )
        
        return obs, reward, done, info

def create_randomization_config():
    """Configuration for domain randomization"""
    return {
        'enable': True,
        'cube_mass_range': [0.05, 0.2],
        'friction_range': [0.1, 0.9], 
        'gravity_range': [-9.9, -9.7],
        'lighting_range': [0.8, 1.2],
        'texture_variations': 10,
        'randomization_freq': 200
    }
```

## Integration with RL Frameworks

### PPO Implementation with Isaac Gym

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class ActorCritic(nn.Module):
    """Actor-Critic neural network for Isaac Gym"""
    
    def __init__(self, num_obs, num_actions, actor_hidden_dims, critic_hidden_dims):
        super(ActorCritic, self).__init__()
        
        # Actor network
        actor_layers = []
        actor_layers.append(nn.Linear(num_obs, actor_hidden_dims[0]))
        actor_layers.append(nn.ELU())
        
        for i in range(len(actor_hidden_dims) - 1):
            actor_layers.append(nn.Linear(actor_hidden_dims[i], actor_hidden_dims[i+1]))
            actor_layers.append(nn.ELU())
        
        actor_layers.append(nn.Linear(actor_hidden_dims[-1], num_actions))
        actor_layers.append(nn.Tanh())
        
        self.actor = nn.Sequential(*actor_layers)
        
        # Critic network
        critic_layers = []
        critic_layers.append(nn.Linear(num_obs, critic_hidden_dims[0]))
        critic_layers.append(nn.ELU())
        
        for i in range(len(critic_hidden_dims) - 1):
            critic_layers.append(nn.Linear(critic_hidden_dims[i], critic_hidden_dims[i+1]))
            critic_layers.append(nn.ELU())
        
        critic_layers.append(nn.Linear(critic_hidden_dims[-1], 1))
        
        self.critic = nn.Sequential(*critic_layers)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, np.sqrt(2))
                nn.init.zeros_(m.bias)
    
    def forward(self):
        raise NotImplementedError
    
    def act(self, observations):
        """Get action from actor network"""
        actions_mean = self.actor(observations)
        return actions_mean
    
    def get_value(self, observations):
        """Get value from critic network"""
        values = self.critic(observations)
        return values

class PPOAgent:
    """Proximal Policy Optimization agent for Isaac Gym"""
    
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = cfg.device
        
        # Network dimensions
        self.num_obs = cfg.env.num_obs
        self.num_actions = cfg.env.num_actions
        self.actor_hidden_dims = cfg.network.actor_hidden_dims
        self.critic_hidden_dims = cfg.network.critic_hidden_dims
        
        # Initialize networks
        self.actor_critic = ActorCritic(
            self.num_obs, 
            self.num_actions, 
            self.actor_hidden_dims, 
            self.critic_hidden_dims
        ).to(self.device)
        
        # Initialize optimizer
        self.optimizer = optim.Adam(
            self.actor_critic.parameters(), 
            lr=cfg.algorithm.learning_rate
        )
        
        # PPO hyperparameters
        self.clip_param = cfg.algorithm.clip_param
        self.value_loss_coef = cfg.algorithm.value_loss_coef
        self.entropy_coef = cfg.algorithm.entropy_coef
        self.max_grad_norm = cfg.algorithm.max_grad_norm
        self.num_mini_batches = cfg.algorithm.num_mini_batches
        self.num_learning_epochs = cfg.algorithm.num_learning_epochs
    
    def update(self, rollouts):
        """Update policy using PPO algorithm"""
        advantages = rollouts.returns[:-1] - rollouts.values[:-1]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Sample mini-batches
        for epoch in range(self.num_learning_epochs):
            for mini_batch in self._get_mini_batches(rollouts, advantages):
                obs_batch, actions_batch, values_batch, old_actions_log_probs_batch, \
                advantages_batch, returns_batch = mini_batch
                
                # Get values and log probabilities
                values_pred = self.actor_critic.get_value(obs_batch).squeeze(1)
                
                # Calculate value loss
                value_loss = (values_pred - returns_batch).pow(2).mean()
                
                # Calculate action log probabilities
                # This is simplified - in practice, you'd calculate proper log probs
                actions_log_probs = self._calculate_log_probs(
                    obs_batch, actions_batch
                )
                
                # Calculate ratio
                ratio = torch.exp(actions_log_probs - old_actions_log_probs_batch)
                
                # Calculate surrogate losses
                surr1 = ratio * advantages_batch
                surr2 = torch.clamp(
                    ratio, 
                    1.0 - self.clip_param, 
                    1.0 + self.clip_param
                ) * advantages_batch
                
                # Policy loss
                action_loss = -torch.min(surr1, surr2).mean()
                
                # Total loss
                total_loss = (action_loss + 
                             self.value_loss_coef * value_loss + 
                             self.entropy_coef * self._entropy_loss())
                
                # Update parameters
                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.actor_critic.parameters(), 
                    self.max_grad_norm
                )
                self.optimizer.step()
    
    def _calculate_log_probs(self, obs_batch, actions_batch):
        """Calculate log probabilities for actions"""
        # This is a simplified version - in practice, you'd need proper 
        # distribution calculation for continuous actions
        return torch.zeros_like(actions_batch[:, 0])
    
    def _entropy_loss(self):
        """Calculate entropy loss"""
        # Simplified entropy calculation
        return torch.tensor(0.0, device=self.device)
    
    def _get_mini_batches(self, rollouts, advantages):
        """Generate mini-batches for training"""
        batch_size = len(rollouts.obs)
        mini_batch_size = batch_size // self.num_mini_batches
        
        for _ in range(self.num_mini_batches):
            # Sample random indices
            indices = torch.randperm(batch_size, device=self.device)
            for start_idx in range(0, batch_size, mini_batch_size):
                end_idx = min(start_idx + mini_batch_size, batch_size)
                batch_indices = indices[start_idx:end_idx]
                
                yield (
                    rollouts.obs[batch_indices],
                    rollouts.actions[batch_indices],
                    rollouts.values[batch_indices],
                    rollouts.actions_log_probs[batch_indices],
                    advantages[batch_indices],
                    rollouts.returns[batch_indices]
                )

def train_isaac_gym_agent():
    """Training function for Isaac Gym environment"""
    # Configuration
    cfg = {
        'env': {
            'num_obs': 48,
            'num_actions': 9,
            'num_envs': 4096,
            'env_spacing': 2.5,
            'max_episode_length': 1000
        },
        'network': {
            'actor_hidden_dims': [512, 256, 128],
            'critic_hidden_dims': [512, 256, 128]
        },
        'algorithm': {
            'learning_rate': 1e-4,
            'clip_param': 0.2,
            'value_loss_coef': 0.8,
            'entropy_coef': 0.01,
            'max_grad_norm': 1.0,
            'num_mini_batches': 4,
            'num_learning_epochs': 8
        },
        'device': 'cuda:0'
    }
    
    # Create environment
    env = FrankaCubeStackEnv(cfg)
    
    # Create agent
    agent = PPOAgent(cfg)
    
    # Training loop
    for iteration in range(cfg['training']['max_iterations']):
        # Collect experience
        obs = env.reset()
        episode_rewards = []
        
        for step in range(cfg['env']['max_episode_length']):
            # Get actions from policy
            with torch.no_grad():
                actions = agent.actor_critic.act(obs)
            
            # Execute actions in environment
            obs, rewards, dones, infos = env.step(actions)
            
            # Store episode rewards
            episode_rewards.append(rewards.mean().item())
            
            # Update agent periodically
            if step % cfg['training']['update_freq'] == 0:
                # Update using collected experience
                agent.update(recent_rollouts)
        
        # Log training progress
        avg_reward = np.mean(episode_rewards)
        print(f"Iteration {iteration}: Average Reward = {avg_reward}")
    
    return agent
```

## Isaac Gym Advanced Features

### Custom Observations and Actions

```python
class AdvancedRobotEnv(FrankaCubeStackEnv):
    """Environment with advanced observation and action spaces"""
    
    def __init__(self, cfg):
        # Modify observation space to include more features
        # Original: [7 joint positions, 7 joint velocities, 3 ee position, 4 ee orientation, ...]
        # Extended: [joint_pos, joint_vel, ee_pos, ee_orientation, cube_pos, target_pos, gripper_state, ...]
        self.extended_obs_dim = (
            7 +  # joint positions
            7 +  # joint velocities  
            3 +  # end effector position
            4 +  # end effector orientation
            3 +  # cube position
            3 +  # target position
            1 +  # gripper width
            7 +  # desired joint positions
            3 +  # cube to ee distance
            3    # target to ee distance
        )
        
        # Update config
        cfg.env.num_obs = self.extended_obs_dim
        super().__init__(cfg)
    
    def compute_observations(self):
        """Compute extended observations"""
        # Get current states from environment
        dof_pos = self.franka_dof_pos[:, :7]  # Only arm joints
        dof_vel = self.franka_dof_vel[:, :7]  # Only arm velocities
        gripper_pos = self.franka_dof_pos[:, -2:]  # Gripper joints
        
        # Calculate end effector position using kinematics
        # (In practice, this would come from forward kinematics)
        ee_pos = self._compute_ee_position(dof_pos)
        ee_quat = self._compute_ee_orientation(dof_pos)
        
        # Get cube and target positions
        cube_pos = self.cube_pos
        target_pos = self.target_pos
        
        # Compute distances
        cube_to_ee_dist = torch.norm(cube_pos - ee_pos, dim=-1, keepdim=True)
        target_to_ee_dist = torch.norm(target_pos - ee_pos, dim=-1, keepdim=True)
        
        # Average gripper width
        gripper_width = torch.mean(gripper_pos, dim=-1, keepdim=True)
        
        # Desired joint positions (for control reference)
        desired_joint_pos = self.franka_default_dof_pos[:7].unsqueeze(0).repeat(
            self.num_envs, 1
        )
        
        # Combine all observations
        obs = torch.cat([
            dof_pos,
            dof_vel,
            ee_pos,
            ee_quat,
            cube_pos,
            target_pos,
            gripper_width.unsqueeze(1),
            desired_joint_pos,
            cube_to_ee_dist.unsqueeze(1),
            target_to_ee_dist.unsqueeze(1)
        ], dim=-1)
        
        self.obs_buf = obs
        return self.obs_buf
    
    def _compute_ee_position(self, dof_pos):
        """Compute end effector position using simplified kinematics"""
        # This is a simplified implementation
        # In practice, use proper forward kinematics
        # For Franka Panda, end effector is at the tip of the last link
        
        # Simplified FK - in real implementation, use DH parameters or other FK methods
        ee_pos = torch.zeros((self.num_envs, 3), device=self.device)
        
        # Calculate based on joint angles
        for i in range(self.num_envs):
            # Simplified forward kinematics
            # This would be replaced with actual FK equations
            ee_pos[i, 0] = dof_pos[i, 0] * 0.1  # Placeholder
            ee_pos[i, 1] = dof_pos[i, 1] * 0.1  # Placeholder
            ee_pos[i, 2] = 1.0  # Base height + joint contributions
        
        return ee_pos
    
    def _compute_ee_orientation(self, dof_pos):
        """Compute end effector orientation"""
        # Simplified orientation - in practice, use proper rotation calculations
        ee_quat = torch.zeros((self.num_envs, 4), device=self.device)
        ee_quat[:, 3] = 1.0  # Default quaternion (no rotation)
        return ee_quat

class AdvancedActionSpace:
    """Advanced action space with multiple components"""
    
    def __init__(self, env):
        self.env = env
        self.action_dim = env.num_actions
        
        # Define action components
        self.action_components = {
            'arm_control': 7,      # Joint position control for arm
            'gripper_control': 2,  # Position control for gripper
            'impedance_control': 7 # Stiffness/damping for each joint
        }
    
    def process_actions(self, raw_actions):
        """Process raw actions into different control components"""
        # Normalize actions to valid ranges
        actions = torch.tanh(raw_actions)  # Actions between -1 and 1
        
        # Split actions into components
        arm_actions = actions[:, :7] * 0.1  # Scale for position control
        gripper_actions = actions[:, 7:9] * 0.02  # Scale for gripper control
        impedance_actions = torch.sigmoid(actions[:, 9:])  # Scale for impedance
        
        return {
            'arm_positions': arm_actions,
            'gripper_positions': gripper_actions,
            'impedance_params': impedance_actions
        }
```

### Multi-Agent Collaboration

```python
class MultiAgentIsaacGymEnv:
    """Multi-agent environment in Isaac Gym"""
    
    def __init__(self, cfg):
        self.cfg = cfg
        self.num_envs = cfg.num_envs
        self.num_agents = cfg.num_agents
        self.device = cfg.device
        
        # Each agent has its own: observations, actions, rewards
        self.agent_obs_dims = cfg.agent_obs_dims  # List of obs dimensions per agent
        self.agent_action_dims = cfg.agent_action_dims  # List of action dimensions
        
        # Create tensors for each agent
        self.agents_obs = {}
        self.agents_actions = {}
        self.agents_rewards = {}
        
        for i in range(self.num_agents):
            self.agents_obs[i] = torch.zeros(
                (self.num_envs, self.agent_obs_dims[i]), 
                device=self.device
            )
            self.agents_actions[i] = torch.zeros(
                (self.num_envs, self.agent_action_dims[i]), 
                device=self.device
            )
            self.agents_rewards[i] = torch.zeros(
                self.num_envs, 
                device=self.device
            )
        
        # Shared environment state
        self.shared_state = torch.zeros(
            (self.num_envs, cfg.shared_state_dim), 
            device=self.device
        )
    
    def reset(self):
        """Reset all agents in all environments"""
        for i in range(self.num_agents):
            self.agents_obs[i].uniform_(-1.0, 1.0)
            self.agents_rewards[i].zero_()
        
        self.shared_state.uniform_(-1.0, 1.0)
        
        return self._get_observations()
    
    def step(self, actions_dict):
        """Step the environment with actions from all agents"""
        # Apply actions from each agent
        for agent_id, agent_actions in actions_dict.items():
            self.agents_actions[agent_id] = agent_actions
        
        # Execute physics simulation step
        self._simulate_physics()
        
        # Compute observations for next step
        obs = self._get_observations()
        
        # Compute rewards (may be collaborative or competitive)
        rewards = self._compute_rewards()
        
        # Check for episode termination
        dones = self._check_dones()
        
        # Additional info
        infos = self._get_infos()
        
        return obs, rewards, dones, infos
    
    def _get_observations(self):
        """Get observations for all agents"""
        obs_dict = {}
        for i in range(self.num_agents):
            obs_dict[i] = self.agents_obs[i]
        return obs_dict
    
    def _compute_rewards(self):
        """Compute rewards for all agents"""
        rewards_dict = {}
        for i in range(self.num_agents):
            # Example: collaborative reward based on team performance
            rewards_dict[i] = self._compute_agent_reward(i)
        return rewards_dict
    
    def _compute_agent_reward(self, agent_id):
        """Compute reward for a specific agent"""
        # This would contain agent-specific reward logic
        # Could be collaborative, competitive, or mixed
        return torch.randn(self.num_envs, device=self.device)

def create_multi_agent_config():
    """Configuration for multi-agent environment"""
    return {
        'num_envs': 2048,
        'num_agents': 2,  # Two robots collaborating
        'agent_obs_dims': [24, 24],      # Each agent gets 24-dim observations
        'agent_action_dims': [7, 7],     # Each controls 7-DOF robot arm
        'shared_state_dim': 10,          # Shared state information
        'device': 'cuda:0'
    }
```

## Performance Optimization

### Best Practices for Isaac Gym

```python
class IsaacGymOptimizer:
    """Optimizer for Isaac Gym performance"""
    
    def __init__(self, env):
        self.env = env
        self.device = env.device
        
    def optimize_memory_usage(self):
        """Optimize GPU memory usage"""
        # Use appropriate tensor types
        self.env.obs_buf = self.env.obs_buf.float()  # Use float32 instead of float64
        self.env.rew_buf = self.env.rew_buf.float()
        self.env.reset_buf = self.env.reset_buf.long()  # Use appropriate integer types
        
        # Pre-allocate tensors to avoid reallocation
        self._preallocate_tensors()
        
        # Optimize tensor operations
        torch.backends.cudnn.benchmark = True  # Optimize for consistent input sizes
    
    def _preallocate_tensors(self):
        """Pre-allocate commonly used tensors"""
        # Allocate scratch tensors to avoid repeated allocation
        self.scratch_tensors = {
            'batch_diff': torch.empty(
                (self.env.num_envs, self.env.num_obs), 
                device=self.device
            ),
            'temp_reward': torch.empty(
                self.env.num_envs, 
                device=self.device
            )
        }
    
    def optimize_computation(self):
        """Optimize computational efficiency"""
        # Use in-place operations where possible
        self._use_inplace_ops()
        
        # Optimize tensor operations
        torch.set_num_threads(1)  # Isaac Gym handles threading
        
        # Enable tensor fusion where beneficial
        torch.jit.enable_onednn_fusion(True)
    
    def _use_inplace_ops(self):
        """Use in-place tensor operations to save memory"""
        # Example: Instead of creating new tensors, modify existing ones
        # Good: self.env.rew_buf.add_(rewards)
        # Avoid: self.env.rew_buf = self.env.rew_buf + rewards
    
    def batch_operations(self, operations):
        """Perform operations in batches to maximize GPU utilization"""
        # Process multiple environments simultaneously
        with torch.no_grad():  # Disable gradient computation for inference
            results = []
            batch_size = 1024  # Adjust based on GPU memory
            for i in range(0, self.env.num_envs, batch_size):
                batch_end = min(i + batch_size, self.env.num_envs)
                batch_result = operations[i:batch_end]
                results.append(batch_result)
        return torch.cat(results, dim=0)

def optimize_environment(env):
    """Apply optimizations to Isaac Gym environment"""
    optimizer = IsaacGymOptimizer(env)
    optimizer.optimize_memory_usage()
    optimizer.optimize_computation()
    print("Environment optimized for performance")
```

## Troubleshooting and Best Practices

### Common Issues and Solutions

1. **GPU Memory Issues**:
   - Reduce `num_envs` if running out of memory
   - Use smaller observation/action spaces
   - Implement gradient accumulation instead of larger batch sizes

2. **Physics Instability**:
   - Check mass properties of objects
   - Ensure proper joint limits
   - Verify collision shapes are correct

3. **Training Instability**:
   - Adjust learning rate
   - Use proper reward scaling
   - Implement reward normalization

### Best Practices

1. **Environment Design**:
   - Start with simple environments
   - Gradually increase complexity
   - Implement proper logging and visualization

2. **Training Configuration**:
   - Use appropriate number of environments (balance between parallelization and stability)
   - Implement curriculum learning for complex tasks
   - Use domain randomization for sim-to-real transfer

3. **Performance Monitoring**:
   - Monitor GPU utilization
   - Track training curves
   - Implement checkpointing for long runs

This comprehensive overview of Isaac Gym provides a deep understanding of GPU-accelerated reinforcement learning for robotics, covering everything from basic environment creation to advanced optimization techniques.