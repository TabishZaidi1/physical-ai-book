# Simulation-to-Reality Transfer in Robotics

## Overview
Simulation-to-reality (sim-to-real) transfer is one of the most challenging aspects of robotics. This section explores the techniques, challenges, and best practices for bridging the gap between simulation and real-world robot performance.

## Understanding the Sim-to-Real Gap

### Defining the Gap
The sim-to-real gap encompasses all differences between simulation and reality that cause algorithms to perform differently when deployed on physical robots:

```
Simulation Performance ─────┐
                            │
                            ├──→ Sim-to-Real Gap (Δ)
                            │
Real-World Performance ─────┘
```

### Categories of Discrepancies

#### Physical Discrepancies
1. **Dynamics Modeling**
   - Inaccurate friction models
   - Simplified contact dynamics
   - Unmodeled mechanical compliance
   - Actuator limitations and delays

2. **Morphological Differences**
   - Exact dimensions and mass distribution
   - Material properties (compliance, roughness)
   - Manufacturing tolerances
   - Wear and tear effects

#### Sensory Discrepancies
1. **Sensor Noise and Bias**
   - Noise characteristics not captured in simulation
   - Calibration offsets and drift
   - Cross-coupling between sensor modalities
   - Environmental sensitivity

2. **Perceptual Differences**
   - Lighting variations
   - Texture and appearance differences
   - Environmental conditions (weather, illumination)

#### Environmental Discrepancies
1. **Physics Environment**
   - Surface properties (friction, compliance)
   - External disturbances
   - Air resistance and fluid dynamics
   - Multi-body interactions

2. **Temporal Discrepancies**
   - Processing delays
   - Communication latencies
   - Control loop timing variations

## Domain Randomization Techniques

### Concept and Implementation
Domain randomization is a technique that randomizes simulation parameters to make policies robust across a wide range of conditions.

```python
import numpy as np
import random
from dataclasses import dataclass
from typing import Dict, Tuple, Any

@dataclass
class SimulationParams:
    """Data class to hold all sim-to-real transfer parameters"""
    # Physical properties
    robot_mass: Tuple[float, float] = (0.8, 1.2)  # Range for randomization
    friction_coeff: Tuple[float, float] = (0.4, 0.8)
    gravity_range: Tuple[float, float] = (9.7, 9.9)
    
    # Sensor properties
    camera_noise_std: Tuple[float, float] = (0.001, 0.01)
    imu_bias_range: Tuple[float, float] = (-0.01, 0.01)
    
    # Environmental properties
    light_intensity_range: Tuple[float, float] = (0.7, 1.3)
    object_texture_scale: Tuple[float, float] = (0.8, 1.2)

class DomainRandomizer:
    def __init__(self, params: SimulationParams):
        self.params = params
        
    def randomize_dynamics(self, robot_model):
        """Randomize physical properties of the robot"""
        # Randomize mass
        new_mass = np.random.uniform(*self.params.robot_mass)
        robot_model.set_mass(new_mass)
        
        # Randomize friction
        friction = np.random.uniform(*self.params.friction_coeff)
        robot_model.set_friction(friction)
        
        # Randomize gravity
        gravity = np.random.uniform(*self.params.gravity_range)
        robot_model.set_gravity([0, 0, -gravity])
        
        return robot_model
    
    def randomize_sensors(self, sensor_config):
        """Randomize sensor properties"""
        # Randomize camera noise
        noise_std = np.random.uniform(*self.params.camera_noise_std)
        sensor_config['camera']['noise_std'] = noise_std
        
        # Randomize IMU bias
        imu_bias = np.random.uniform(*self.params.imu_bias_range)
        sensor_config['imu']['bias'] = imu_bias
        
        return sensor_config
    
    def randomize_environment(self, env_config):
        """Randomize environmental properties"""
        # Randomize lighting
        light_intensity = np.random.uniform(*self.params.light_intensity_range)
        env_config['lighting']['intensity'] = light_intensity
        
        # Randomize textures
        texture_scale = np.random.uniform(*self.params.object_texture_scale)
        env_config['textures']['scale'] = texture_scale
        
        return env_config
    
    def apply_randomization(self, simulation_step, randomization_frequency=10):
        """Apply randomization at specified intervals"""
        if simulation_step % randomization_frequency == 0:
            # Randomize all components
            # This would be called in your simulation loop
            pass

# Example usage during training
sim_params = SimulationParams()
randomizer = DomainRandomizer(sim_params)

# In your training loop
for episode in range(num_episodes):
    # Apply domain randomization
    randomizer.randomize_dynamics(robot_model)
    randomizer.randomize_sensors(sensor_config)
    randomizer.randomize_environment(env_config)
    
    # Run simulation with randomized parameters
    # ...
```

### Systematic Domain Randomization vs. Adaptive Domain Randomization

```python
class AdaptiveDomainRandomizer(DomainRandomizer):
    """Adaptively adjusts randomization based on sim-to-real transfer performance"""
    
    def __init__(self, params: SimulationParams):
        super().__init__(params)
        self.performance_history = []
        self.randomization_strength = 1.0  # Start with moderate randomization
        
    def adjust_randomization(self, real_world_performance: float):
        """Adjust randomization strength based on real-world performance"""
        self.performance_history.append(real_world_performance)
        
        # If performance is poor, increase randomization
        if len(self.performance_history) > 1:
            recent_avg = np.mean(self.performance_history[-5:])
            previous_avg = np.mean(self.performance_history[-10:-5])
            
            if recent_avg < previous_avg:  # Performance degrading
                self.randomization_strength = min(2.0, self.randomization_strength * 1.1)
            else:  # Performance improving
                self.randomization_strength = max(0.1, self.randomization_strength * 0.95)
    
    def randomize_with_strength(self, robot_model):
        """Apply randomization with adjusted strength"""
        # Scale the randomization range based on strength
        adjusted_mass_range = (
            self.params.robot_mass[0],
            self.params.robot_mass[0] + 
            self.randomization_strength * (self.params.robot_mass[1] - self.params.robot_mass[0])
        )
        
        new_mass = np.random.uniform(*adjusted_mass_range)
        robot_model.set_mass(new_mass)
        
        return robot_model
```

## System Identification for Simulation Fidelity

### Parameter Estimation Techniques

```python
import scipy.optimize as opt
import matplotlib.pyplot as plt

class SystemIdentifier:
    """Identify real-world robot parameters to improve simulation"""
    
    def __init__(self, robot_model):
        self.robot_model = robot_model
        self.sim_params = {}
        self.real_params = {}
        
    def identify_friction_params(self, real_data, sim_data):
        """Identify friction parameters by fitting simulation to real data"""
        
        def friction_error(params, real_data, sim_data):
            # Set friction parameters in simulation
            self.robot_model.set_friction(params[0], params[1])  # static, dynamic
            
            # Run simulation
            sim_trajectory = self.run_simulation(sim_data['initial_conditions'])
            
            # Calculate error between real and simulated trajectories
            error = np.mean((real_data['trajectory'] - sim_trajectory)**2)
            return error
        
        # Optimize to minimize error
        initial_guess = [0.5, 0.4]  # Initial friction estimates
        result = opt.minimize(
            friction_error, 
            initial_guess, 
            args=(real_data, sim_data),
            method='BFGS'
        )
        
        return result.x  # Optimized friction parameters
    
    def identify_motor_params(self, voltage_input, real_velocity_output):
        """Identify motor parameters (torque constants, damping, etc.)"""
        
        # Simple first-order motor model: τ = Kt * V - b * ω
        def motor_model(params, voltage, dt=0.01):
            Kt, b, J = params  # Torque constant, damping, inertia
            velocity = [0]  # Start from rest
            
            for v in voltage:
                torque = Kt * v - b * velocity[-1]
                acceleration = torque / J
                new_velocity = velocity[-1] + acceleration * dt
                velocity.append(new_velocity)
            
            return np.array(velocity[1:])  # Exclude initial 0
        
        def motor_error(params, voltage, real_vel):
            sim_vel = motor_model(params, voltage)
            return np.mean((real_vel - sim_vel)**2)
        
        # Optimize parameters
        initial_params = [0.1, 0.01, 0.001]  # Kt, b, J
        result = opt.minimize(
            lambda p: motor_error(p, voltage_input, real_velocity_output),
            initial_params,
            method='L-BFGS-B'
        )
        
        return result.x
    
    def run_system_identification(self, real_robot_data):
        """Comprehensive system identification"""
        results = {}
        
        # Identify different parameters
        results['friction'] = self.identify_friction_params(
            real_robot_data['friction_test'], 
            real_robot_data['sim_friction_test']
        )
        
        results['motor'] = self.identify_motor_params(
            real_robot_data['motor_input'], 
            real_robot_data['motor_output']
        )
        
        # Add other identification methods...
        
        return results

# Example usage
identifier = SystemIdentifier(simulation_robot_model)
real_data = collect_real_robot_data()  # This would collect data from physical robot
identified_params = identifier.run_system_identification(real_data)

# Update simulation with identified parameters
update_simulation_with_params(identified_params)
```

## Transfer Learning Techniques

### Domain Adaptation for Perception

```python
import torch
import torch.nn as nn
import torch.optim as optim

class DomainAdaptationNet(nn.Module):
    """Neural network with domain adaptation capabilities for sim-to-real transfer"""
    
    def __init__(self, num_classes=10):
        super(DomainAdaptationNet, self).__init__()
        
        # Feature extractor (shared between domains)
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU()
        )
        
        # Task-specific classifier
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
        # Domain discriminator
        self.domain_classifier = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 2),  # sim vs real
            nn.Softmax(dim=1)
        )
    
    def forward(self, x, alpha=0.0):
        """Forward pass with gradient reversal for domain adaptation"""
        features = self.feature_extractor(x)
        
        # Reverse gradients for domain classification (during training)
        reverse_features = ReverseLayerF.apply(features, alpha)
        
        class_output = self.classifier(features)
        domain_output = self.domain_classifier(reverse_features)
        
        return class_output, domain_output

class ReverseLayerF(torch.autograd.Function):
    """Gradient reversal layer for domain adaptation"""
    
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None

def train_domain_adaptation(model, source_loader, target_loader, num_epochs=100):
    """Train model with domain adaptation"""
    classifier_criterion = nn.CrossEntropyLoss()
    domain_criterion = nn.CrossEntropyLoss()
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    for epoch in range(num_epochs):
        for i, (source_data, target_data) in enumerate(zip(source_loader, target_loader)):
            # Prepare data
            source_images, source_labels = source_data
            target_images, _ = target_data
            
            # Create domain labels
            source_domains = torch.zeros(len(source_images)).long()
            target_domains = torch.ones(len(target_images)).long()
            
            # Combined data
            combined_images = torch.cat([source_images, target_images], dim=0)
            combined_domains = torch.cat([source_domains, target_domains], dim=0)
            
            # Compute alpha for gradient reversal
            p = float(i + epoch * len(source_loader)) / num_epochs / len(source_loader)
            alpha = 2. / (1. + np.exp(-10 * p)) - 1
            
            # Forward pass
            class_pred, domain_pred = model(combined_images, alpha)
            
            # Compute losses
            source_class_loss = classifier_criterion(
                class_pred[:len(source_images)], source_labels
            )
            domain_loss = domain_criterion(domain_pred, combined_domains)
            
            total_loss = source_class_loss + domain_loss
            
            # Backward pass
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
```

## Reality Gap Minimization Strategies

### Sensor Simulation Enhancement

```python
class EnhancedSensorSimulator:
    """Improved sensor simulation to reduce sim-to-real gap"""
    
    def __init__(self):
        self.sensor_noise_models = {}
        self.bias_drift_models = {}
    
    def add_camera_with_realistic_noise(self, camera_config):
        """Add realistic noise model to camera simulation"""
        # Add noise based on real camera characteristics
        noise_config = {
            'gaussian_noise': self._estimate_gaussian_noise(camera_config),
            'shot_noise': self._estimate_shot_noise(camera_config),
            'fixed_pattern_noise': self._estimate_fixed_pattern_noise(camera_config),
            'temporal_noise': self._estimate_temporal_noise(camera_config)
        }
        camera_config['noise'] = noise_config
        return camera_config
    
    def _estimate_gaussian_noise(self, config):
        """Estimate Gaussian noise based on real camera data"""
        # Based on sensor specifications and environmental conditions
        baseline_noise = 0.005  # Baseline for a good camera
        temperature_factor = 1 + (config.get('temperature', 25) - 20) * 0.1
        iso_factor = config.get('iso', 100) / 100.0
        return baseline_noise * temperature_factor * np.sqrt(iso_factor)
    
    def _estimate_shot_noise(self, config):
        """Estimate shot noise based on photon counting statistics"""
        signal_level = config.get('signal_level', 1.0)
        return np.sqrt(signal_level) * 0.001  # Proportional to sqrt(signal)
    
    def simulate_lidar_with_realistic_errors(self, pointcloud, config):
        """Simulate LIDAR with realistic range and angular errors"""
        # Range errors (distance dependent)
        range_errors = np.random.normal(
            0, 
            config.get('range_precision', 0.02) + 
            config.get('range_scale_error', 0.001) * pointcloud[:, 2],  # Distance-dependent
            size=pointcloud.shape[0]
        )
        
        # Angular errors
        angular_errors = np.random.normal(
            0, 
            config.get('angular_precision', 0.001),  # in radians
            size=pointcloud.shape[0]
        )
        
        # Apply errors to point cloud
        noisy_pointcloud = pointcloud.copy()
        noisy_pointcloud[:, 2] += range_errors  # Add to range
        
        # Convert to spherical, apply angular error, convert back
        for i in range(len(noisy_pointcloud)):
            x, y, z = noisy_pointcloud[i]
            r = np.sqrt(x**2 + y**2 + z**2)
            
            # Apply angular errors
            new_phi = np.arccos(z / r) + np.random.normal(0, config.get('angular_precision', 0.001))
            new_theta = np.arctan2(y, x) + np.random.normal(0, config.get('angular_precision', 0.001))
            
            # Convert back to Cartesian
            new_x = r * np.sin(new_phi) * np.cos(new_theta)
            new_y = r * np.sin(new_phi) * np.sin(new_theta)
            new_z = r * np.cos(new_phi)
            
            noisy_pointcloud[i] = [new_x, new_y, new_z]
        
        return noisy_pointcloud
```

### Control Policy Robustification

```python
class RobustControlPolicy:
    """A control policy designed to be robust to simulation imperfections"""
    
    def __init__(self, base_policy, noise_sensitivity=0.1):
        self.base_policy = base_policy
        self.noise_sensitivity = noise_sensitivity
        self.ensemble_size = 5  # Use ensemble of policies
        
    def get_robust_action(self, state, simulation_params):
        """Get action using robust control strategy"""
        actions = []
        
        # Evaluate policy with different parameter perturbations
        for _ in range(self.ensemble_size):
            # Perturb simulation parameters
            perturbed_params = self._perturb_parameters(simulation_params)
            
            # Get action with perturbed parameters
            action = self.base_policy.get_action(state, perturbed_params)
            actions.append(action)
        
        # Return robust action (e.g., median or mean)
        robust_action = np.median(actions, axis=0)
        return robust_action
    
    def _perturb_parameters(self, params):
        """Perturb parameters to simulate model uncertainty"""
        perturbed = {}
        for key, value in params.items():
            if isinstance(value, (int, float)):
                # Add noise proportional to parameter value
                noise = np.random.normal(0, self.noise_sensitivity * abs(value))
                perturbed[key] = value + noise
            else:
                perturbed[key] = value
        return perturbed
    
    def adapt_to_real_world(self, real_experience_buffer):
        """Adapt the policy based on real-world experience"""
        # Use small learning rate to slowly adapt to real-world conditions
        for state, action, reward, next_state in real_experience_buffer:
            # Update policy with real-world experience
            self.base_policy.update(state, action, reward, next_state, learning_rate=0.001)
```

## Validation and Testing Strategies

### Transfer Success Metrics

```python
class TransferEvaluator:
    """Evaluate sim-to-real transfer success"""
    
    def __init__(self):
        self.metrics = {
            'success_rate': [],
            'task_performance': [],
            'behaviour_similarity': [],
            'control_effort': []
        }
    
    def evaluate_transfer(self, sim_policy, real_robot, test_scenarios):
        """Evaluate how well a simulated policy works on real robot"""
        results = {}
        
        for scenario in test_scenarios:
            # Test on simulation
            sim_performance = self.run_scenario(sim_policy, scenario, is_simulation=True)
            
            # Test on real robot
            real_performance = self.run_scenario(sim_policy, scenario, is_simulation=False)
            
            # Calculate transfer metrics
            results[scenario['name']] = {
                'sim_performance': sim_performance,
                'real_performance': real_performance,
                'transfer_ratio': real_performance / sim_performance if sim_performance > 0 else 0,
                'performance_gap': sim_performance - real_performance
            }
        
        return results
    
    def run_scenario(self, policy, scenario, is_simulation=True):
        """Run a specific scenario with given policy"""
        # Reset environment
        state = scenario['reset']()
        total_reward = 0
        max_steps = scenario.get('max_steps', 1000)
        
        for step in range(max_steps):
            action = policy.get_action(state)
            
            if is_simulation:
                next_state, reward, done, info = scenario['sim_step'](action)
            else:
                next_state, reward, done, info = scenario['real_step'](action)
            
            state = next_state
            total_reward += reward
            
            if done:
                break
        
        return total_reward
    
    def calculate_behaviour_similarity(self, sim_trajectory, real_trajectory):
        """Calculate similarity between simulated and real trajectories"""
        # Use Dynamic Time Warping (DTW) or other similarity measures
        from scipy.spatial.distance import euclidean
        from fastdtw import fastdtw
        
        distance, path = fastdtw(sim_trajectory, real_trajectory, dist=euclidean)
        
        # Normalize by trajectory length
        avg_length = (len(sim_trajectory) + len(real_trajectory)) / 2
        normalized_similarity = 1 / (1 + distance / avg_length)
        
        return normalized_similarity

# Example evaluation
evaluator = TransferEvaluator()
test_scenarios = [
    {
        'name': 'navigation_to_goal',
        'reset': lambda: reset_navigation_env(),
        'sim_step': lambda a: sim_nav_step(a),
        'real_step': lambda a: real_nav_step(a)
    }
    # Add more scenarios...
]

transfer_results = evaluator.evaluate_transfer(sim_policy, real_robot, test_scenarios)
print(f"Average transfer success: {np.mean([r['transfer_ratio'] for r in transfer_results.values()])}")
```

## Best Practices for Sim-to-Real Transfer

### 1. Progressive Domain Randomization
Start with minimal randomization and gradually increase it as the policy improves.

### 2. Systematic Validation
Always validate performance on a few real robots or setups before deployment.

### 3. Ensemble Methods
Use multiple policies trained with different randomizations to increase robustness.

### 4. Safety Mechanisms
Implement safety checks and fallback behaviors when real-world performance degrades.

### 5. Continual Learning
Design systems that can adapt and improve when deployed in the real world.

## Hands-On Exercise
Implement a complete sim-to-real transfer pipeline for a simple navigation task:
1. Create a simulated environment with domain randomization
2. Train a navigation policy in simulation
3. Apply system identification to tune simulation parameters
4. Test the policy on a real robot or more realistic simulation
5. Evaluate transfer performance and identify improvement areas

This exercise will provide practical experience with the challenges and techniques involved in sim-to-real transfer.