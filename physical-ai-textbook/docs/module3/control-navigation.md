# Control Systems and Navigation for Humanoid Robots

## Overview
This section covers advanced control systems and navigation techniques specifically tailored for humanoid robots. We'll explore how to implement stable bipedal locomotion, dynamic balance control, and multi-modal navigation systems that leverage the unique capabilities of humanoid platforms.

## Learning Objectives
By the end of this module, students will be able to:
- Implement balance control systems for humanoid robots
- Design gait planning and execution algorithms
- Integrate perception and navigation for humanoid platforms
- Apply bio-inspired control strategies
- Analyze and optimize humanoid locomotion performance

## Table of Contents
1. [Humanoid Balance Control](#humanoid-balance-control)
2. [Bipedal Locomotion Control](#bipedal-locomotion-control)
3. [Multi-Modal Navigation Systems](#multi-modal-navigation-systems)
4. [Bio-Inspired Control Strategies](#bio-inspired-control-strategies)
5. [Hands-On: Implementing a Walking Controller](#hands-on-implementing-a-walking-controller)

## Humanoid Balance Control

### Fundamentals of Humanoid Balance

Humanoid balance control is one of the most challenging aspects of humanoid robotics. Unlike wheeled or tracked robots, humanoids must maintain balance on two legs while navigating complex environments.

```python
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy import signal
from scipy.spatial.transform import Rotation as R

class HumanoidBalanceController:
    """
    Advanced humanoid balance control system based on center of mass and 
    center of pressure management
    """
    def __init__(self, robot_mass=70.0, com_height=0.8, g=9.81):
        self.mass = robot_mass
        self.com_height = com_height  # Height of center of mass above ground
        self.g = g  # Gravitational acceleration
        
        # Control parameters
        self.com_kp = 100.0  # Center of mass position gain
        self.com_kd = 20.0   # Center of mass velocity gain
        self.omega = np.sqrt(g / com_height)  # Natural frequency of inverted pendulum
        
        # ZMP (Zero Moment Point) control parameters
        self.zmp_kp = 50.0
        self.zmp_kd = 10.0
        
        # Joint control parameters
        self.joint_kp = 200.0  # Joint position gain
        self.joint_kd = 15.0   # Joint velocity gain
        
        # Initialize state variables
        self.com_pos = np.zeros(3)  # [x, y, z]
        self.com_vel = np.zeros(3)
        self.com_acc = np.zeros(3)
        
        self.com_pos_des = np.zeros(3)
        self.com_vel_des = np.zeros(3)
        self.com_acc_des = np.zeros(3)
        
        self.support_polygon = self._calculate_initial_support_polygon()
        
        # Balance control strategy
        self.control_strategy = 'com_zmp_control'  # 'com_zmp_control', 'ankle_strategy', 'hip_strategy'
        
        # Sensor fusion for state estimation
        self.state_estimator = ExtendedKalmanFilter(imu_enabled=True, vision_enabled=True)
    
    def _calculate_initial_support_polygon(self):
        """
        Calculate initial support polygon based on foot positions
        For bipedal stance with feet placed shoulder-width apart
        """
        # Typical humanoid foot dimensions and spacing
        foot_length = 0.25  # meters
        foot_width = 0.12
        foot_separation = 0.2  # Shoulder width / 2
        foot_position = 0.05  # Offset from body centerline
        
        # Define vertices of support polygon (convex hull of both feet)
        left_foot_center = np.array([0, foot_separation/2, 0])
        right_foot_center = np.array([0, -foot_separation/2, 0])
        
        # Calculate vertices for each foot
        left_vertices = np.array([
            [left_foot_center[0] - foot_length/2, left_foot_center[1] - foot_width/2, 0],
            [left_foot_center[0] - foot_length/2, left_foot_center[1] + foot_width/2, 0],
            [left_foot_center[0] + foot_length/2, left_foot_center[1] + foot_width/2, 0],
            [left_foot_center[0] + foot_length/2, left_foot_center[1] - foot_width/2, 0]
        ])
        
        right_vertices = np.array([
            [right_foot_center[0] - foot_length/2, right_foot_center[1] - foot_width/2, 0],
            [right_foot_center[0] - foot_length/2, right_foot_center[1] + foot_width/2, 0],
            [right_foot_center[0] + foot_length/2, right_foot_center[1] + foot_width/2, 0],
            [right_foot_center[0] + foot_length/2, right_foot_center[1] - foot_width/2, 0]
        ])
        
        # Support polygon is convex hull of all foot vertices
        support_vertices = np.vstack([left_vertices, right_vertices])
        
        return support_vertices
    
    def compute_balance_control(self, current_state):
        """
        Compute balance control commands based on current state
        current_state: Dictionary containing CoM position, velocity, orientation, etc.
        """
        # Extract current state
        self.com_pos = current_state['com_position']
        self.com_vel = current_state['com_velocity']
        self.com_acc = current_state['com_acceleration']
        
        self.orientation = current_state['orientation']
        self.angular_velocity = current_state['angular_velocity']
        
        # Calculate desired ZMP based on desired CoM trajectory
        desired_zmp = self._calculate_desired_zmp()
        
        # Calculate current ZMP
        current_zmp = self._calculate_current_zmp(current_state)
        
        # Select control strategy based on stability margin
        strategy = self._select_control_strategy(current_zmp, desired_zmp)
        
        if strategy == 'ankle_strategy':
            control_commands = self._ankle_control_strategy(current_state, desired_zmp)
        elif strategy == 'hip_strategy':
            control_commands = self._hip_control_strategy(current_state, desired_zmp)
        elif strategy == 'com_zmp_control':
            control_commands = self._com_zmp_control(current_state, desired_zmp)
        elif strategy == 'stepping_strategy':
            control_commands = self._stepping_strategy(current_state)
        else:
            # Default: CoM-ZMP controller
            control_commands = self._com_zmp_control(current_state, desired_zmp)
        
        return control_commands
    
    def _calculate_desired_zmp(self):
        """Calculate desired ZMP based on CoM trajectory"""
        # For a desired CoM trajectory, the corresponding ZMP can be calculated
        
        # Using inverted pendulum model: ZMP = CoM - (CoM_height / gravity) * CoM_acceleration
        if self.com_height > 0:
            zmp_des_x = self.com_pos_des[0] - (self.com_height / self.g) * self.com_acc_des[0]
            zmp_des_y = self.com_pos_des[1] - (self.com_height / self.g) * self.com_acc_des[1]
        else:
            zmp_des_x = self.com_pos_des[0]
            zmp_des_y = self.com_pos_des[1]
        
        return np.array([zmp_des_x, zmp_des_y, self.com_pos[2] - self.com_height])  # ZMP at ground level
    
    def _calculate_current_zmp(self, state):
        """Calculate current ZMP from force/torque measurements"""
        # In simulation, this would use force/torque sensors in feet
        # For this example, estimate from CoM dynamics
        com_pos = state['com_position']
        com_acc = state['com_acceleration']
        
        if self.com_height > 0:
            zmp_x = com_pos[0] - (self.com_height / self.g) * com_acc[0]
            zmp_y = com_pos[1] - (self.com_height / self.g) * com_acc[1]
        else:
            zmp_x = com_pos[0]
            zmp_y = com_pos[1]
        
        return np.array([zmp_x, zmp_y, com_pos[2] - self.com_height])
    
    def _select_control_strategy(self, current_zmp, desired_zmp):
        """
        Select appropriate balance control strategy based on stability margin
        """
        # Calculate distance between current and desired ZMP
        zmp_error = np.linalg.norm(current_zmp[:2] - desired_zmp[:2])
        
        # Calculate support margin
        support_distance = self._distance_to_support_boundary(current_zmp[:2])
        
        # Define strategy selection criteria
        if support_distance < 0.02:  # 2cm from boundary
            return 'stepping_strategy'  # Step needed to expand support
        elif support_distance < 0.05:  # 5cm from boundary
            return 'hip_strategy'  # Need stronger control
        elif zmp_error < 0.05:  # 5cm error
            return 'ankle_strategy'  # Small corrections needed
        else:
            return 'com_zmp_control'  # General CoM control
    
    def _distance_to_support_boundary(self, point):
        """
        Calculate distance from a point to the boundary of the support polygon
        """
        # Use scipy to find distance to convex hull
        from scipy.spatial.distance import cdist
        
        # For simplicity, calculate distance to each vertex and edge
        min_dist = float('inf')
        
        for i in range(len(self.support_polygon)):
            p1 = self.support_polygon[i]
            p2 = self.support_polygon[(i+1) % len(self.support_polygon)]
            
            # Distance to line segment
            dist_to_edge = self._distance_point_to_segment(point, p1[:2], p2[:2])
            min_dist = min(min_dist, dist_to_edge)
        
        return min_dist
    
    def _distance_point_to_segment(self, point, seg_start, seg_end):
        """
        Calculate distance from point to line segment
        """
        # Vector from segment start to point
        p_vec = point - seg_start
        # Vector along segment
        w_vec = seg_end - seg_start
        
        # Length squared of segment
        seg_len_sq = np.dot(w_vec, w_vec)
        
        if seg_len_sq == 0:  # Degenerate segment
            return np.linalg.norm(p_vec)
        
        # Project point onto line
        t = max(0, min(1, np.dot(p_vec, w_vec) / seg_len_sq))
        
        # Closest point on segment
        projection = seg_start + t * w_vec
        
        # Distance to closest point
        return np.linalg.norm(point - projection)
    
    def _ankle_control_strategy(self, state, desired_zmp):
        """
        Ankle strategy: Use ankle joints to correct small imbalances
        Most efficient for small perturbations
        """
        current_zmp = self._calculate_current_zmp(state)
        zmp_error = desired_zmp[:2] - current_zmp[:2]
        
        # Calculate required ankle torques to correct ZMP error
        # Simple model: ankle torque = Kp * ZMP error
        ankle_x_torque = self.zmp_kp * zmp_error[0] - self.zmp_kd * (current_zmp[0] - self.prev_zmp[0]) if hasattr(self, 'prev_zmp') else 0
        ankle_y_torque = self.zmp_kp * zmp_error[1] - self.zmp_kd * (current_zmp[1] - self.prev_zmp[1]) if hasattr(self, 'prev_zmp') else 0
        
        # Convert torques to joint angles (this would involve inverse dynamics)
        # For now, return simple ankle commands
        ankle_angles = {
            'left_ankle_roll': ankle_y_torque * 0.01,  # Convert torque to angle
            'left_ankle_pitch': ankle_x_torque * 0.01,
            'right_ankle_roll': -ankle_y_torque * 0.01,  # Opposite for right foot
            'right_ankle_pitch': ankle_x_torque * 0.01
        }
        
        # Store for derivative calculation
        self.prev_zmp = current_zmp.copy()
        
        return {
            'strategy': 'ankle',
            'ankle_angles': ankle_angles,
            'torques': {'ankle_x': ankle_x_torque, 'ankle_y': ankle_y_torque}
        }
    
    def _hip_control_strategy(self, state, desired_zmp):
        """
        Hip strategy: Use hip joints for larger balance corrections
        """
        # Calculate required CoM adjustment to bring ZMP back to desired
        com_error = desired_zmp[:2] - self.com_pos[:2]
        
        # Use hip joints to shift CoM
        hip_roll = com_error[1] * 0.05  # Proportional to lateral error
        hip_pitch = com_error[0] * 0.03  # Proportional to forward/backward error
        
        return {
            'strategy': 'hip',
            'hip_angles': {
                'left_hip_roll': hip_roll,
                'left_hip_pitch': hip_pitch,
                'right_hip_roll': -hip_roll,  # Opposite for stability
                'right_hip_pitch': hip_pitch
            },
            'com_adjustment': com_error
        }
    
    def _com_zmp_control(self, state, desired_zmp):
        """
        CoM-ZMP controller: Direct control of CoM to achieve desired ZMP
        """
        current_zmp = self._calculate_current_zmp(state)
        zmp_error = desired_zmp[:2] - current_zmp[:2]
        
        # Calculate required CoM acceleration to achieve desired ZMP
        if self.com_height > 0:
            # From inverted pendulum model: zmp_error = -(height/gravity) * com_acceleration
            required_com_acc = -zmp_error * (self.g / self.com_height)
        else:
            required_com_acc = np.zeros(2)
        
        # Calculate required CoM position (integrating acceleration)
        dt = 0.01  # Control loop time step
        required_com_vel = self.com_vel[:2] + required_com_acc * dt
        required_com_pos = self.com_pos[:2] + required_com_vel * dt
        
        # Generate joint commands to achieve required CoM movement
        joint_commands = self._calculate_com_control_commands(required_com_pos, required_com_vel)
        
        return {
            'strategy': 'com_zmp',
            'com_commands': {
                'position': required_com_pos,
                'velocity': required_com_vel,
                'acceleration': required_com_acc
            },
            'joint_commands': joint_commands
        }
    
    def _calculate_com_control_commands(self, desired_com_pos, desired_com_vel):
        """
        Calculate joint commands to achieve desired CoM position and velocity
        This would typically use inverse kinematics or whole-body control
        """
        # Simplified approach - in reality, would use Jacobian transpose or null-space methods
        joint_commands = {}
        
        # For a humanoid, control key joints to move CoM
        # This is highly simplified - full implementation would use complex whole-body control
        com_pos_error = desired_com_pos - self.com_pos[:2]
        
        # Adjust trunk and hip joints to move CoM
        joint_commands['trunk_pitch'] = com_pos_error[0] * 0.1  # Forward/backward
        joint_commands['trunk_roll'] = com_pos_error[1] * 0.1   # Lateral
        
        # Adjust hip joints for stability
        joint_commands['left_hip_roll'] = -com_pos_error[1] * 0.05
        joint_commands['right_hip_roll'] = com_pos_error[1] * 0.05
        
        return joint_commands

class ExtendedKalmanFilter:
    """
    EKF for state estimation combining IMU, force sensors, and vision
    """
    def __init__(self, imu_enabled=True, vision_enabled=True):
        self.imu_enabled = imu_enabled
        self.vision_enabled = vision_enabled
        
        # State: [com_x, com_y, com_z, com_dx, com_dy, com_dz, roll, pitch, yaw, droll, dpitch, dyaw]
        self.state_dim = 12
        self.state = np.zeros(self.state_dim)
        self.covariance = np.eye(self.state_dim) * 0.1  # Initial uncertainty
        
        # Process noise
        self.process_noise = np.eye(self.state_dim) * 0.01
        
        # Measurement noise (will be updated based on sensor availability)
        self.measurement_noise = {
            'imu': np.eye(6) * 0.01,  # Accel + gyro
            'force': np.eye(3) * 0.05,  # Force measurements
            'vision': np.eye(3) * 0.02   # Position measurements
        }
    
    def predict(self, dt, control_input=None):
        """
        Prediction step of EKF
        """
        # State transition model (simplified)
        F = np.eye(self.state_dim)
        
        # For position: x_new = x_old + dx*dt
        # For velocity: dx_new = dx_old + ddx*dt
        # For orientation: (simplified linearized model)
        
        # Position integration
        F[0:3, 3:6] = np.eye(3) * dt  # Position from velocity
        F[3:6, 6:9] = np.eye(3) * dt  # Velocity from acceleration (simplified)
        
        # Orientation integration (simplified)
        F[6:9, 9:12] = np.eye(3) * dt  # Orientation from angular velocity
        
        # Predict state and covariance
        self.state = F @ self.state
        if control_input is not None:
            # Add control effect to state prediction
            self.state += self._control_jacobian() @ control_input * dt
        
        self.covariance = F @ self.covariance @ F.T + self.process_noise
    
    def update(self, measurement, measurement_type='imu'):
        """
        Update step of EKF with measurement
        measurement_type: 'imu', 'force', 'vision', 'contact'
        """
        if measurement_type not in self.measurement_noise:
            return
        
        # Define measurement matrix H
        if measurement_type == 'imu':
            # IMU measures linear acceleration and angular velocity
            # State: [pos, vel, orient, ang_vel]
            H = np.zeros((6, self.state_dim))
            H[3:6, 9:12] = np.eye(3)  # Angular velocity measurements
            # Linear acceleration would be derived from state and gravity
            
        elif measurement_type == 'force':
            # Force sensors measure ground reaction forces
            H = np.zeros((3, self.state_dim))
            H[0:3, 3:6] = np.eye(3)  # Simplified mapping from velocity to force
        
        elif measurement_type == 'vision':
            # Vision measures position
            H = np.zeros((3, self.state_dim))
            H[0:3, 0:3] = np.eye(3)  # Direct position measurements
        
        # Innovation
        innovation = measurement - H @ self.state
        innovation_covariance = H @ self.covariance @ H.T + self.measurement_noise[measurement_type]
        
        # Kalman gain
        kalman_gain = self.covariance @ H.T @ np.linalg.inv(innovation_covariance)
        
        # Update state and covariance
        self.state = self.state + kalman_gain @ innovation
        self.covariance = (np.eye(self.state_dim) - kalman_gain @ H) @ self.covariance

def create_balance_controller_config():
    """
    Configuration for humanoid balance controller
    """
    config = {
        'robot_parameters': {
            'mass': 70.0,  # kg
            'com_height': 0.82,  # meters
            'gravity': 9.81,
            'foot_separation': 0.2,  # meters (shoulder width / 2)
            'foot_size': [0.25, 0.12]  # length, width
        },
        'control_gains': {
            'com_kp': 100.0,
            'com_kd': 20.0,
            'zmp_kp': 50.0,
            'zmp_kd': 10.0,
            'joint_kp': 200.0,
            'joint_kd': 15.0
        },
        'safety_limits': {
            'max_ankle_torque': 40.0,  # Nm
            'max_hip_torque': 100.0,   # Nm
            'max_com_velocity': 0.5,   # m/s
            'max_com_acceleration': 2.0,  # m/s^2
            'max_lean_angle': 0.3       # radians (~17 degrees)
        },
        'control_strategy_thresholds': {
            'ankle_strategy_max_error': 0.05,  # meters ZMP error
            'hip_strategy_max_error': 0.1,     # meters ZMP error
            'stepping_strategy_min_distance': 0.02  # meters to support boundary
        }
    }
    return config
```

### Whole-Body Control for Balance

```python
class WholeBodyBalancer:
    """
    Whole-body balance control using inverse kinematics optimization
    """
    def __init__(self, robot_model):
        self.robot_model = robot_model
        self.tasks = []  # List of prioritized control tasks
        self.jacobian_cache = {}  # Cache for Jacobian matrices
        
        # Optimization parameters
        self.regularization = 1e-4
        self.constraint_violation_tol = 1e-6
        
        # Initialize with basic balance tasks
        self._initialize_balance_tasks()
    
    def _initialize_balance_tasks(self):
        """
        Initialize basic balance control tasks
        """
        # Primary task: Maintain CoM position
        com_task = {
            'name': 'com_balance',
            'type': 'position',
            'target': np.array([0.0, 0.0, 0.8]),  # Default CoM position
            'gain': 1.0,
            'priority': 1,
            'weights': np.array([1.0, 1.0, 0.1])  # Less weight on z (height)
        }
        
        # Secondary task: Maintain ZMP within support polygon
        zmp_task = {
            'name': 'zmp_stability',
            'type': 'constraint',
            'target': 'support_polygon',  # Will be computed dynamically
            'gain': 0.8,
            'priority': 2,
            'weights': np.array([1.0, 1.0])
        }
        
        # Tertiary task: Maintain trunk orientation (upright)
        trunk_task = {
            'name': 'trunk_upright',
            'type': 'orientation',
            'target': np.array([0.0, 0.0, 0.0]),  # Zero roll and pitch
            'gain': 0.5,
            'priority': 3,
            'weights': np.array([1.0, 1.0, 0.1])  # Less on yaw
        }
        
        self.tasks = [com_task, zmp_task, trunk_task]
    
    def compute_control_command(self, current_state, external_forces=None):
        """
        Compute optimal control command using prioritized task optimization
        """
        # Calculate current task values
        current_task_values = self._calculate_current_tasks(current_state)
        
        # Build optimization problem (Quadratic Program)
        # min ||Ax - b||² + λ||x||²
        # subject to Cx ≤ d, Gx = h
        
        # For now, implement a simplified prioritized inverse kinematics
        joint_velocities = self._compute_prioritized_control(current_state, current_task_values)
        
        # Convert joint velocities to joint positions for the next control cycle
        dt = 0.01  # 100 Hz control
        current_joints = current_state.get('joint_positions', np.zeros(self.robot_model.num_joints))
        target_joints = current_joints + joint_velocities * dt
        
        # Apply joint limits
        joint_limits = self.robot_model.joint_limits
        target_joints = np.clip(target_joints, joint_limits[:, 0], joint_limits[:, 1])
        
        return {
            'joint_positions': target_joints,
            'joint_velocities': joint_velocities,
            'task_contributions': self._calculate_task_contributions(joint_velocities),
            'optimization_status': 'converged'
        }
    
    def _calculate_current_tasks(self, state):
        """
        Calculate current values of all tasks
        """
        current_values = {}
        
        for task in self.tasks:
            if task['type'] == 'position':
                # Calculate current position of the relevant body part
                if task['name'] == 'com_balance':
                    current_values[task['name']] = state['com_position']
                elif 'end_effector' in task['name']:
                    # Calculate end-effector position
                    ee_idx = self._get_end_effector_index(task['name'])
                    current_values[task['name']] = self._calculate_end_effector_pos(state['joint_positions'], ee_idx)
            
            elif task['type'] == 'orientation':
                # Calculate current orientation
                if task['name'] == 'trunk_upright':
                    current_values[task['name']] = state['trunk_orientation']
            
            elif task['type'] == 'constraint':
                # Calculate current constraint value (like ZMP)
                if task['name'] == 'zmp_stability':
                    current_values[task['name']] = self._calculate_current_zmp(state)
        
        return current_values
    
    def _compute_prioritized_control(self, state, current_tasks):
        """
        Compute control using prioritized optimization
        """
        # For this implementation, we'll use a simplified method
        # In practice, this would use full quadratic programming
            
        # Start with primary task (highest priority)
        primary_task = self.tasks[0]
        target_primary = primary_task['target']
        current_primary = current_tasks[primary_task['name']]
        error_primary = target_primary - current_primary
        
        # Calculate required joint velocities to minimize primary task error
        jacobian_primary = self._get_jacobian_for_task(primary_task, state)
        
        # Inverse kinematics: dq = J# * dx + N * null_task
        # where J# is pseudoinverse and N is null-space projector
        
        # Calculate pseudoinverse
        J_pseudo = self._weighted_pseudoinverse(jacobian_primary, np.ones(len(jacobian_primary)))
        joint_vel_primary = J_pseudo @ error_primary * primary_task['gain']
        
        # For secondary tasks, use null space
        remaining_velocity = joint_vel_primary.copy()
        
        for task in self.tasks[1:]:  # Secondary, tertiary tasks...
            if task['name'] in current_tasks:
                target_secondary = task['target']
                current_secondary = current_tasks[task['name']]
                
                if task['type'] in ['position', 'orientation']:
                    error_secondary = target_secondary - current_secondary
                    
                    jacobian_secondary = self._get_jacobian_for_task(task, state)
                    
                    # Calculate null space projection matrix
                    P_null = self._calculate_null_space_projection(jacobian_primary)
                    
                    # Apply secondary task in null space
                    J_sec_null = jacobian_secondary @ P_null
                    
                    if np.linalg.matrix_rank(J_sec_null) > 0:
                        J_sec_pseudo = self._weighted_pseudoinverse(J_sec_null, task['weights'])
                        joint_vel_secondary = P_null @ J_sec_pseudo @ error_secondary * task['gain']
                        
                        # Add to remaining velocity (with priority weighting)
                        remaining_velocity += joint_vel_secondary * (task['priority'] / self.tasks[0]['priority'])
        
        return remaining_velocity
    
    def _get_jacobian_for_task(self, task, state):
        """
        Get Jacobian matrix for specific task
        """
        task_key = f"{task['name']}_{hash(str(state.get('joint_positions', [])))}"
        
        if task_key not in self.jacobian_cache:
            # Calculate Jacobian based on task type
            if task['name'] == 'com_balance':
                jacobian = self._calculate_com_jacobian(state['joint_positions'])
            elif 'end_effector' in task['name']:
                ee_idx = self._get_end_effector_index(task['name'])
                jacobian = self._calculate_end_effector_jacobian(state['joint_positions'], ee_idx)
            elif task['name'] == 'trunk_upright':
                jacobian = self._calculate_trunk_orientation_jacobian(state['joint_positions'])
            elif task['name'] == 'zmp_stability':
                jacobian = self._calculate_zmp_jacobian(state['joint_positions'])
            
            self.jacobian_cache[task_key] = jacobian
        else:
            jacobian = self.jacobian_cache[task_key]
        
        return jacobian
    
    def _calculate_com_jacobian(self, joint_angles):
        """
        Calculate Center of Mass Jacobian
        This is a simplified version - in reality, requires full robot kinematics
        """
        # In practice, this would use the robot's kinematic model
        # to calculate how joint velocities affect CoM velocity
        
        # For a 28-DOF humanoid, CoM Jacobian is 3 x 28
        # This is a placeholder implementation
        n_joints = len(joint_angles) if isinstance(joint_angles, (list, np.ndarray)) else 28
        com_jacobian = np.zeros((3, n_joints))
        
        # Simplified: assume each joint contributes to CoM based on its location
        # This would be calculated using the robot's actual kinematics
        for i in range(n_joints):
            # Each joint affects CoM position based on its kinematic chain
            # This is a placeholder - real calculation would use partial derivatives
            com_jacobian[:, i] = np.random.uniform(-0.1, 0.1, 3)  # Placeholder values
        
        return com_jacobian
    
    def _calculate_end_effector_jacobian(self, joint_angles, ee_index):
        """
        Calculate end-effector position Jacobian
        """
        # This would use forward kinematics to calculate the end-effector Jacobian
        # Placeholder implementation
        n_joints = len(joint_angles)
        ee_jacobian = np.zeros((6, n_joints))  # 6 DOF (position + orientation)
        
        # Real implementation would use robot kinematics
        # For now, return a random matrix
        ee_jacobian = np.random.randn(6, n_joints) * 0.1
        
        return ee_jacobian
    
    def _weighted_pseudoinverse(self, matrix, weights):
        """
        Calculate weighted pseudoinverse for inverse kinematics
        """
        # Apply weights to matrix rows/columns if needed
        if weights is not None and len(weights) == matrix.shape[1]:
            # Weight columns (for joint space weighting)
            W = np.diag(weights)
            weighted_matrix = matrix @ W
            pinv = np.linalg.pinv(weighted_matrix)
            return W @ pinv
        else:
            # Standard pseudoinverse
            return np.linalg.pinv(matrix, rcond=1e-4)
    
    def _calculate_null_space_projection(self, primary_jacobian):
        """
        Calculate null space projection matrix I - J#J
        """
        J_pseudo = self._weighted_pseudoinverse(primary_jacobian, np.ones(primary_jacobian.shape[1]))
        n_joints = primary_jacobian.shape[1]
        null_proj = np.eye(n_joints) - J_pseudo @ primary_jacobian
        return null_proj

class BalanceStabilityMetrics:
    """
    Metrics for evaluating balance stability and performance
    """
    def __init__(self):
        self.metrics_history = []
        self.com_stability_threshold = 0.05  # meters
        self.zmp_stability_threshold = 0.02  # meters inside support polygon
        self.angular_stability_threshold = 0.1  # radians
    
    def evaluate_stability(self, current_state, desired_state=None):
        """
        Evaluate current balance stability
        """
        stability_metrics = {}
        
        # Center of Mass stability
        com_pos = current_state['com_position']
        if desired_state:
            com_error = np.linalg.norm(com_pos - desired_state['com_position'])
        else:
            # Compare to nominal upright position
            com_error = np.linalg.norm(com_pos[:2])  # Only check X,Y position
        stability_metrics['com_stability'] = 1.0 / (1.0 + com_error)  # Higher is better
        
        # ZMP stability (within support polygon)
        zmp_pos = current_state.get('zmp_position', np.array([0, 0]))
        support_polygon = current_state.get('support_polygon', self._get_default_support_polygon())
        zmp_stability = self._distance_to_support_boundary(zmp_pos[:2], support_polygon)
        stability_metrics['zmp_stability'] = max(0, zmp_stability / self.zmp_stability_threshold)
        
        # Angular stability (trunk orientation)
        trunk_orient = current_state.get('trunk_orientation', np.array([0, 0, 0]))
        angular_error = np.linalg.norm(trunk_orient[:2])  # Roll and pitch
        stability_metrics['angular_stability'] = 1.0 / (1.0 + angular_error / self.angular_stability_threshold)
        
        # Overall stability (geometric mean of component stabilities)
        stability_metrics['overall_stability'] = (
            stability_metrics['com_stability'] * 
            stability_metrics['zmp_stability'] * 
            stability_metrics['angular_stability']
        ) ** (1.0/3.0)
        
        # Stability margin (distance to instability)
        stability_metrics['stability_margin'] = min(
            self.com_stability_threshold - com_error,
            zmp_stability,
            self.angular_stability_threshold - angular_error
        )
        
        # Record for history
        self.metrics_history.append(stability_metrics.copy())
        
        return stability_metrics
    
    def _distance_to_support_boundary(self, point, polygon_vertices):
        """
        Calculate distance from point to the boundary of support polygon
        """
        min_distance = float('inf')
        
        for i in range(len(polygon_vertices)):
            p1 = polygon_vertices[i]
            p2 = polygon_vertices[(i+1) % len(polygon_vertices)]
            
            # Distance from point to edge
            edge_vec = p2 - p1
            point_vec = point - p1
            
            edge_length_sq = np.dot(edge_vec, edge_vec)
            if edge_length_sq == 0:
                continue  # Degenerate edge
                
            t = max(0, min(1, np.dot(point_vec, edge_vec) / edge_length_sq))
            projection = p1 + t * edge_vec
            distance = np.linalg.norm(point - projection)
            
            min_distance = min(min_distance, distance)
        
        return min_distance
    
    def _get_default_support_polygon(self):
        """
        Get default support polygon (for when not walking)
        """
        # Default:双脚并立时的支撑多边形
        foot_separation = 0.2  # 20cm
        foot_size = 0.12  # 12cm width
        
        return np.array([
            [-0.1, foot_separation/2 + foot_size/2],  # Left foot top-left
            [-0.1, foot_separation/2 - foot_size/2],  # Left foot bottom-left  
            [0.1, foot_separation/2 - foot_size/2],   # Left foot bottom-right
            [0.1, foot_separation/2 + foot_size/2],   # Left foot top-right
            [0.1, -foot_separation/2 + foot_size/2],  # Right foot top-right
            [0.1, -foot_separation/2 - foot_size/2],  # Right foot bottom-right
            [-0.1, -foot_separation/2 - foot_size/2], # Right foot bottom-left
            [-0.1, -foot_separation/2 + foot_size/2]  # Right foot top-left
        ])
    
    def generate_stability_report(self):
        """
        Generate comprehensive stability report
        """
        if not self.metrics_history:
            return "No stability data collected."
        
        latest_metrics = self.metrics_history[-1]
        
        # Calculate time-averaged metrics
        avg_metrics = {}
        for key in self.metrics_history[0].keys():
            values = [m[key] for m in self.metrics_history]
            avg_metrics[key] = np.mean(values)
        
        report = {
            'current_stability': latest_metrics,
            'average_stability': avg_metrics,
            'stability_trend': self._analyze_stability_trend(),
            'risk_assessment': self._assess_stability_risk(avg_metrics),
            'recommendations': self._generate_stability_recommendations(avg_metrics)
        }
        
        return report
    
    def _analyze_stability_trend(self):
        """
        Analyze trend in stability metrics over time
        """
        if len(self.metrics_history) < 10:
            return "insufficient_data"
        
        recent_average = np.mean([
            m['overall_stability'] for m in self.metrics_history[-10:]
        ])
        earlier_average = np.mean([
            m['overall_stability'] for m in self.metrics_history[:10]
        ])
        
        if recent_average > earlier_average + 0.1:
            return "improving"
        elif recent_average < earlier_average - 0.1:
            return "deteriorating"
        else:
            return "stable"
    
    def _assess_stability_risk(self, avg_metrics):
        """
        Assess risk level based on average stability metrics
        """
        overall_score = avg_metrics.get('overall_stability', 0.5)
        
        if overall_score >= 0.8:
            return "low_risk"
        elif overall_score >= 0.5:
            return "medium_risk"
        else:
            return "high_risk"
    
    def _generate_stability_recommendations(self, avg_metrics):
        """
        Generate recommendations based on stability metrics
        """
        recommendations = []
        
        if avg_metrics.get('com_stability', 1.0) < 0.7:
            recommendations.append("Improve CoM stability: increase CoM control gains, check ZMP tracking")
        
        if avg_metrics.get('zmp_stability', 1.0) < 0.6:
            recommendations.append("Enhance ZMP stability: improve ankle control, consider stepping strategy")
        
        if avg_metrics.get('angular_stability', 1.0) < 0.6:
            recommendations.append("Improve angular stability: increase trunk stabilization, check joint compliance")
        
        if avg_metrics.get('stability_margin', 1.0) < 0.02:
            recommendations.append("Increase stability margins: reduce aggressive movements, increase control responsiveness")
        
        if not recommendations:
            recommendations.append("Current stability is adequate. Maintain current control parameters.")
        
        return recommendations

def demonstrate_balance_control():
    """
    Demonstrate balance control implementation
    """
    print("Demonstrating Humanoid Balance Control...")
    
    # Initialize balance controller
    config = create_balance_controller_config()
    balance_controller = HumanoidBalanceController(
        robot_mass=config['robot_parameters']['mass'],
        com_height=config['robot_parameters']['com_height']
    )
    
    # Simulate balance maintenance
    current_state = {
        'com_position': np.array([0.02, -0.01, config['robot_parameters']['com_height']]),
        'com_velocity': np.array([0.01, -0.005, 0.0]),
        'com_acceleration': np.array([0.001, -0.001, 0.0]),
        'orientation': np.array([0.01, -0.02, 0.005]),  # Roll, pitch, yaw
        'angular_velocity': np.array([0.02, -0.01, 0.01])
    }
    
    print(f"\nInitial state:")
    print(f"  CoM position: [{current_state['com_position'][0]:.3f}, {current_state['com_position'][1]:.3f}, {current_state['com_position'][2]:.3f}]")
    print(f"  Orientation: [{current_state['orientation'][0]:.3f}, {current_state['orientation'][1]:.3f}, {current_state['orientation'][2]:.3f}] rad")
    
    # Compute balance control
    control_commands = balance_controller.compute_balance_control(current_state)
    
    print(f"\nBalance Control Commands:")
    print(f"  Strategy: {control_commands['strategy']}")
    
    if 'ankle_angles' in control_commands:
        print(f"  Ankle commands: {control_commands['ankle_angles']}")
    
    if 'hip_angles' in control_commands:
        print(f"  Hip commands: {control_commands['hip_angles']}")
    
    if 'com_commands' in control_commands:
        cmd = control_commands['com_commands']
        print(f"  CoM commands: pos=[{cmd['position'][0]:.3f}, {cmd['position'][1]:.3f}], vel=...")
    
    # Test with perturbation
    perturbed_state = current_state.copy()
    perturbed_state['com_position'] = current_state['com_position'] + np.array([0.05, 0.0, 0.0])  # Perturb CoM
    
    control_perturbed = balance_controller.compute_balance_control(perturbed_state)
    
    print(f"\nPerturbed state (CoM shifted +5cm in X):")
    print(f"  Selected strategy: {control_perturbed['strategy']}")
    
    # Evaluate stability
    stability_evaluator = BalanceStabilityMetrics()
    stability_metrics = stability_evaluator.evaluate_stability(perturbed_state)
    
    print(f"\nStability Metrics:")
    for metric, value in stability_metrics.items():
        if isinstance(value, float):
            print(f"  {metric}: {value:.3f}")
        else:
            print(f"  {metric}: {value}")
    
    # Generate stability report
    stability_report = stability_evaluator.generate_stability_report()
    print(f"\nStability Report:")
    print(f"  Trend: {stability_report['stability_trend']}")
    print(f"  Risk Assessment: {stability_report['risk_assessment']}")
    print(f"  Recommendations:")
    for rec in stability_report['recommendations']:
        print(f"    - {rec}")

demonstrate_balance_control()
```

## Bipedal Locomotion Control

### Walking Pattern Generation

```python
class WalkingPatternGenerator:
    """
    Generate walking patterns for bipedal locomotion using various methods
    """
    def __init__(self, robot_height=0.8, step_length=0.3, step_height=0.05):
        self.robot_height = robot_height  # Height of CoM
        self.step_length = step_length
        self.step_height = step_height
        self.walk_period = 1.0  # Total time for one step cycle (s)
        
        # Walking parameters
        self.dsp_ratio = 0.2  # Double support phase ratio of total cycle
        self.ssp_ratio = 0.8  # Single support phase ratio of total cycle
        
        # Generate reference trajectories
        self.trajectory_library = self._create_trajectory_library()
    
    def _create_trajectory_library(self):
        """
        Create library of walking trajectories
        """
        trajectories = {}
        
        # Nominal walking trajectory
        trajectories['nominal'] = self._generate_nominal_walk_trajectory()
        
        # Fast walking trajectory
        trajectories['fast'] = self._generate_walk_trajectory(
            step_length=self.step_length * 1.3,
            step_period=self.walk_period * 0.7
        )
        
        # Slow walking trajectory
        trajectories['slow'] = self._generate_walk_trajectory(
            step_length=self.step_length * 0.7,
            step_period=self.walk_period * 1.4
        )
        
        # Careful walking (shorter steps, longer support)
        trajectories['careful'] = self._generate_walk_trajectory(
            step_length=self.step_length * 0.5,
            step_period=self.walk_period * 1.2,
            dsp_ratio=0.3
        )
        
        return trajectories
    
    def _generate_nominal_walk_trajectory(self):
        """
        Generate nominal walking trajectory using inverted pendulum model
        """
        # Time vector
        n_points = 100
        t = np.linspace(0, self.walk_period, n_points)
        
        # CoM trajectory using coupled oscillator model
        com_x = self._generate_com_x_trajectory(t)
        com_y = self._generate_com_y_trajectory(t)  # Lateral sway
        com_z = self._generate_com_z_trajectory(t)  # Vertical oscillation
        
        # Foot trajectories
        left_foot = self._generate_foot_trajectory(t, side='left')
        right_foot = self._generate_foot_trajectory(t, side='right')
        
        # Hip and trunk motion for balance
        trunk_roll = self._generate_trunk_oscillation(t, amplitude=0.05, freq=1.0/self.walk_period)
        trunk_pitch = self._generate_trunk_oscillation(t, amplitude=0.02, freq=2.0/self.walk_period)
        
        return {
            'time': t,
            'com_trajectory': np.column_stack([com_x, com_y, com_z]),
            'left_foot_trajectory': left_foot,
            'right_foot_trajectory': right_foot,
            'trunk_motion': np.column_stack([trunk_roll, trunk_pitch, np.zeros_like(trunk_roll)]),
            'step_timing': self._calculate_step_timing()
        }
    
    def _generate_com_x_trajectory(self, time):
        """
        Generate CoM X (forward) trajectory using 3rd order polynomial
        """
        # For a walking step, CoM moves from start to end with smooth acceleration/deceleration
        x_0 = 0  # Starting position
        x_f = self.step_length  # Final position after one step
        
        # Use 3rd order polynomial: x(t) = a0 + a1*t + a2*t^2 + a3*t^3
        # Boundary conditions: x(0)=x_0, x(T)=x_f, dx(0)=0, dx(T)=0 (start/stop stationary)
        T = self.walk_period
        
        a0 = x_0
        a1 = 0  # Zero initial velocity
        a2 = 3*(x_f - x_0) / T**2
        a3 = -2*(x_f - x_0) / T**3
        
        t_norm = time / T  # Normalize time to [0,1]
        x_trajectory = a0 + a1*(T*t_norm) + a2*(T*t_norm)**2 + a3*(T*t_norm)**3
        
        return x_trajectory
    
    def _generate_com_y_trajectory(self, time):
        """
        Generate CoM Y (lateral) trajectory for body sway
        """
        # During walking, CoM sways laterally to maintain balance
        # Maximum sway occurs at mid-stance of each foot
        T = self.walk_period
        
        # Generate periodic lateral sway
        # Max sway at mid-stance of stance leg
        frequency = 1.0 / T  # Once per step
        amplitude = 0.03  # 3cm sway
        
        # Phase modulation for proper side-to-side transfer
        phase_offset = np.pi  # 180 degree phase shift between steps
        
        # Use combination of sine waves to get proper sway pattern
        sway = amplitude * np.sin(2 * np.pi * time / T)
        
        return sway
    
    def _generate_com_z_trajectory(self, time):
        """
        Generate CoM Z (vertical) trajectory
        """
        # CoM rises during double support (push-off) and falls during single support
        T = self.walk_period
        amplitude = 0.02  # 2cm vertical oscillation
        
        # Create vertical oscillation pattern
        # Rise during push-off, fall during swing
        z_trajectory = amplitude * (
            0.5 * np.cos(2 * np.pi * time / T) +  # Primary oscillation
            0.2 * np.cos(4 * np.pi * time / T)    # Harmonic to refine shape
        )
        
        # Add upward bias during push-off phases
        push_off_phase = 0.1 * np.sin(np.pi * time / T)**2  # Push-off bias
        z_trajectory += push_off_phase
        
        # Add average height
        z_trajectory += self.robot_height
        
        return z_trajectory
    
    def _generate_foot_trajectory(self, time, side='left'):
        """
        Generate foot trajectory for one leg
        """
        T = self.walk_period
        n_points = len(time)
        
        # Initialize foot trajectory
        foot_traj = np.zeros((n_points, 3))  # [x, y, z]
        
        # Calculate support phases for this foot
        if side == 'left':
            # Left foot is in stance during first half of cycle
            stance_start = 0
            stance_end = T / 2
        else:
            # Right foot is in stance during second half of cycle
            stance_start = T / 2
            stance_end = T
        
        # X trajectory: foot moves forward during its support phase
        foot_traj[:, 0] = self._calculate_foot_x_position(time, stance_start, stance_end)
        
        # Y trajectory: foot maintains lateral position
        foot_traj[:, 1] = 0.1 if side == 'left' else -0.1  # Offset feet laterally
        
        # Z trajectory: foot lifts during swing phase
        foot_traj[:, 2] = self._calculate_foot_z_motion(time, stance_start, stance_end)
        
        return foot_traj
    
    def _calculate_foot_x_position(self, time, stance_start, stance_end):
        """
        Calculate foot X position during walking cycle
        """
        x_pos = np.zeros_like(time)
        
        for i, t in enumerate(time):
            if stance_start <= t <= stance_end:
                # Foot is in stance - moves with body (approximately)
                # Use CoM trajectory as base, with some lag
                com_x = self._generate_com_x_trajectory(np.array([t]))[0]
                
                # During stance, foot lags behind body slightly
                x_pos[i] = com_x - 0.05  # Maintain small forward offset
            else:
                # Foot is in swing phase - moves forward more
                swing_start = stance_end if stance_end < T/2 else 0
                swing_end = stance_start if stance_start > T/2 else T
                
                # Swing phase interpolation
                if swing_start < swing_end:
                    # Normal case: swing phase is contiguous
                    t_norm = (t - swing_start) / (swing_end - swing_start)
                else:
                    # Wrap-around case: swing phase spans across cycle boundary
                    if t < swing_end:
                        t_norm = t / swing_end
                    else:
                        t_norm = (t - swing_start) / (T - swing_start)
                
                # Foot moves from current stance position to next stance position
                start_x = x_pos[max(0, i-1)] if i > 0 else 0  # Current position (approximate)
                
                # Calculate where foot should be at end of swing
                end_x = self._generate_com_x_trajectory(np.full(1, t + T/2))[0] if t < T/2 else self._generate_com_x_trajectory(np.full(1, t - T/2))[0]
                
                # Interpolate during swing
                x_pos[i] = start_x + t_norm * (end_x - start_x)
        
        return x_pos
    
    def _calculate_foot_z_motion(self, time, stance_start, stance_end):
        """
        Calculate foot Z (vertical) motion during walking cycle
        """
        z_pos = np.zeros_like(time)
        
        for i, t in enumerate(time):
            if stance_start <= t <= stance_end:
                # Foot is in contact with ground
                z_pos[i] = 0.0  # Ground level
            else:
                # Foot is in swing phase
                # Calculate lift profile using 5th order polynomial for smooth motion
                swing_start, swing_end = self._get_swing_phase_bounds(stance_start, stance_end)
                
                if swing_start < t < swing_end:
                    # Normalize time within swing phase
                    t_norm = (t - swing_start) / (swing_end - swing_start)
                    
                    # 5th order polynomial for foot lift: smooth take-off and landing
                    # q(t) = a0 + a1*t + a2*t^2 + a3*t^3 + a4*t^4 + a5*t^5
                    # With boundary conditions: q(0)=q(1)=0, q'(0)=q'(1)=0, q''(0)=q''(1)=0
                    # Maximum lift at t_norm = 0.5 (mid-swing)
                    
                    lift = self.step_height * (
                        10 * t_norm**3 - 15 * t_norm**4 + 6 * t_norm**5
                    )
                    
                    z_pos[i] = max(0, lift)  # Ensure no ground penetration
                else:
                    # Handle wrap-around case
                    if t < swing_end:  # Beginning of cycle
                        t_norm = t / swing_end
                        lift = self.step_height * (
                            10 * t_norm**3 - 15 * t_norm**4 + 6 * t_norm**5
                        )
                        z_pos[i] = max(0, lift)
                    else:  # End of cycle, continuing from beginning
                        t_norm = (t - swing_start) / (T - swing_start)
                        lift = self.step_height * (
                            10 * t_norm**3 - 15 * t_norm**4 + 6 * t_norm**5
                        )
                        z_pos[i] = max(0, lift)
        
        return z_pos
    
    def _get_swing_phase_bounds(self, stance_start, stance_end):
        """
        Get swing phase bounds based on stance phase
        """
        T = self.walk_period
        
        if stance_start < stance_end:
            # Normal case: stance is contiguous
            swing_start = stance_end
            swing_end = stance_start + T  # Account for cyclic nature
        else:
            # Stance wraps around cycle boundary
            swing_start = stance_end
            swing_end = stance_start
        
        # Normalize to [0, T] range
        if swing_end > T:
            swing_end = swing_end - T
        
        return swing_start, swing_end
    
    def _generate_trunk_oscillation(self, time, amplitude=0.05, freq=1.0):
        """
        Generate trunk oscillation for balance and natural walking
        """
        return amplitude * np.sin(2 * np.pi * freq * time)
    
    def _calculate_step_timing(self):
        """
        Calculate step timing parameters
        """
        dsp_duration = self.dsp_ratio * self.walk_period
        ssp_duration = self.ssp_ratio * self.walk_period
        
        return {
            'dsp_duration': dsp_duration,
            'ssp_duration': ssp_duration,
            'dsp_start': 0,
            'ssp_start': dsp_duration,
            'next_dsp_start': ssp_duration
        }
    
    def generate_adaptive_walk_trajectory(self, desired_speed, terrain_type='flat'):
        """
        Generate walking trajectory adapted to desired speed and terrain
        """
        # Adjust step parameters based on desired speed
        speed_factor = desired_speed / (self.step_length / self.walk_period)
        
        adapted_params = {
            'step_length': self.step_length * speed_factor,
            'step_period': self.walk_period / speed_factor if speed_factor > 0 else self.walk_period,
            'step_height': self.step_height * (1 + 0.5 * (speed_factor - 1)) if speed_factor > 1 else self.step_height,  # Higher steps at higher speed
            'dsp_ratio': self.dsp_ratio * (1.2 if terrain_type == 'rough' else 0.8 if terrain_type == 'fast' else 1.0)
        }
        
        return self._generate_walk_trajectory(**adapted_params)
    
    def _generate_walk_trajectory(self, step_length, step_period, step_height=None, dsp_ratio=None):
        """
        Generate walk trajectory with custom parameters
        """
        if step_height is None:
            step_height = self.step_height
        if dsp_ratio is None:
            dsp_ratio = self.dsp_ratio
        
        # Store original parameters temporarily
        original_step_length = self.step_length
        original_walk_period = self.walk_period
        original_step_height = self.step_height
        original_dsp_ratio = self.dsp_ratio
        
        # Update parameters
        self.step_length = step_length
        self.walk_period = step_period
        self.step_height = step_height
        self.dsp_ratio = dsp_ratio
        self.ssp_ratio = 1.0 - dsp_ratio
        
        # Generate trajectory with new parameters
        trajectory = self._generate_nominal_walk_trajectory()
        
        # Restore original parameters
        self.step_length = original_step_length
        self.walk_period = original_walk_period
        self.step_height = original_step_height
        self.dsp_ratio = original_dsp_ratio
        self.ssp_ratio = 1.0 - original_dsp_ratio
        
        return trajectory

class ZMPBasedWalkingController:
    """
    ZMP-based walking control with trajectory generation and balance feedback
    """
    def __init__(self, robot_model, walk_pattern_gen):
        self.robot_model = robot_model
        self.walk_pattern_gen = walk_pattern_gen
        
        # ZMP control parameters
        self.zmp_kp = 50.0
        self.zmp_kd = 10.0
        self.com_kp = 20.0
        self.com_kd = 5.0
        
        # Walking state
        self.current_step = 0
        self.step_phase = 0.0  # 0.0 to 1.0, representing progress in current step
        self.left_foot_support = True  # True if left foot is stance foot
        
        # Reference trajectories
        self.reference_com_trajectory = None
        self.reference_foot_trajectories = None
        
        # Online trajectory adjustment
        self.terrain_adaptation_active = True
        self.obstacle_avoidance_active = True
    
    def start_walking(self, initial_support_foot='left'):
        """
        Initialize walking controller
        """
        self.current_step = 0
        self.step_phase = 0.0
        self.left_foot_support = (initial_support_foot == 'left')
        
        # Generate initial reference trajectories
        self._generate_reference_trajectories()
        
        # Initialize state
        self.current_state = {
            'com_position': np.array([0.0, 0.0, self.robot_model.com_height]),
            'com_velocity': np.zeros(3),
            'com_acceleration': np.zeros(3),
            'left_foot_position': np.array([0.0, 0.1, 0.0]),
            'right_foot_position': np.array([0.0, -0.1, 0.0]),
            'orientation': np.zeros(3),
            'angular_velocity': np.zeros(3)
        }
    
    def _generate_reference_trajectories(self):
        """
        Generate reference trajectories for walking
        """
        # Get nominal walking trajectory from pattern generator
        nominal_traj = self.walk_pattern_gen.trajectory_library['nominal']
        
        # Adjust for current walking phase
        # This would be updated continuously as walking progresses
        self.reference_com_trajectory = nominal_traj['com_trajectory']
        self.reference_left_foot = nominal_traj['left_foot_trajectory']
        self.reference_right_foot = nominal_traj['right_foot_trajectory']
        
        # Calculate ZMP reference trajectory
        self.reference_zmp_trajectory = self._calculate_zmp_from_com_traj(
            self.reference_com_trajectory
        )
    
    def _calculate_zmp_from_com_traj(self, com_trajectory):
        """
        Calculate ZMP trajectory from CoM trajectory using inverted pendulum model
        ZMP_x = CoM_x - (CoM_height / gravity) * CoM_acc_x
        """
        # Numerical differentiation to get velocity and acceleration
        dt = self.walk_pattern_gen.walk_period / len(com_trajectory)
        
        # Calculate velocity
        com_vel = np.gradient(com_trajectory, axis=0) / dt
        
        # Calculate acceleration  
        com_acc = np.gradient(com_vel, axis=0) / dt
        
        # Calculate ZMP using inverted pendulum model
        zmp_trajectory = np.zeros_like(com_trajectory)
        
        if self.robot_model.com_height > 0:
            g = 9.81
            for i in range(len(com_trajectory)):
                zmp_trajectory[i, 0] = com_trajectory[i, 0] - (self.robot_model.com_height / g) * com_acc[i, 0]
                zmp_trajectory[i, 1] = com_trajectory[i, 1] - (self.robot_model.com_height / g) * com_acc[i, 1]
                zmp_trajectory[i, 2] = 0  # ZMP is on ground plane
        else:
            zmp_trajectory[:, :2] = com_trajectory[:, :2]  # If no height, ZMP = CoM projection
        
        return zmp_trajectory
    
    def compute_walking_step(self, current_state, perception_data):
        """
        Compute walking control for current step based on state and perception
        """
        # Update walking phase based on time
        dt = 0.01  # Assuming 100 Hz control frequency
        self.step_phase += dt / self.walk_pattern_gen.walk_period
        
        if self.step_phase >= 1.0:
            # Next step
            self.current_step += 1
            self.step_phase = 0.0
            self.left_foot_support = not self.left_foot_support  # Switch support foot
        
        # Get reference values for current phase
        ref_idx = int(self.step_phase * len(self.reference_com_trajectory))
        if ref_idx >= len(self.reference_com_trajectory):
            ref_idx = len(self.reference_com_trajectory) - 1
        
        ref_com = self.reference_com_trajectory[ref_idx]
        ref_zmp = self.reference_zmp_trajectory[ref_idx]
        
        # Calculate current ZMP from state (simplified)
        current_zmp = self._calculate_current_zmp(current_state)
        
        # Calculate ZMP error
        zmp_error = ref_zmp[:2] - current_zmp[:2]
        
        # Calculate CoM error
        com_error = ref_com - current_state['com_position']
        
        # Generate balance control commands using ZMP feedback
        balance_commands = self._generate_balance_control(
            zmp_error, com_error, current_state
        )
        
        # Generate foot trajectory commands
        foot_commands = self._generate_foot_control(
            current_state, perception_data, ref_idx
        )
        
        # Generate hip/trunk compensation for balance
        posture_commands = self._generate_posture_compensation(
            zmp_error, com_error, current_state
        )
        
        # Combine all commands
        combined_commands = self._combine_commands(
            balance_commands, foot_commands, posture_commands
        )
        
        return combined_commands
    
    def _calculate_current_zmp(self, state):
        """
        Calculate current ZMP from robot state
        In simulation, we approximate using CoM dynamics
        """
        com_pos = state['com_position']
        com_acc = state['com_acceleration']
        
        g = 9.81
        if self.robot_model.com_height > 0:
            zmp_x = com_pos[0] - (self.robot_model.com_height / g) * com_acc[0]
            zmp_y = com_pos[1] - (self.robot_model.com_height / g) * com_acc[1]
        else:
            zmp_x = com_pos[0]
            zmp_y = com_pos[1]
        
        return np.array([zmp_x, zmp_y, 0.0])
    
    def _generate_balance_control(self, zmp_error, com_error, current_state):
        """
        Generate balance control commands using ZMP feedback
        """
        # ZMP-based control for CoM
        zmp_feedback = self.zmp_kp * zmp_error
        
        # CoM position feedback
        com_feedback = self.com_kp * com_error
        
        # Combine feedback terms
        balance_command = {
            'com_force': zmp_feedback + com_feedback[:2],  # Force in X-Y plane
            'com_torque': np.array([0, 0, 0])  # For now, just force control
        }
        
        return balance_command
    
    def _generate_foot_control(self, current_state, perception_data, ref_idx):
        """
        Generate foot trajectory control commands
        """
        if self.left_foot_support:
            # Right foot is swinging, left foot is stance
            stance_foot = 'left'
            swing_foot = 'right'
            ref_swing = self.reference_right_foot[ref_idx]
        else:
            # Left foot is swinging, right foot is stance  
            stance_foot = 'right'
            swing_foot = 'left'
            ref_swing = self.reference_left_foot[ref_idx]
        
        # Calculate swing foot error
        current_swing_pos = current_state[f'{swing_foot}_foot_position']
        foot_error = ref_swing - current_swing_pos
        
        # Generate foot trajectory commands
        foot_commands = {
            'stance_foot': stance_foot,
            'swing_foot': swing_foot,
            'swing_target': ref_swing,
            'swing_error': foot_error,
            'ankle_control': self._calculate_ankle_control(foot_error, current_state, swing_foot)
        }
        
        # Terrain adaptation based on perception data
        if self.terrain_adaptation_active and perception_data:
            terrain_adjustment = self._adapt_to_terrain(perception_data, swing_foot)
            foot_commands.update(terrain_adjustment)
        
        return foot_commands
    
    def _calculate_ankle_control(self, foot_error, current_state, foot_type):
        """
        Calculate ankle control commands to achieve desired foot trajectory
        """
        # Calculate required ankle torques/positions to move foot
        # This would use inverse kinematics in practice
        
        ankle_control = {
            'pitch': foot_error[0] * 0.1,  # Map X error to pitch
            'roll': foot_error[1] * 0.1,   # Map Y error to roll  
            'yaw': foot_error[2] * 0.05    # Small Z correction via yaw
        }
        
        return ankle_control
    
    def _adapt_to_terrain(self, perception_data, swing_foot):
        """
        Adapt foot trajectory based on terrain perception
        """
        terrain_adjustment = {}
        
        # Analyze terrain data to modify foot trajectory
        if 'terrain_height_map' in perception_data:
            height_map = perception_data['terrain_height_map']
            foot_pos = perception_data.get(f'{swing_foot}_foot_target', np.array([0.0, 0.0, 0.0]))
            
            # Check terrain height at target position
            terrain_height = self._interpolate_terrain_height(
                foot_pos[0], foot_pos[1], height_map
            )
            
            # Adjust foot height to accommodate terrain
            terrain_adjustment['foot_height_adjustment'] = terrain_height
        
        # Obstacle avoidance
        if self.obstacle_avoidance_active and 'obstacles' in perception_data:
            obstacles = perception_data['obstacles']
            foot_target = perception_data.get(f'{swing_foot}_foot_target', np.array([0.0, 0.0, 0.0]))
            
            avoidance_adjustment = self._avoid_obstacles(foot_target, obstacles)
            terrain_adjustment['obstacle_avoidance'] = avoidance_adjustment
        
        return terrain_adjustment
    
    def _interpolate_terrain_height(self, x, y, height_map):
        """
        Interpolate terrain height at given (x,y) coordinates
        """
        # Simplified: assume height_map is a 2D array with known resolution
        # In practice, this would use proper coordinate transformation
        return 0.0  # Placeholder
    
    def _avoid_obstacles(self, foot_target, obstacles):
        """
        Calculate obstacle avoidance adjustments
        """
        avoidance_vector = np.zeros(3)
        
        for obstacle in obstacles:
            obs_pos = np.array(obstacle['position'][:2])  # X, Y only
            target_xy = foot_target[:2]
            
            # Calculate distance and direction
            direction = target_xy - obs_pos
            distance = np.linalg.norm(direction)
            
            if distance < 0.5:  # Within 50cm of obstacle
                # Calculate avoidance force away from obstacle
                if distance > 0:
                    direction_normalized = direction / distance
                    strength = (0.5 - distance) * 0.1  # Stronger when closer
                    avoidance_vector[:2] += strength * direction_normalized
                else:
                    # Emergency: obstacle is exactly at foot position
                    avoidance_vector[:2] += np.random.uniform(-0.1, 0.1, 2)
        
        return avoidance_vector
    
    def _generate_posture_compensation(self, zmp_error, com_error, current_state):
        """
        Generate posture compensation for balance
        """
        # Calculate trunk adjustments to help with balance
        trunk_compensation = {
            'roll_compensation': -zmp_error[1] * 0.3,  # Correct lateral imbalance with roll
            'pitch_compensation': zmp_error[0] * 0.2,   # Correct fore-aft imbalance with pitch
            'hip_adjustment': -com_error[:2] * 0.1     # Small hip adjustments for CoM control
        }
        
        return trunk_compensation
    
    def _combine_commands(self, balance_cmd, foot_cmd, posture_cmd):
        """
        Combine different control commands into final joint commands
        """
        # This would use whole-body control in practice
        # For this example, return the command dictionaries
        combined = {
            'balance': balance_cmd,
            'foot_control': foot_cmd,
            'posture': posture_cmd,
            'step_info': {
                'current_step': self.current_step,
                'step_phase': self.step_phase,
                'support_foot': 'left' if self.left_foot_support else 'right'
            }
        }
        
        return combined

class WalkingPatternVisualizer:
    """
    Visualize walking patterns and trajectories
    """
    def __init__(self):
        pass
    
    def plot_walk_trajectory(self, trajectory_data):
        """
        Plot walking trajectory in 3D and 2D projections
        """
        fig = plt.figure(figsize=(15, 10))
        
        # 3D plot of CoM and foot trajectories
        ax1 = fig.add_subplot(2, 3, 1, projection='3d')
        
        # CoM trajectory
        com_traj = trajectory_data['com_trajectory']
        ax1.plot(com_traj[:, 0], com_traj[:, 1], com_traj[:, 2], 'b-', linewidth=2, label='CoM')
        
        # Foot trajectories
        lf_traj = trajectory_data['left_foot_trajectory']
        rf_traj = trajectory_data['right_foot_trajectory']
        ax1.plot(lf_traj[:, 0], lf_traj[:, 1], lf_traj[:, 2], 'r-', linewidth=1, label='Left Foot')
        ax1.plot(rf_traj[:, 0], rf_traj[:, 1], rf_traj[:, 2], 'g-', linewidth=1, label='Right Foot')
        
        ax1.set_xlabel('X (m)')
        ax1.set_ylabel('Y (m)')
        ax1.set_zlabel('Z (m)')
        ax1.set_title('Walking Trajectories (3D)')
        ax1.legend()
        
        # X-Y projection (top view)
        ax2 = fig.add_subplot(2, 3, 2)
        ax2.plot(com_traj[:, 0], com_traj[:, 1], 'b-', linewidth=2, label='CoM')
        ax2.plot(lf_traj[:, 0], lf_traj[:, 1], 'r-', linewidth=1, label='Left Foot')
        ax2.plot(rf_traj[:, 0], rf_traj[:, 1], 'g-', linewidth=1, label='Right Foot')
        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Y (m)')
        ax2.set_title('X-Y Projection')
        ax2.legend()
        ax2.grid(True)
        
        # X-Z projection (sagittal view)
        ax3 = fig.add_subplot(2, 3, 3)
        ax3.plot(com_traj[:, 0], com_traj[:, 2], 'b-', linewidth=2, label='CoM')
        ax3.plot(lf_traj[:, 0], lf_traj[:, 2], 'r-', linewidth=1, label='Left Foot')
        ax3.plot(rf_traj[:, 0], rf_traj[:, 2], 'g-', linewidth=1, label='Right Foot')
        ax3.set_xlabel('X (m)')
        ax3.set_ylabel('Z (m)')
        ax3.set_title('X-Z Projection')
        ax3.legend()
        ax3.grid(True)
        
        # ZMP trajectory
        zmp_traj = trajectory_data.get('zmp_trajectory')
        if zmp_traj is not None:
            ax4 = fig.add_subplot(2, 3, 4)
            ax4.plot(zmp_traj[:, 0], 'b-', linewidth=2, label='ZMP X')
            ax4.plot(zmp_traj[:, 1], 'r-', linewidth=2, label='ZMP Y')
            ax4.set_xlabel('Time Step')
            ax4.set_ylabel('ZMP (m)')
            ax4.set_title('ZMP Trajectory')
            ax4.legend()
            ax4.grid(True)
        
        # Support polygon visualization
        ax5 = fig.add_subplot(2, 3, 5)
        self._plot_support_polygon(ax5, lf_traj, rf_traj)
        ax5.set_xlabel('X (m)')
        ax5.set_ylabel('Y (m)')
        ax5.set_title('Support Polygon Over Time')
        ax5.grid(True)
        
        # Phase diagram
        ax6 = fig.add_subplot(2, 3, 6)
        time = trajectory_data['time']
        ax6.plot(time, [1 if i % 2 == 0 else 0 for i in range(len(time))], 'k-', linewidth=3, label='Support Phase')
        ax6.set_xlabel('Time (s)')
        ax6.set_ylabel('Support State')
        ax6.set_title('Walking Phase Diagram')
        ax6.set_yticks([0, 1])
        ax6.set_yticklabels(['Right Stance', 'Left Stance'])
        ax6.grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def _plot_support_polygon(self, ax, left_foot_traj, right_foot_traj):
        """
        Plot support polygon changes over time
        """
        # Create support polygon at key time points
        n_points = len(left_foot_traj)
        time_indices = [0, n_points//4, n_points//2, 3*n_points//4, n_points-1]
        
        colors = ['red', 'orange', 'yellow', 'green', 'blue']
        
        for i, idx in enumerate(time_indices):
            left_pos = left_foot_traj[idx, :2]
            right_pos = right_foot_traj[idx, :2]
            
            # Draw feet as boxes
            foot_width = 0.1
            foot_length = 0.2
            
            # Left foot
            left_rect = plt.Rectangle(
                (left_pos[0] - foot_length/2, left_pos[1] - foot_width/2),
                foot_length, foot_width, color=colors[i], alpha=0.3
            )
            ax.add_patch(left_rect)
            
            # Right foot  
            right_rect = plt.Rectangle(
                (right_pos[0] - foot_length/2, right_pos[1] - foot_width/2),
                foot_length, foot_width, color=colors[i], alpha=0.3
            )
            ax.add_patch(right_rect)
            
            # Draw support polygon
            poly_x = [left_pos[0] - foot_length/2, left_pos[0] + foot_length/2, 
                     right_pos[0] + foot_length/2, right_pos[0] - foot_length/2]
            poly_y = [left_pos[1] + foot_width/2, left_pos[1] + foot_width/2,
                     right_pos[1] - foot_width/2, right_pos[1] - foot_width/2]
            ax.fill(poly_x, poly_y, color=colors[i], alpha=0.1)
        
        ax.set_xlim(-0.5, 0.5)
        ax.set_ylim(-0.3, 0.3)

def demonstrate_walking_control():
    """
    Demonstrate walking control and pattern generation
    """
    print("Demonstrating Walking Pattern Generation and Control...")
    
    # Create walking pattern generator
    walk_gen = WalkingPatternGenerator(robot_height=0.85, step_length=0.3, step_height=0.05)
    
    # Generate nominal walking trajectory
    nominal_walk = walk_gen.trajectory_library['nominal']
    
    print(f"\nGenerated walking trajectory:")
    print(f"  Duration: {walk_gen.walk_period:.2f} seconds")
    print(f"  Step length: {walk_gen.step_length:.2f} meters")
    print(f"  CoM trajectory shape: {nominal_walk['com_trajectory'].shape}")
    print(f"  Foot trajectories shape: {nominal_walk['left_foot_trajectory'].shape}")
    
    # Visualize the trajectory
    visualizer = WalkingPatternVisualizer()
    visualizer.plot_walk_trajectory(nominal_walk)
    
    # Demonstrate adaptive walking
    fast_walk = walk_gen.generate_adaptive_walk_trajectory(desired_speed=1.2, terrain_type='fast')
    slow_walk = walk_gen.generate_adaptive_walk_trajectory(desired_speed=0.6, terrain_type='careful')
    
    print(f"\nAdaptive walking generated:")
    print(f"  Fast walk period: {fast_walk['time'][-1]:.2f}s (vs nominal {walk_gen.walk_period:.2f}s)")
    print(f"  Slow walk period: {slow_walk['time'][-1]:.2f}s (vs nominal {walk_gen.walk_period:.2f}s)")
    
    # Create walking controller
    # (We'll use a mock robot model for demonstration)
    class MockRobotModel:
        def __init__(self):
            self.com_height = 0.85
    
    robot_model = MockRobotModel()
    walking_controller = ZMPBasedWalkingController(robot_model, walk_gen)
    
    # Initialize walking
    walking_controller.start_walking(initial_support_foot='left')
    
    print(f"\nWalking controller initialized:")
    print(f"  Current step: {walking_controller.current_step}")
    print(f"  Support foot: {'left' if walking_controller.left_foot_support else 'right'}")
    print(f"  Step phase: {walking_controller.step_phase:.3f}")
    
    # Simulate walking state
    current_state = {
        'com_position': np.array([0.05, 0.01, 0.85]),
        'com_velocity': np.array([0.1, 0.0, 0.0]),
        'com_acceleration': np.array([0.01, 0.0, 0.0]),
        'left_foot_position': np.array([0.05, 0.1, 0.0]),
        'right_foot_position': np.array([0.0, -0.1, 0.05]),  # Right foot lifted
        'orientation': np.array([0.02, -0.01, 0.0]),
        'angular_velocity': np.array([0.01, -0.005, 0.02])
    }
    
    perception_data = {
        'terrain_height_map': np.zeros((100, 100)),  # Placeholder
        'obstacles': []  # No obstacles initially
    }
    
    # Compute walking step
    commands = walking_controller.compute_walking_step(current_state, perception_data)
    
    print(f"\nComputed walking commands:")
    print(f"  Balance force: {commands['balance']['com_force']}")
    print(f"  Swing foot: {commands['foot_control']['swing_foot']}")
    print(f"  Support foot: {commands['foot_control']['stance_foot']}")
    print(f"  Step phase: {commands['step_info']['step_phase']:.3f}")

demonstrate_walking_control()
```

## Multi-Modal Navigation Systems

### Integration of Perception and Navigation

```python
class PerceptualNavigationSystem:
    """
    Multi-modal navigation system that integrates perception with path planning
    """
    def __init__(self, map_resolution=0.05, map_size=(20, 20)):
        self.map_resolution = map_resolution
        self.map_size = map_size
        self.map_width, self.map_height = map_size
        
        # Initialize occupancy grid
        self.occupancy_grid = np.full(map_size, 0.5)  # Unknown areas
        self.dynamic_objects = {}  # Tracked moving objects
        self.landmarks = {}  # Static landmarks for localization
        
        # Navigation planners
        self.global_planner = AStarPlanner()
        self.local_planner = DWAPlanner()
        
        # Perception integration
        self.perception_processor = PerceptionIntegrationModule()
        self.localization_system = LocalizationSystem()
        
        # Multi-modal path planner
        self.multimodal_planner = MultiModalPathPlanner()
        
        # Navigation state
        self.current_pose = np.array([0.0, 0.0, 0.0])  # x, y, theta
        self.destination = None
        self.current_plan = []
        
        # Navigation modes
        self.modes = {
            'ground': {'cost_multiplier': 1.0, 'traversable': True},
            'elevated': {'cost_multiplier': 2.0, 'traversable': False},  # Needs special capability
            'narrow': {'cost_multiplier': 1.5, 'traversable': True, 'width_required': 0.6},
            'cluttered': {'cost_multiplier': 2.5, 'traversable': True}
        }
    
    def process_perception_data(self, sensor_data):
        """
        Process perception data to update world model
        """
        # Update occupancy grid with new sensor data
        new_occupancy = self.perception_processor.update_map(
            sensor_data, self.occupancy_grid, self.current_pose
        )
        
        # Update dynamic object tracking
        dynamic_updates = self.perception_processor.track_dynamic_objects(
            sensor_data, self.dynamic_objects
        )
        
        # Update landmark recognition
        landmarks = self.perception_processor.recognize_landmarks(
            sensor_data, self.landmarks
        )
        
        # Update navigation system
        self.occupancy_grid = new_occupancy
        self.dynamic_objects.update(dynamic_updates)
        self.landmarks.update(landmarks)
    
    def plan_path(self, start, goal, constraints=None):
        """
        Plan path using multi-modal approach
        """
        # Plan at different levels of abstraction
        high_level_plan = self.multimodal_planner.plan_high_level(
            self.occupancy_grid, start, goal, self.modes
        )
        
        if not high_level_plan:
            return None  # No path found at high level
        
        # Plan detailed paths for each segment
        detailed_plans = []
        for segment in high_level_plan:
            segment_start = segment['start']
            segment_goal = segment['end']
            segment_mode = segment['mode']
            
            if self.modes[segment_mode]['traversable']:
                detailed_plan = self.global_planner.plan(
                    self.occupancy_grid, segment_start, segment_goal
                )
                if detailed_plan:
                    detailed_plans.extend(detailed_plan)
            else:
                # Check if robot has capability for this mode
                if self._robot_has_capability(segment_mode):
                    detailed_plan = self._plan_specialized_path(segment_start, segment_goal, segment_mode)
                    if detailed_plan:
                        detailed_plans.extend(detailed_plan)
                else:
                    print(f"Robot lacks capability to traverse {segment_mode} areas")
                    continue
        
        # Optimize combined path
        optimized_path = self._optimize_path(detailed_plans)
        
        return optimized_path
    
    def _robot_has_capability(self, mode):
        """
        Check if robot has capability to traverse specific terrain mode
        """
        # Based on robot specifications
        if mode == 'elevated':
            # Check if robot has climbing capability
            return False  # Simplified - actual robot would have this capability
        elif mode == 'narrow':
            # Check if robot width is less than required passage width
            robot_width = 0.7  # meters
            return robot_width <= self.modes[mode].get('width_required', float('inf'))
        else:
            return True
    
    def _plan_specialized_path(self, start, goal, mode):
        """
        Plan specialized path for special terrain modes
        """
        if mode == 'elevated':
            return self._plan_climbing_path(start, goal)
        elif mode == 'stairs':
            return self._plan_stair_navigation_path(start, goal)
        else:
            # Fallback to normal planning with adjusted costs
            adjusted_grid = self._adjust_grid_for_mode(self.occupancy_grid, mode)
            return self.global_planner.plan(adjusted_grid, start, goal)
    
    def _adjust_grid_for_mode(self, grid, mode):
        """
        Adjust cost grid for specific terrain mode
        """
        adjusted_grid = grid.copy()
        cost_mult = self.modes[mode]['cost_multiplier']
        
        # Increase costs for areas matching this mode
        if mode == 'cluttered':
            # Areas with objects are marked as higher cost
            # In real implementation, this would identify cluttered areas
            pass
        elif mode == 'narrow':
            # Increase cost near narrow passages
            # This would involve thinning algorithms in practice
            pass
        elif mode == 'elevated':
            # Mark elevated areas as impossible unless robot has climbing capability
            # This would be handled by capability check already
            pass
        
        return adjusted_grid
    
    def _plan_climbing_path(self, start, goal):
        """
        Plan path for climbing over elevated surfaces
        """
        # This would require specialized climbing planners
        # For now, return a simple path with indication of climbing maneuvers needed
        base_path = self.global_planner.plan(self.occupancy_grid, start, goal)
        
        if not base_path:
            return None
        
        # Add climbing maneuver annotations
        annotated_path = []
        for i, point in enumerate(base_path):
            segment_info = {'position': point, 'mode': 'ground'}
            if self._is_climbing_required_at(point):
                segment_info['required_action'] = 'climb'
                segment_info['climb_height'] = self._estimate_climb_height(point)
            
            annotated_path.append(segment_info)
        
        return annotated_path
    
    def _is_climbing_required_at(self, position):
        """
        Check if climbing is required at a specific position
        """
        # This would analyze height map or elevation data
        return False  # Simplified for example
    
    def _estimate_climb_height(self, position):
        """
        Estimate climb height required at position
        """
        return 0.1  # 10cm climb
    
    def execute_navigation(self, path, robot_interface):
        """
        Execute navigation plan with continuous perception feedback
        """
        if not path:
            print("No path to execute")
            return False
        
        for i, waypoint in enumerate(path):
            # Check if waypoint is in obstacle
            if self._is_waypoint_blocked(waypoint):
                print(f"Waypoint {i} is blocked! Replanning...")
                new_path = self.plan_to_current_goal()
                if new_path:
                    return self.execute_navigation(new_path, robot_interface)
                else:
                    print("Cannot find alternative path!")
                    return False
            
            # Navigate to waypoint
            if isinstance(waypoint, dict):
                target_pos = waypoint['position']
                required_action = waypoint.get('required_action')
            else:
                target_pos = waypoint
                required_action = None
            
            success = self._navigate_to_waypoint(target_pos, robot_interface)
            
            if not success:
                print(f"Failed to reach waypoint {i}! Replanning...")
                new_path = self.plan_to_current_goal()
                if new_path:
                    return self.execute_navigation(new_path, robot_interface)
                else:
                    print("Cannot find alternative path!")
                    return False
            
            # Check for dynamic obstacle updates
            if self._dynamic_obstacles_approaching():
                print("Dynamic obstacle detected! Updating path...")
                new_path = self.plan_to_current_goal()
                if new_path:
                    return self.execute_navigation(new_path, robot_interface)
        
        print("Navigation completed successfully!")
        return True
    
    def _navigate_to_waypoint(self, target_position, robot_interface):
        """
        Navigate to a specific waypoint using local planner
        """
        # Use local planner for fine-grained navigation
        return self.local_planner.navigate_to_waypoint(
            self.current_pose, target_position, self.occupancy_grid, robot_interface
        )
    
    def _is_waypoint_blocked(self, waypoint):
        """
        Check if a waypoint is blocked by obstacles
        """
        if isinstance(waypoint, dict):
            wp_pos = waypoint['position']
        else:
            wp_pos = waypoint
        
        # Convert world coordinates to grid coordinates
        grid_x = int(wp_pos[0] / self.map_resolution + self.map_width / 2)
        grid_y = int(wp_pos[1] / self.map_resolution + self.map_height / 2)
        
        # Check if within grid bounds
        if (0 <= grid_x < self.map_width and 0 <= grid_y < self.map_height):
            # Check if cell is occupied
            return self.occupancy_grid[grid_y, grid_x] > 0.8  # Occupied threshold
        else:
            # Outside map
            return True
    
    def _dynamic_obstacles_approaching(self):
        """
        Check if dynamic obstacles are approaching the robot
        """
        robot_pos = self.current_pose[:2]
        
        for obj_id, obj_data in self.dynamic_objects.items():
            obj_pos = obj_data['position'][:2]
            obj_vel = obj_data.get('velocity', np.array([0, 0]))
            
            # Calculate if object is approaching robot
            to_robot = robot_pos - obj_pos
            distance = np.linalg.norm(to_robot)
            approach_direction = np.dot(obj_vel, to_robot) / (distance + 1e-8)
            
            if distance < 2.0 and approach_direction > 0.5:  # Approaching and within 2m
                return True
        
        return False
    
    def plan_to_current_goal(self):
        """
        Replan to current goal based on updated map
        """
        if self.destination is None:
            return None
        
        return self.plan_path(self.current_pose[:2], self.destination)

class PerceptionIntegrationModule:
    """
    Module that integrates perception data into navigation system
    """
    def __init__(self):
        self.mapping_system = GridMappingSystem()
        self.object_detector = ObjectDetectionSystem()
        self.semantic_analyzer = SemanticSceneAnalyzer()
    
    def update_map(self, sensor_data, current_grid, robot_pose):
        """
        Update occupancy grid with new sensor data
        """
        return self.mapping_system.update_occupancy_grid(
            sensor_data, current_grid, robot_pose
        )
    
    def track_dynamic_objects(self, sensor_data, existing_objects):
        """
        Track moving objects using sensor data
        """
        # Use detection results to update dynamic object tracking
        detections = self.object_detector.process_sensor_data(sensor_data)
        
        # Update tracking
        updated_objects = self._update_dynamic_tracking(detections, existing_objects)
        
        return updated_objects
    
    def _update_dynamic_tracking(self, detections, existing_objects):
        """
        Update dynamic object tracking with new detections
        """
        updated_objects = {}
        
        for det in detections:
            if det['confidence'] > 0.5:  # Confidence threshold
                # Check if this detection matches existing object
                matched_obj = self._match_detection_to_existing_object(det, existing_objects)
                
                if matched_obj is not None:
                    # Update existing object
                    obj_id = matched_obj
                    updated_objects[obj_id] = self._update_tracked_object(
                        existing_objects[obj_id], det
                    )
                else:
                    # Create new object
                    new_obj_id = f"dynamic_obj_{len(existing_objects) + 1}"
                    updated_objects[new_obj_id] = self._create_tracked_object(det)
        
        return updated_objects
    
    def _match_detection_to_existing_object(self, detection, existing_objects):
        """
        Match detection to existing tracked object using association algorithm
        """
        best_match = None
        min_distance = float('inf')
        
        det_pos = detection['position'][:2]  # 2D position
        
        for obj_id, obj_data in existing_objects.items():
            obj_pos = obj_data['position'][:2]
            distance = np.linalg.norm(det_pos - obj_pos)
            
            # Use distance and appearance similarity (if available)
            if distance < 0.5 and distance < min_distance:  # 50cm threshold
                min_distance = distance
                best_match = obj_id
        
        return best_match
    
    def _update_tracked_object(self, existing_obj, detection):
        """
        Update existing tracked object with new detection
        """
        # Update position using weighted average (Kalman filter concept)
        dt = 0.1  # Time since last update (simplified)
        alpha = 0.7  # Weight for new measurement
        
        new_pos = detection['position']
        old_pos = existing_obj['position']
        
        updated_pos = alpha * new_pos + (1 - alpha) * old_pos
        
        # Estimate velocity
        displacement = new_pos - old_pos
        velocity = displacement / dt
        
        return {
            'position': updated_pos,
            'velocity': velocity,
            'last_seen': detection.get('timestamp', 0),
            'trajectory': existing_obj.get('trajectory', []) + [new_pos]
        }
    
    def _create_tracked_object(self, detection):
        """
        Create new tracked object from detection
        """
        return {
            'position': detection['position'],
            'velocity': np.array([0.0, 0.0, 0.0]),  # Initially stationary
            'last_seen': detection.get('timestamp', 0),
            'trajectory': [detection['position']],
            'confidence': detection['confidence']
        }
    
    def recognize_landmarks(self, sensor_data, existing_landmarks):
        """
        Recognize and update landmark positions using sensor data
        """
        semantic_analysis = self.semantic_analyzer.analyze_scene(sensor_data)
        
        landmarks_found = semantic_analysis.get('landmarks', [])
        
        updated_landmarks = existing_landmarks.copy()
        
        for landmark in landmarks_found:
            landmark_id = landmark['class'] + '_' + str(int(landmark['position'][0]*100)) + '_' + str(int(landmark['position'][1]*100))
            
            if landmark_id in updated_landmarks:
                # Update existing landmark position
                old_pos = updated_landmarks[landmark_id]['position']
                new_pos = landmark['position']
                # Weighted average for position refinement
                updated_pos = 0.8 * new_pos + 0.2 * old_pos
                updated_landmarks[landmark_id]['position'] = updated_pos
                updated_landmarks[landmark_id]['confidence'] = max(
                    landmark['confidence'],
                    updated_landmarks[landmark_id].get('confidence', 0.5)
                )
            else:
                # Add new landmark
                updated_landmarks[landmark_id] = {
                    'position': landmark['position'],
                    'class': landmark['class'],
                    'confidence': landmark['confidence']
                }
        
        return updated_landmarks

class MultiModalPathPlanner:
    """
    Planner that can handle multiple types of navigation (ground, stairs, ramps, etc.)
    """
    def __init__(self):
        self.modes = ['ground', 'stairs', 'ramp', 'elevator', 'elevated']
        self.mode_connectivity = self._create_mode_connectivity_graph()
    
    def _create_mode_connectivity_graph(self):
        """
        Create graph showing which navigation modes can connect to each other
        """
        connectivity = {
            'ground': ['ground', 'stairs', 'ramp', 'elevated'],
            'stairs': ['ground', 'stairs'],
            'ramp': ['ground', 'ramp'],
            'elevator': ['ground'],  # Simplified
            'elevated': ['ground', 'elevated']  # Can climb down
        }
        return connectivity
    
    def plan_high_level(self, occupancy_grid, start, goal, available_modes):
        """
        Plan high-level navigation strategy considering multiple modes
        """
        # Create high-level graph with different modes
        high_level_nodes = self._create_high_level_graph(occupancy_grid, available_modes)
        
        # Find possible paths using different modes
        all_paths = []
        
        for mode in self.modes:
            if available_modes[mode]['traversable']:
                path = self._plan_for_mode(high_level_nodes, start, goal, mode)
                if path:
                    path_cost = self._calculate_path_cost(path, mode)
                    all_paths.append({'path': path, 'cost': path_cost, 'mode': mode})
        
        # Select optimal path
        if all_paths:
            optimal_path = min(all_paths, key=lambda x: x['cost'])
            return optimal_path['path']
        else:
            return None
    
    def _create_high_level_graph(self, occupancy_grid, available_modes):
        """
        Create high-level navigation graph with mode transitions
        """
        # This would identify different terrain types and create transition points
        # For simplicity, we'll create a simplified graph
        graph_nodes = []
        
        # Extract terrain-specific waypoints
        for mode, props in available_modes.items():
            if props['traversable']:
                mode_waypoints = self._identify_waypoints_for_mode(occupancy_grid, mode)
                for wp in mode_waypoints:
                    graph_nodes.append({
                        'position': wp,
                        'mode': mode,
                        'properties': props
                    })
        
        return graph_nodes
    
    def _identify_waypoints_for_mode(self, occupancy_grid, mode):
        """
        Identify appropriate waypoints for specific navigation mode
        """
        if mode == 'ground':
            # All free space locations
            free_cells = np.where(occupancy_grid < 0.3)  # Free space threshold
            waypoints = []
            for i, j in zip(free_cells[0], free_cells[1]):
                x = (j - self.map_width/2) * self.map_resolution
                y = (i - self.map_height/2) * self.map_resolution
                waypoints.append([x, y])
            return waypoints
        
        elif mode == 'stairs':
            # Identify stair locations (simplified)
            # In practice, this would use semantic segmentation
            return []  # Placeholder
        
        elif mode == 'ramp':
            # Identify ramp locations
            return []  # Placeholder
        
        else:
            return []
    
    def _plan_for_mode(self, nodes, start, goal, mode):
        """
        Plan path for specific navigation mode
        """
        # For now, use simplified approach
        # In practice, this would implement mode-specific planning algorithms
        if mode == 'ground':
            # Use standard path planning
            planner = AStarPlanner()
            return planner.plan(occupancy_grid, start, goal)
        
        elif mode in ['stairs', 'ramp', 'elevated']:
            # Use specialized planners for these modes
            return self._plan_specialized_mode(nodes, start, goal, mode)
        
        else:
            return None
    
    def _plan_specialized_mode(self, nodes, start, goal, mode):
        """
        Plan for specialized navigation mode
        """
        # This would implement stair climbing, ramp navigation, etc.
        # For now, return a simple path
        return [start, goal]  # Placeholder
    
    def _calculate_path_cost(self, path, mode):
        """
        Calculate cost of path considering mode-specific factors
        """
        if not path:
            return float('inf')
        
        # Base cost is path length
        cost = 0
        for i in range(len(path)-1):
            segment_length = np.linalg.norm(
                np.array(path[i+1]) - np.array(path[i])
            )
            cost += segment_length
        
        # Apply mode-specific cost multiplier
        if mode == 'stairs':
            cost *= 2.0  # Stairs take longer
        elif mode == 'ramp':
            cost *= 1.5  # Ramps require careful navigation
        elif mode == 'elevated':
            cost *= 1.8  # Elevated areas require special caution
        
        return cost

class LocalizationSystem:
    """
    Multi-sensor localization system for navigation
    """
    def __init__(self):
        self.slam_system = ISAM2SLAM()  # Use GTSAM for graph-based SLAM
        self.particle_filter = ParticleFilter()
        self.kalman_filter = ExtendedKF()
        
        # Sensor models
        self.odometry_model = OdometryMotionModel()
        self.imu_model = IMUSensorModel()
        self.visual_model = VisualFeatureModel()
    
    def update_pose_estimate(self, sensor_data, control_input):
        """
        Update robot pose estimate using multi-sensor fusion
        """
        # Process different sensor measurements
        measurements = {}
        
        if 'odometry' in sensor_data:
            measurements['odometry'] = sensor_data['odometry']
        
        if 'imu' in sensor_data:
            measurements['imu'] = sensor_data['imu']
        
        if 'visual_features' in sensor_data:
            measurements['visual'] = sensor_data['visual_features']
        
        # Fuse measurements using particle filter
        self.particle_filter.update(
            control_input, measurements
        )
        
        # Get best estimate
        pose_estimate = self.particle_filter.get_best_estimate()
        
        return pose_estimate
    
    def initialize_map(self, sensor_data):
        """
        Initialize map and localization using first sensor readings
        """
        # Use visual SLAM to initialize map and get initial pose
        initial_map = self.slam_system.initialize_map(sensor_data)
        
        # Set initial particles for particle filter
        initial_pose = np.array([0.0, 0.0, 0.0])  # x, y, theta
        self.particle_filter.set_initial_distribution(initial_pose)
        
        return initial_map

def create_navigation_config():
    """
    Configuration for multi-modal navigation system
    """
    return {
        'map': {
            'resolution': 0.05,  # meters per cell
            'size': [20.0, 20.0],  # meters
            'update_rate': 5.0  # Hz
        },
        'navigation': {
            'global_planner': 'astar',
            'local_planner': 'dwa',
            'planning_rate': 2.0,  # Hz
            'tolerance': 0.1,  # meters
            'rotation_threshold': 0.1  # radians
        },
        'perception': {
            'object_tracking': True,
            'landmark_recognition': True,
            'semantic_mapping': True,
            'fusion_rate': 10.0  # Hz
        },
        'localization': {
            'filter_type': 'particle_filter',
            'particles': 1000,
            'resample_threshold': 0.2,
            'initial_uncertainty': [0.1, 0.1, 0.1]  # x, y, theta
        },
        'safety': {
            'collision_threshold': 0.5,  # meters
            'replanning_distance': 0.2,  # meters
            'emergency_stop_distance': 0.1  # meters
        }
    }

class NavigationVisualization:
    """
    Visualization system for navigation
    """
    def __init__(self):
        self.fig, self.ax = plt.subplots(1, 1, figsize=(12, 8))
    
    def plot_navigation_state(self, occupancy_grid, robot_pose, goal, path, dynamic_objects):
        """
        Plot current navigation state
        """
        self.ax.clear()
        
        # Plot occupancy grid
        cmap = plt.cm.get_cmap('gray_r')
        img = self.ax.imshow(
            occupancy_grid, 
            extent=[-10, 10, -10, 10], 
            origin='lower', 
            cmap=cmap
        )
        
        # Plot robot
        self.ax.arrow(
            robot_pose[0], robot_pose[1], 
            0.2 * np.cos(robot_pose[2]), 0.2 * np.sin(robot_pose[2]),
            head_width=0.05, head_length=0.1, fc='red', ec='red'
        )
        
        # Plot goal
        self.ax.plot(goal[0], goal[1], 'g*', markersize=15, label='Goal')
        
        # Plot planned path
        if path:
            path_x = [p[0] if isinstance(p, (list, np.ndarray)) else p['position'][0] for p in path]
            path_y = [p[1] if isinstance(p, (list, np.ndarray)) else p['position'][1] for p in path]
            self.ax.plot(path_x, path_y, 'b-', linewidth=2, label='Planned Path')
        
        # Plot dynamic objects
        for obj_id, obj_data in dynamic_objects.items():
            pos = obj_data['position']
            self.ax.plot(pos[0], pos[1], 'ro', markersize=8, alpha=0.7)
            
            # Plot velocity vector
            vel = obj_data.get('velocity', [0, 0, 0])
            self.ax.arrow(
                pos[0], pos[1], 
                vel[0] * 0.1, vel[1] * 0.1,  # Scale velocity for visibility
                head_width=0.03, head_length=0.05, fc='orange', ec='orange'
            )
        
        self.ax.set_xlabel('X (m)')
        self.ax.set_ylabel('Y (m)')
        self.ax.set_title('Navigation State Visualization')
        self.ax.legend()
        self.ax.grid(True, alpha=0.3)
        
        plt.draw()
        plt.pause(0.001)

def demonstrate_navigation_system():
    """
    Demonstrate multi-modal navigation system with perception integration
    """
    print("Demonstrating Multi-Modal Navigation System...")
    
    # Create navigation system
    nav_config = create_navigation_config()
    navigation_system = PerceptualNavigationSystem(
        map_resolution=nav_config['map']['resolution'],
        map_size=(
            int(nav_config['map']['size'][0] / nav_config['map']['resolution']),
            int(nav_config['map']['size'][1] / nav_config['map']['resolution'])
        )
    )
    
    # Set up initial conditions
    robot_start = np.array([0.0, 0.0, 0.0])
    robot_goal = np.array([8.0, 6.0])
    
    # Create a simple environment with obstacles
    # Set some cells as occupied
    navigation_system.occupancy_grid[50:60, 60:80] = 0.9  # Wall obstacle
    navigation_system.occupancy_grid[80:90, 90:120] = 0.9  # Another wall
    
    # Plan path
    print(f"\nPlanning path from {robot_start[:2]} to {robot_goal}")
    path = navigation_system.plan_path(robot_start[:2], robot_goal)
    
    if path:
        print(f"Found path with {len(path)} waypoints")
        
        # Add some dynamic objects
        navigation_system.dynamic_objects['person_1'] = {
            'position': np.array([5.0, 3.0, 0.0]),
            'velocity': np.array([0.2, 0.0, 0.0]),
            'last_seen': 0
        }
        
        # Visualize navigation state
        viz = NavigationVisualization()
        viz.plot_navigation_state(
            navigation_system.occupancy_grid,
            robot_start,
            robot_goal,
            path,
            navigation_system.dynamic_objects
        )
        
        print(f"\nNavigation Visualization Created")
        print(f"Occupancy grid shape: {navigation_system.occupancy_grid.shape}")
        print(f"Dynamic objects: {list(navigation_system.dynamic_objects.keys())}")
        
        # Simulate navigation execution
        print(f"\nSimulating navigation execution...")
        # In a real system, this would interface with the robot
        # For simulation, we'll just show the process
        
        for i, waypoint in enumerate(path[:10]):  # Show first 10 waypoints
            if isinstance(waypoint, dict):
                wp_pos = waypoint['position']
            else:
                wp_pos = waypoint
            
            print(f"  Waypoint {i}: [{wp_pos[0]:.2f}, {wp_pos[1]:.2f}]")
            
            # Simulate updating perception as robot moves
            if i % 3 == 0:  # Every 3rd waypoint
                # Simulate perception processing
                sim_sensor_data = {
                    'position_update': np.array([wp_pos[0], wp_pos[1], 0.0])
                }
                navigation_system.process_perception_data(sim_sensor_data)
        
        print(f"\nNavigation simulation completed!")
    
    else:
        print("No path found to goal")

demonstrate_navigation_system()
```

## Bio-Inspired Control Strategies

### Central Pattern Generators (CPGs)

```python
class CentralPatternGenerator:
    """
    Bio-inspired Central Pattern Generator for rhythmic locomotion
    """
    def __init__(self, config):
        self.config = config
        self.oscillators = self._create_osillator_network()
        self.phase_coupling = config.get('phase_coupling', 0.5)
        self.frequency = config.get('base_frequency', 1.0)
        self.amplitude = config.get('amplitude', 1.0)
        
        # Initialize oscillator states
        self.state = np.random.uniform(-0.1, 0.1, len(self.oscillators))
        self.velocities = np.zeros(len(self.oscillators))
        
    def _create_oscillator_network(self):
        """
        Create network of coupled oscillators for walking pattern
        """
        oscillators = []
        
        # For a 7-DOF arm, we might have fewer oscillators
        # Each controlling a group of joints or a specific gait phase
        osc_config = [
            {'name': 'hip_pitch', 'group': 'leg', 'coupling': 0.3},
            {'name': 'knee', 'group': 'leg', 'coupling': 0.4},
            {'name': 'ankle', 'group': 'leg', 'coupling': 0.2},
            {'name': 'hip_roll', 'group': 'balance', 'coupling': 0.1},
            {'name': 'trunk', 'group': 'posture', 'coupling': 0.15},
        ]
        
        for i, config in enumerate(osc_config):
            oscillators.append({
                'id': i,
                'name': config['name'],
                'group': config['group'],
                'coupling': config['coupling'],
                'phase_shift': config.get('phase_shift', i * 2*np.pi / len(osc_config)),
                'frequency': self.frequency,
                'amplitude': self.amplitude
            })
        
        return oscillators
    
    def update_osciilator_states(self, dt):
        """
        Update coupled oscillator states using differential equations
        """
        # Van der Pol oscillator with coupling
        for i, osc in enumerate(self.oscillators):
            # State variables
            x = self.state[i]
            y = self.velocities[i]
            
            # Oscillator parameters
            mu = 1.0  # Nonlinearity parameter
            omega = 2.0 * np.pi * osc['frequency']
            A = osc['amplitude']
            
            # Coupling from other oscillators
            coupling_sum = 0.0
            for j, other_osc in enumerate(self.oscillators):
                if i != j:
                    # Phase difference effect
                    phase_diff = self.state[j] - self.state[i] - osc['phase_shift']
                    coupling_sum += osc['coupling'] * other_osc['coupling'] * np.sin(phase_diff)
            
            # Van der Pol oscillator dynamics
            dx_dt = y
            dy_dt = mu * (1 - x**2) * y - omega**2 * x + A * coupling_sum
            
            # Update states
            self.state[i] += dx_dt * dt
            self.velocities[i] += dy_dt * dt
    
    def get_output_signals(self):
        """
        Get output signals from oscillators for joint control
        """
        outputs = {}
        
        for i, osc in enumerate(self.oscillators):
            # Convert oscillator state to joint command
            # This could be direct mapping or mapped through a learned function
            joint_command = self._map_oscillator_to_joint(osc, self.state[i])
            outputs[osc['name']] = joint_command
        
        return outputs
    
    def _map_oscillator_to_joint(self, oscillator, oscillator_state):
        """
        Map oscillator state to joint command
        """
        # Oscillator state is typically in range [-2, 2] for Van der Pol
        # Map to joint space range
        if oscillator['name'] in ['hip_pitch', 'knee', 'ankle']:
            # Leg joints: map to reasonable ranges
            joint_range = self._get_joint_range(oscillator['name'])
            normalized_state = np.tanh(oscillator_state)  # Saturate to [-1, 1]
            joint_angle = joint_range[0] + (joint_range[1] - joint_range[0]) * (normalized_state + 1) / 2
            
            return joint_angle
        else:
            # Trunk/other joints
            return np.tanh(oscillator_state) * 0.3  # Limited range for postural joints
    
    def _get_joint_range(self, joint_name):
        """
        Get joint range for mapping
        """
        ranges = {
            'hip_pitch': [-0.5, 0.5],    # +/- 30 degrees
            'knee': [0.0, 1.57],        # 0 to 90 degrees (knee extension)
            'ankle': [-0.3, 0.3],       # Limited ankle movement
            'hip_roll': [-0.2, 0.2]     # Lateral hip movement
        }
        return ranges.get(joint_name, [-0.5, 0.5])
    
    def adapt_to_terrain(self, terrain_feedback):
        """
        Adapt CPG parameters based on terrain feedback
        """
        # Adjust frequency based on terrain
        if terrain_feedback.get('roughness', 0) > 0.1:
            # Slow down on rough terrain
            for osc in self.oscillators:
                osc['frequency'] = max(0.5, osc['frequency'] * 0.8)
        else:
            # Normal frequency on smooth terrain
            base_freq = self.config.get('base_frequency', 1.0)
            for osc in self.oscillators:
                osc['frequency'] = base_freq
        
        # Adjust amplitudes based on stability requirements
        if terrain_feedback.get('slope', 0) > 0.1:
            # Increase hip amplitude on slopes
            for osc in self.oscillators:
                if 'hip' in osc['name']:
                    osc['amplitude'] = min(1.5, osc['amplitude'] * 1.2)

class NeuralMuscleController:
    """
    Bio-inspired neural muscle control system
    """
    def __init__(self, robot_model):
        self.robot_model = robot_model
        self.muscles = self._define_muscle_groups()
        self.spinal_reflexes = SpinalReflexController()
        self.motor_units = self._create_motor_units()
        
        # Muscle activation parameters
        self.activation_tau = 0.05  # Activation time constant (50ms)
        self.deactivation_tau = 0.1  # Deactivation time constant (100ms)
    
    def _define_muscle_groups(self):
        """
        Define muscle groups for each joint
        """
        # Simplified muscle model - in reality, would have detailed biomechanics
        muscles = {
            'hip_flexors': {
                'joints': ['hip_pitch'],
                'direction': 'flexion',
                'max_force': 200.0,  # Newtons
                'optimal_length': 0.15,  # meters
                'activation': 0.0
            },
            'hip_extensors': {
                'joints': ['hip_pitch'],
                'direction': 'extension',
                'max_force': 250.0,
                'optimal_length': 0.18,
                'activation': 0.0
            },
            'knee_flexors': {
                'joints': ['knee'],
                'direction': 'flexion',
                'max_force': 150.0,
                'optimal_length': 0.12,
                'activation': 0.0
            },
            'knee_extensors': {
                'joints': ['knee'],
                'direction': 'extension',
                'max_force': 180.0,
                'optimal_length': 0.10,
                'activation': 0.0
            },
            'ankle_dorsiflexors': {
                'joints': ['ankle'],
                'direction': 'dorsiflexion',
                'max_force': 80.0,
                'optimal_length': 0.08,
                'activation': 0.0
            },
            'ankle_plantarflexors': {
                'joints': ['ankle'],
                'direction': 'plantarflexion',
                'max_force': 120.0,
                'optimal_length': 0.07,
                'activation': 0.0
            },
            'trunk_stabilizers': {
                'joints': ['trunk_pitch', 'trunk_roll'],
                'direction': 'stabilization',
                'max_force': 100.0,
                'optimal_length': 0.1,
                'activation': 0.0
            }
        }
        
        return muscles
    
    def _create_motor_units(self):
        """
        Create motor unit pools for each muscle group
        """
        motor_units = {}
        
        for muscle_name, muscle_data in self.muscles.items():
            # Create motor unit pool (size principle: smaller units recruited first)
            num_units = 50  # Could vary by muscle
            recruitment_thresholds = np.linspace(5, 100, num_units)  # Input threshold range (0-100)
            
            motor_units[muscle_name] = {
                'recruitment_thresholds': recruitment_thresholds,
                'sizes': np.linspace(0.5, 3.0, num_units),  # Force contribution per unit
                'rates': np.full(num_units, 20.0),  # Initial firing rates (Hz)
                'activations': np.zeros(num_units)
            }
        
        return motor_units
    
    def update_muscle_activation(self, neural_drive, dt):
        """
        Update muscle activation based on neural drive
        """
        for muscle_name, muscle_data in self.muscles.items():
            # Get neural drive for this muscle
            drive = neural_drive.get(muscle_name, 0.0)
            
            # Update activation dynamics
            current_activation = muscle_data['activation']
            
            if drive > current_activation:
                # Activation (faster rise)
                tau = self.activation_tau
            else:
                # Deactivation (slower fall)
                tau = self.deactivation_tau
            
            # First-order dynamics: da/dt = (drive - a) / tau
            new_activation = current_activation + (drive - current_activation) * dt / tau
            new_activation = np.clip(new_activation, 0.0, 1.0)  # Clamp to [0,1]
            
            muscle_data['activation'] = new_activation
    
    def generate_joint_torques(self):
        """
        Generate joint torques from muscle activations
        """
        joint_torques = {}
        
        for muscle_name, muscle_data in self.muscles.items():
            # Calculate muscle force
            activation = muscle_data['activation']
            max_force = muscle_data['max_force']
            force = activation * max_force
            
            # Distribute force to joints (simplified - in reality, this involves moment arms)
            for joint in muscle_data['joints']:
                if joint not in joint_torques:
                    joint_torques[joint] = 0.0
                
                # Simplified: assume constant moment arm for each muscle group
                # In reality, moment arms vary with joint angle
                moment_arm = 0.05  # meters (example)
                
                if muscle_data['direction'] == 'flexion':
                    direction_multiplier = 1.0
                else:
                    direction_multiplier = -1.0
                
                joint_torques[joint] += force * moment_arm * direction_multiplier
        
        return joint_torques
    
    def apply_spinal_reflexes(self, sensory_feedback):
        """
        Apply spinal reflexes to muscle activations
        """
        reflex_updates = {}
        
        # Example: Stretch reflex
        for muscle_name, muscle_data in self.muscles.items():
            # Check for stretch in this muscle group
            stretch = sensory_feedback.get(f'{muscle_name}_stretch', 0.0)
            
            # Stretch reflex: increase activation when stretched
            reflex_gain = 0.5  # Reflex sensitivity
            reflex_activation = max(0.0, stretch) * reflex_gain
            
            # Get current neural drive and add reflex component
            current_drive = sensory_feedback.get(muscle_name, 0.0)
            new_drive = min(1.0, current_drive + reflex_activation)
            
            reflex_updates[muscle_name] = new_drive
        
        return reflex_updates

class SpinalReflexController:
    """
    Controller for spinal reflexes and pattern generation
    """
    def __init__(self):
        self.reflexes = self._define_reflexes()
        
        # Reflex timing parameters
        self.delay_buffers = {}  # For delayed reflex responses
        self.reflex_timers = {}  # For timed reflex cycles
    
    def _define_reflexes(self):
        """
        Define spinal reflexes
        """
        reflexes = {
            'stretch_reflex': {
                'sensors': ['muscle_spindles'],
                'effectors': ['same_muscle'],
                'delay': 0.02,  # 20ms typical delay
                'gain': 1.2,
                'active': True
            },
            'flexor_reflex': {
                'sensors': ['nociceptors'],
                'effectors': ['flexor_muscles'],
                'delay': 0.03,  # 30ms
                'gain': 2.0,
                'active': True
            },
            'crossed_extensor_reflex': {
                'sensors': ['nociceptors'],
                'effectors': ['contralateral_extensor'],
                'delay': 0.04,  # 40ms
                'gain': 1.5,
                'active': True
            },
            'postural_reflex': {
                'sensors': ['vestibular', 'proprioceptive'],
                'effectors': ['postural_muscles'],
                'delay': 0.05,  # 50ms
                'gain': 0.8,
                'active': True
            }
        }
        return reflexes
    
    def process_sensory_input(self, sensory_data, time_now):
        """
        Process sensory input and generate reflex responses
        """
        reflex_responses = {}
        
        for reflex_name, reflex_params in self.reflexes.items():
            if reflex_params['active']:
                # Check if relevant sensory data is available
                sensory_sources = reflex_params['sensors']
                reflex_trigger = False
                reflex_intensity = 0.0
                
                for sensor_type in sensory_sources:
                    sensor_data = sensory_data.get(sensor_type)
                    if sensor_data is not None:
                        # Example: stretch reflex triggered by muscle spindle activity
                        if sensor_type == 'muscle_spindles':
                            # High stretch rate triggers reflex
                            stretch_rate = sensor_data.get('stretch_rate', 0.0)
                            if abs(stretch_rate) > 0.1:  # Threshold
                                reflex_trigger = True
                                reflex_intensity = abs(stretch_rate) * reflex_params['gain']
                        
                        elif sensor_type == 'nociceptors':
                            # Pain receptors trigger flexor reflex
                            pain_level = sensor_data.get('pain_level', 0.0)
                            if pain_level > 0.5:  # Threshold
                                reflex_trigger = True
                                reflex_intensity = pain_level * reflex_params['gain']
                
                if reflex_trigger:
                    # Apply delay and generate response
                    delay_ticks = int(reflex_params['delay'] / 0.001)  # Assuming 1ms simulation steps
                    if reflex_name not in self.delay_buffers:
                        self.delay_buffers[reflex_name] = []
                    
                    # Add current trigger to delay buffer
                    self.delay_buffers[reflex_name].append({
                        'time': time_now,
                        'intensity': reflex_intensity,
                        'processed': False
                    })
                    
                    # Process delayed triggers
                    for trigger in self.delay_buffers[reflex_name]:
                        if (not trigger['processed'] and 
                            time_now - trigger['time'] >= reflex_params['delay']):
                            # Generate reflex response
                            effectors = reflex_params['effectors']
                            for effector in effectors:
                                if effector == 'same_muscle':
                                    # Applied to the same muscle group
                                    pass  # Handled elsewhere
                                elif effector == 'flexor_muscles':
                                    reflex_responses['flexor_muscles'] = trigger['intensity']
                                elif effector == 'contralateral_extensor':
                                    reflex_responses['contralateral_extensor'] = trigger['intensity']
                            
                            trigger['processed'] = True
        
        return reflex_responses
    
    def generate_pattern_activities(self, base_frequencies, phase_couplings):
        """
        Generate rhythmic pattern activities
        """
        pattern_activities = {}
        
        for joint_group, freq in base_frequencies.items():
            # Use oscillator network to generate rhythmic patterns
            phase = time.time() * 2 * np.pi * freq  # Simplified phase
            
            # Apply phase coupling with other joints
            coupled_phase = phase
            for other_group, coupling in phase_couplings.get(joint_group, {}).items():
                other_freq = base_frequencies.get(other_group, freq)
                phase_diff = time.time() * 2 * np.pi * (other_freq - freq) + coupling['phase_offset']
                coupled_phase += coupling['strength'] * np.sin(phase_diff)
            
            # Generate rhythmic activation
            rhythmic_signal = (np.sin(coupled_phase) + 1) / 2  # Normalize to [0,1]
            pattern_activities[joint_group] = rhythmic_signal
        
        return pattern_activities

def demonstrate_bio_inspired_control():
    """
    Demonstrate bio-inspired control systems
    """
    print("Demonstrating Bio-Inspired Control Systems...")
    
    # Create CPG controller
    cpg_config = {
        'base_frequency': 0.8,  # 0.8 Hz walking rhythm
        'amplitude': 1.0,
        'phase_coupling': 0.5
    }
    cpg_controller = CentralPatternGenerator(cpg_config)
    
    # Simulate CPG evolution over time
    dt = 0.01  # 100 Hz
    simulation_time = 5.0  # 5 seconds
    time_steps = int(simulation_time / dt)
    
    cpg_outputs_log = []
    
    for i in range(time_steps):
        t = i * dt
        
        # Update CPG states
        cpg_controller.update_oscillator_states(dt)
        
        # Get outputs
        outputs = cpg_controller.get_output_signals()
        cpg_outputs_log.append({
            'time': t,
            'oscillator_states': cpg_controller.state.copy(),
            'joint_commands': outputs.copy()
        })
        
        # Occasionally adapt to terrain (simulated)
        if i % 100 == 0:  # Every second
            terrain_feedback = {
                'roughness': 0.05 if i > 200 else 0.0,  # Simulate encountering rough terrain
                'slope': 0.02 if i > 300 else 0.0
            }
            cpg_controller.adapt_to_terrain(terrain_feedback)
    
    print(f"CPG simulation completed: {len(cpg_outputs_log)} time steps")
    print(f"Final oscillator states: {[f'{s:.3f}' for s in cpg_controller.state]}")
    print(f"Final joint commands: {dict(list(cpg_outputs_log[-1]['joint_commands'].items()))}")
    
    # Demonstrate neural muscle control
    class MockRobotModel:
        def __init__(self):
            self.joint_names = ['hip_pitch', 'knee', 'ankle', 'trunk_pitch']
    
    robot_model = MockRobotModel()
    neural_controller = NeuralMuscleController(robot_model)
    
    # Simulate neural control over time
    neural_drive = {
        'hip_flexors': 0.6,
        'hip_extensors': 0.4,
        'knee_flexors': 0.3,
        'knee_extensors': 0.7,
        'ankle_dorsiflexors': 0.2,
        'ankle_plantarflexors': 0.5,
        'trunk_stabilizers': 0.4
    }
    
    muscle_activations_log = []
    
    for i in range(100):  # Short simulation
        t = i * dt
        
        # Update muscle activations
        neural_controller.update_muscle_activation(neural_drive, dt)
        
        # Generate joint torques
        joint_torques = neural_controller.generate_joint_torques()
        
        # Log activations
        activations = {name: data['activation'] for name, data in neural_controller.muscles.items()}
        muscle_activations_log.append({
            'time': t,
            'muscle_activations': activations.copy(),
            'joint_torques': joint_torques.copy()
        })
    
    print(f"\nNeural muscle control simulation completed")
    print(f"Final muscle activations: {dict(list(muscle_activations_log[-1]['muscle_activations'].items()))}")
    print(f"Final joint torques: {dict(list(muscle_activations_log[-1]['joint_torques'].items()))}")
    
    # Show first few time steps
    print(f"\nFirst 5 time steps of neural control:")
    for i in range(min(5, len(muscle_activations_log))):
        step_data = muscle_activations_log[i]
        print(f"  t={step_data['time']:.2f}s: hip_flexors={step_data['muscle_activations']['hip_flexors']:.3f}, "
              f"knee_extensors={step_data['muscle_activations']['knee_extensors']:.3f}")

demonstrate_bio_inspired_control()
```

## Hands-On: Implementing a Walking Controller

### Comprehensive Walking Controller Implementation

```python
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import matplotlib.pyplot as plt

class AdvancedWalkingController:
    """
    Comprehensive walking controller combining CPGs, neural control, and feedback
    """
    def __init__(self, config):
        self.config = config
        self.dt = config.get('control_dt', 0.01)  # 100 Hz control
        
        # Initialize components
        self.cpg = CentralPatternGenerator(config.get('cpg_config', {}))
        self.muscle_controller = NeuralMuscleController(config.get('robot_model'))
        self.reflex_controller = SpinalReflexController()
        self.feedback_controller = PIDBalanceController(config.get('pid_config', {}))
        
        # Walking state
        self.walk_state = {
            'phase': 0.0,
            'cycle_count': 0,
            'left_support': True,
            'gait_params': {
                'step_length': 0.3,
                'step_height': 0.05,
                'step_frequency': 1.0
            }
        }
        
        # Learning components
        self.adaptation_net = GaitAdaptationNetwork()
        self.replay_buffer = ExperienceReplayBuffer(config.get('buffer_size', 10000))
        
        # Safety and monitoring
        self.safety_monitor = WalkingSafetyMonitor()
        self.performance_evaluator = WalkingPerformanceEvaluator()
    
    def update_walking_control(self, sensory_feedback, target_velocity):
        """
        Main control loop for walking
        """
        # Update walking phase
        self.walk_state['phase'] += self.walk_state['gait_params']['step_frequency'] * self.dt
        if self.walk_state['phase'] >= 2.0 * np.pi:  # Full step cycle (2π for complete cycle)
            self.walk_state['phase'] = 0.0
            self.walk_state['cycle_count'] += 1
            
            # Switch support leg every other cycle (alternating bipedal gait)
            if self.walk_state['cycle_count'] % 2 == 0:
                self.walk_state['left_support'] = not self.walk_state['left_support']
        
        # Generate CPG signals
        cpg_outputs = self.cpg.get_output_signals()
        
        # Apply reflexes from sensory feedback
        reflex_outputs = self.reflex_controller.process_sensory_input(sensory_feedback, time.time())
        
        # Generate balance correction based on target and actual state
        balance_corrections = self.feedback_controller.calculate_balance_control(
            sensory_feedback, target_velocity
        )
        
        # Adapt gait parameters based on performance
        adapted_params = self.adaptation_controller.adapt_gait_params(
            sensory_feedback, self.walk_state
        )
        
        # Combine all control components
        joint_commands = self._combine_control_signals(
            cpg_outputs, reflex_outputs, balance_corrections, adapted_params
        )
        
        # Apply safety monitoring
        safe_commands = self.safety_monitor.apply_safety_limits(
            joint_commands, sensory_feedback
        )
        
        # Evaluate performance for learning
        self.performance_evaluator.evaluate_step(sensory_feedback, safe_commands)
        
        return safe_commands
    
    def _combine_control_signals(self, cpg_outputs, reflex_outputs, balance_corrections, adapted_params):
        """
        Combine different control signals with appropriate weighting
        """
        final_commands = {}
        
        # Weighting factors for different control components
        cpg_weight = 0.6
        reflex_weight = 0.2
        balance_weight = 0.8  # Higher weight for balance as it's critical for walking
        adaptation_weight = 0.3
        
        # Get all possible joints
        all_joints = set(cpg_outputs.keys()) | set(balance_corrections.keys())
        
        for joint in all_joints:
            cpg_cmd = cpg_outputs.get(joint, 0.0)
            reflex_cmd = reflex_outputs.get(joint, 0.0)
            balance_cmd = balance_corrections.get(joint, 0.0)
            adaptation_cmd = adapted_params.get(joint, 0.0)
            
            # Weighted combination
            combined_cmd = (
                cpg_weight * cpg_cmd +
                reflex_weight * reflex_cmd +
                balance_weight * balance_cmd +
                adaptation_weight * adaptation_cmd
            )
            
            final_commands[joint] = combined_cmd
        
        return final_commands

class GaitAdaptationNetwork(nn.Module):
    """
    Neural network for gait parameter adaptation based on sensory feedback
    """
    def __init__(self, input_size=50, output_size=10, hidden_sizes=[128, 64, 32]):
        super(GaitAdaptationNetwork, self).__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, output_size))
        layers.append(nn.Tanh())  # Output in [-1, 1] range
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)
    
    def forward(self, sensory_state):
        """
        Forward pass: sensory_state -> gait_parameter_adjustments
        """
        adjustments = self.network(sensory_state)
        return adjustments
    
    def get_adjusted_parameters(self, sensory_state, base_params):
        """
        Get adjusted gait parameters based on sensory state
        """
        adjustments = self(sensory_state)
        
        # Apply adjustments to base parameters
        adjusted_params = {}
        
        # Example parameter adjustments
        adjusted_params['step_length'] = base_params.get('step_length', 0.3) + adjustments[0].item() * 0.1
        adjusted_params['step_height'] = base_params.get('step_height', 0.05) + adjustments[1].item() * 0.02
        adjusted_params['step_frequency'] = base_params.get('step_frequency', 1.0) + adjustments[2].item() * 0.2
        adjusted_params['ankle_stiffness'] = base_params.get('ankle_stiffness', 100.0) + adjustments[3].item() * 20.0
        adjusted_params['hip_damping'] = base_params.get('hip_damping', 10.0) + adjustments[4].item() * 5.0
        
        # Apply reasonable limits
        adjusted_params['step_length'] = np.clip(adjusted_params['step_length'], 0.1, 0.5)
        adjusted_params['step_height'] = np.clip(adjusted_params['step_height'], 0.02, 0.1)
        adjusted_params['step_frequency'] = np.clip(adjusted_params['step_frequency'], 0.5, 2.0)
        adjusted_params['ankle_stiffness'] = np.clip(adjusted_params['ankle_stiffness'], 50.0, 200.0)
        adjusted_params['hip_damping'] = np.clip(adjusted_params['hip_damping'], 5.0, 50.0)
        
        return adjusted_params

class ExperienceReplayBuffer:
    """
    Experience replay buffer for learning-based gait adaptation
    """
    def __init__(self, capacity=10000):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
    
    def add_experience(self, state, action, reward, next_state, done):
        """
        Add experience tuple to buffer
        """
        experience = (state, action, reward, next_state, done)
        self.buffer.append(experience)
    
    def sample_batch(self, batch_size):
        """
        Sample random batch from buffer
        """
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)
        
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        
        # Separate components
        states = torch.stack([torch.from_numpy(exp[0]) for exp in batch])
        actions = torch.stack([torch.from_numpy(exp[1]) for exp in batch])
        rewards = torch.tensor([exp[2] for exp in batch], dtype=torch.float32)
        next_states = torch.stack([torch.from_numpy(exp[3]) for exp in batch])
        dones = torch.tensor([exp[4] for exp in batch], dtype=torch.bool)
        
        return states, actions, rewards, next_states, dones
    
    def get_size(self):
        """Get current buffer size"""
        return len(self.buffer)

class PIDBalanceController:
    """
    PID-based balance controller for walking
    """
    def __init__(self, config):
        self.kp = config.get('kp', 100.0)
        self.ki = config.get('ki', 10.0)
        self.kd = config.get('kd', 5.0)
        
        self.integral_limit = config.get('integral_limit', 10.0)
        
        # Error integrals and derivatives
        self.error_integral = np.zeros(6)  # [x, y, z, roll, pitch, yaw errors]
        self.previous_error = np.zeros(6)
        self.error_derivative = np.zeros(6)
    
    def calculate_balance_control(self, sensory_feedback, target_velocity):
        """
        Calculate balance control commands based on sensory feedback
        """
        # Extract relevant feedback
        com_pos = np.array(sensory_feedback.get('com_position', [0, 0, 0.8]))
        com_vel = np.array(sensory_feedback.get('com_velocity', [0, 0, 0]))
        orientation = np.array(sensory_feedback.get('orientation', [0, 0, 0]))
        angular_vel = np.array(sensory_feedback.get('angular_velocity', [0, 0, 0]))
        
        # Calculate desired CoM position based on target velocity
        # For now, assume we want to stay centered
        desired_com_pos = np.array([0, 0, 0.8])  # Standing height
        desired_orientation = np.array([0, 0, 0])  # Upright
        
        # Calculate errors
        pos_error = desired_com_pos - com_pos
        orient_error = desired_orientation - orientation
        
        # Combine errors
        error = np.concatenate([pos_error, orient_error])
        
        # Calculate PID terms
        self.error_integral += error * self.dt
        # Apply integral windup limit
        self.error_integral = np.clip(self.error_integral, -self.integral_limit, self.integral_limit)
        
        self.error_derivative = (error - self.previous_error) / self.dt
        self.previous_error = error.copy()
        
        # Calculate control output
        p_term = self.kp * error
        i_term = self.ki * self.error_integral
        d_term = self.kd * self.error_derivative
        
        pid_output = p_term + i_term + d_term
        
        # Convert to joint space commands
        # This is a simplified mapping - in practice, use inverse kinematics
        joint_commands = self._map_balance_to_joints(pid_output)
        
        return joint_commands
    
    def _map_balance_to_joints(self, balance_command):
        """
        Map balance commands to joint space
        """
        # Simplified mapping assuming each balance DOF maps to relevant joints
        joint_commands = {}
        
        # Position errors -> Hip, Ankle adjustments
        joint_commands['left_hip_roll'] = balance_command[1] * 0.1  # Y error affects roll
        joint_commands['right_hip_roll'] = -balance_command[1] * 0.1  # Opposite for right leg
        
        joint_commands['left_hip_pitch'] = balance_command[0] * 0.05  # X error affects pitch
        joint_commands['right_hip_pitch'] = balance_command[0] * 0.05
        
        # Orientation errors -> Trunk, Ankle corrections
        joint_commands['trunk_pitch'] = balance_command[4] * 0.2  # Pitch error
        joint_commands['trunk_roll'] = balance_command[3] * 0.2   # Roll error
        
        joint_commands['left_ankle_roll'] = balance_command[3] * 0.3  # Compensate roll
        joint_commands['right_ankle_roll'] = -balance_command[3] * 0.3
        
        joint_commands['left_ankle_pitch'] = balance_command[4] * 0.3  # Compensate pitch
        joint_commands['right_ankle_pitch'] = balance_command[4] * 0.3
        
        return joint_commands

class WalkingSafetyMonitor:
    """
    Monitor walking safety and apply limits
    """
    def __init__(self):
        self.safety_limits = {
            'max_com_height_deviation': 0.2,  # 20cm from nominal
            'max_com_velocity': 0.3,          # 30 cm/s
            'max_angular_velocity': 0.5,      # 0.5 rad/s
            'max_joint_velocities': {         # rad/s
                'hip_pitch': 2.0,
                'knee': 2.0,
                'ankle': 1.5,
                'hip_roll': 1.0
            },
            'min_support_margin': 0.05  # 5cm minimum ZMP margin
        }
        self.emergency_stop_thresholds = {
            'fall_angle': 0.5,  # 30 degrees
            'extreme_torque': 200.0,  # Nm
            'excessive_power': 500.0  # W
        }
    
    def apply_safety_limits(self, joint_commands, sensory_feedback):
        """
        Apply safety limits to joint commands
        """
        limited_commands = joint_commands.copy()
        
        # Check CoM stability
        com_deviation = abs(sensory_feedback.get('com_height', 0.8) - 0.8)
        if com_deviation > self.safety_limits['max_com_height_deviation']:
            # Reduce all commands to recover balance
            for joint in limited_commands:
                limited_commands[joint] *= 0.7  # Reduce by 30%
        
        # Check velocity limits
        com_vel = np.linalg.norm(
            sensory_feedback.get('com_velocity', [0, 0, 0])
        )
        if com_vel > self.safety_limits['max_com_velocity']:
            # Scale down commands proportionally
            velocity_scale = self.safety_limits['max_com_velocity'] / com_vel
            for joint in limited_commands:
                limited_commands[joint] *= velocity_scale
        
        # Check for emergency conditions
        orientation = sensory_feedback.get('orientation', [0, 0, 0])
        angular_vel = sensory_feedback.get('angular_velocity', [0, 0, 0])
        
        pitch_angle = orientation[1]
        roll_angle = orientation[0]
        angular_speed = np.linalg.norm(angular_vel)
        
        if (abs(pitch_angle) > self.emergency_stop_thresholds['fall_angle'] or
            abs(roll_angle) > self.emergency_stop_thresholds['fall_angle'] or
            angular_speed > 2.0):  # Very high angular velocity
            # Apply emergency stabilization
            for joint in limited_commands:
                if 'ankle' in joint or 'hip' in joint:
                    # Prioritize balance joints
                    limited_commands[joint] = np.clip(limited_commands[joint], -0.5, 0.5)
        
        return limited_commands
    
    def check_emergency_stop(self, sensory_feedback):
        """
        Check if emergency stop condition is met
        """
        orientation = sensory_feedback.get('orientation', [0, 0, 0])
        pitch, roll, yaw = orientation
        
        if (abs(pitch) > self.emergency_stop_thresholds['fall_angle'] or
            abs(roll) > self.emergency_stop_thresholds['fall_angle']):
            return True
        
        return False

class WalkingPerformanceEvaluator:
    """
    Evaluate walking performance and generate rewards for learning
    """
    def __init__(self):
        self.performance_metrics = {
            'stability_score': deque(maxlen=100),
            'energy_efficiency': deque(maxlen=100),
            'balance_quality': deque(maxlen=100),
            'progress_rate': deque(maxlen=100)
        }
    
    def evaluate_step(self, sensory_feedback, commands):
        """
        Evaluate performance of current walking step
        """
        performance = {}
        
        # Calculate stability score (inverse of CoM deviation from ZMP)
        com_pos = sensory_feedback.get('com_position', [0, 0, 0])
        zmp_pos = self._calculate_zmp(sensory_feedback)  # Simplified ZMP calculation
        zmp_error = np.linalg.norm(com_pos[:2] - zmp_pos[:2])
        stability_score = 1.0 / (1.0 + zmp_error)  # Higher is better
        
        # Calculate energy efficiency
        joint_velocities = sensory_feedback.get('joint_velocities', np.zeros(len(commands)))
        joint_torques = commands  # Simplified - torques approximately equal to commands
        power = np.sum(np.abs(joint_velocities * joint_torques))  # Approximate power
        energy_efficiency = 1.0 / (1.0 + power)
        
        # Calculate balance quality (how close to upright)
        orientation = sensory_feedback.get('orientation', [0, 0, 0])
        balance_error = np.linalg.norm(orientation[:2])  # Only roll and pitch
        balance_quality = 1.0 / (1.0 + balance_error)
        
        # Calculate progress (change in forward position)
        forward_pos = com_pos[0]  # X is forward direction
        # This would need to be tracked over multiple steps
        progress_rate = 0.0  # Simplified
        
        # Store metrics
        self.performance_metrics['stability_score'].append(stability_score)
        self.performance_metrics['energy_efficiency'].append(energy_efficiency)
        self.performance_metrics['balance_quality'].append(balance_quality)
        self.performance_metrics['progress_rate'].append(progress_rate)
        
        performance.update({
            'stability': stability_score,
            'efficiency': energy_efficiency,
            'balance': balance_quality,
            'progress': progress_rate
        })
        
        # Generate reward for learning
        reward = (
            0.4 * stability_score +
            0.2 * energy_efficiency +
            0.3 * balance_quality +
            0.1 * progress_rate
        )
        
        return reward, performance
    
    def _calculate_zmp(self, sensory_feedback):
        """
        Simplified ZMP calculation (in practice, this would use force/torque sensors)
        """
        com_pos = sensory_feedback.get('com_position', [0, 0, 0.8])
        com_acc = sensory_feedback.get('com_acceleration', [0, 0, 0])
        
        g = 9.81
        zmp_x = com_pos[0] - (com_pos[2] / g) * com_acc[0]  # Simplified inverted pendulum
        zmp_y = com_pos[1] - (com_pos[2] / g) * com_acc[1]
        
        return np.array([zmp_x, zmp_y, 0.0])

def create_walking_controller_config():
    """
    Configuration for advanced walking controller
    """
    return {
        'control_dt': 0.01,  # 100 Hz
        'cpg_config': {
            'base_frequency': 1.0,  # Hz
            'amplitude': 1.0,
            'phase_coupling': 0.5
        },
        'pid_config': {
            'kp': 100.0,
            'ki': 10.0,
            'kd': 5.0,
            'integral_limit': 10.0
        },
        'robot_model': {
            'joint_names': ['hip_pitch', 'knee', 'ankle', 'hip_roll', 'trunk_pitch']
        },
        'learning_config': {
            'buffer_size': 10000,
            'learning_rate': 0.001,
            'gamma': 0.99,
            'tau': 0.005
        },
        'safety_config': {
            'max_com_deviation': 0.2,
            'max_velocity': 0.5,
            'emergency_angle': 0.6
        }
    }

class WalkingControllerSimulator:
    """
    Simulator for testing walking controller
    """
    def __init__(self, controller_config):
        self.controller = AdvancedWalkingController(controller_config)
        self.sim_time = 0.0
        self.robot_state = {
            'position': np.array([0.0, 0.0, 0.8]),
            'velocity': np.array([0.0, 0.0, 0.0]),
            'orientation': np.array([0.0, 0.0, 0.0]),
            'angular_velocity': np.array([0.0, 0.0, 0.0]),
            'com_position': np.array([0.0, 0.0, 0.8]),
            'com_velocity': np.array([0.0, 0.0, 0.0]),
            'joint_positions': np.zeros(5),
            'joint_velocities': np.zeros(5)
        }
        self.trajectories = {
            'position': [],
            'orientation': [],
            'joint_commands': []
        }
    
    def simulate_step(self, target_velocity=np.array([0.1, 0.0, 0.0])):
        """
        Simulate one time step of walking control
        """
        # Generate sensory feedback (simulated)
        sensory_feedback = {
            'com_position': self.robot_state['com_position'],
            'com_velocity': self.robot_state['com_velocity'],
            'com_acceleration': self.robot_state['velocity'] - self.robot_state['velocity'],  # Simplified
            'orientation': self.robot_state['orientation'],
            'angular_velocity': self.robot_state['angular_velocity'],
            'joint_positions': self.robot_state['joint_positions'],
            'joint_velocities': self.robot_state['joint_velocities'],
            'zmp': np.array([0.1, 0.0, 0.0])  # Simplified ZMP feedback
        }
        
        # Get control commands from walking controller
        joint_commands = self.controller.update_walking_control(
            sensory_feedback, 
            target_velocity
        )
        
        # Update robot state based on commands (simplified simulation)
        self._update_robot_state(joint_commands)
        
        # Log trajectories
        self.trajectories['position'].append(self.robot_state['position'].copy())
        self.trajectories['orientation'].append(self.robot_state['orientation'].copy())
        self.trajectories['joint_commands'].append(joint_commands.copy())
        
        self.sim_time += self.controller.dt
        
        return joint_commands
    
    def _update_robot_state(self, joint_commands):
        """
        Simplified robot state update (in practice, this would involve physics simulation)
        """
        # Apply joint commands to affect position/velocity
        # This is a very simplified model - in reality, physics simulation handles this
        
        # Update CoM based on walking gait
        step_phase = self.controller.walk_state['phase']
        
        # Forward progression based on step cycle
        forward_increment = 0.3 * (1.0 / (2 * np.pi)) * self.controller.dt * 1.0  # 1 Hz step
        self.robot_state['position'][0] += forward_increment
        self.robot_state['com_position'][0] += forward_increment
        
        # Lateral sway to maintain balance
        lateral_sway = 0.05 * np.sin(step_phase)  # Side-to-side sway
        self.robot_state['position'][1] += lateral_sway * self.controller.dt
        self.robot_state['com_position'][1] += lateral_sway * self.controller.dt
        
        # Small vertical oscillation
        vertical_osc = 0.02 * np.cos(step_phase * 2)  # Twice frequency for each leg
        self.robot_state['position'][2] = 0.8 + vertical_osc
        self.robot_state['com_position'][2] = 0.8 + vertical_osc
        
        # Update joint positions based on commands (simplified)
        joint_names = ['hip_pitch', 'knee', 'ankle', 'hip_roll', 'trunk_pitch']
        for i, joint_name in enumerate(joint_names):
            command = joint_commands.get(joint_name, 0.0)
            self.robot_state['joint_positions'][i] += command * self.controller.dt
            # Apply joint limits
            self.robot_state['joint_positions'][i] = np.clip(
                self.robot_state['joint_positions'][i],
                -2.0, 2.0  # Simplified joint limits
            )
    
    def run_simulation(self, duration=10.0, target_velocity=np.array([0.1, 0.0, 0.0])):
        """
        Run complete walking simulation
        """
        num_steps = int(duration / self.controller.dt)
        
        print(f"Running walking simulation for {duration} seconds ({num_steps} steps)...")
        
        for i in range(num_steps):
            commands = self.simulate_step(target_velocity)
            
            # Log progress occasionally
            if i % 100 == 0:
                pos = self.robot_state['position']
                print(f"  t={self.sim_time:.2f}s, pos=({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")
            
            # Check for safety violations (early termination)
            if self.controller.safety_monitor.check_emergency_stop({
                'orientation': self.robot_state['orientation']
            }):
                print(f"  Safety stop triggered at t={self.sim_time:.2f}s")
                break
        
        print(f"Simulation completed after {self.sim_time:.2f} seconds")
        
        return self.trajectories

def demonstrate_walking_controller():
    """
    Demonstrate the complete walking controller system
    """
    print("Demonstrating Advanced Walking Controller System...")
    
    # Create controller configuration
    config = create_walking_controller_config()
    
    # Initialize simulation
    sim = WalkingControllerSimulator(config)
    
    # Run simulation
    trajectories = sim.run_simulation(
        duration=5.0,
        target_velocity=np.array([0.2, 0.0, 0.0])  # 20 cm/s forward
    )
    
    print(f"\nSimulation completed with {len(trajectories['position'])} time steps")
    
    # Analyze results
    final_pos = trajectories['position'][-1]
    final_orient = trajectories['orientation'][-1]
    average_commands = np.mean([list(cmds.values()) for cmds in trajectories['joint_commands']], axis=0)
    
    print(f"Final position: [{final_pos[0]:.3f}, {final_pos[1]:.3f}, {final_pos[2]:.3f}]")
    print(f"Final orientation: [{final_orient[0]:.3f}, {final_orient[1]:.3f}, {final_orient[2]:.3f}]")
    print(f"Average joint commands: {average_commands}")
    
    # Plot results
    plt.figure(figsize=(15, 10))
    
    # Plot position over time
    plt.subplot(2, 3, 1)
    positions = np.array(trajectories['position'])
    plt.plot(positions[:, 0], label='X (forward)')
    plt.plot(positions[:, 1], label='Y (lateral)')
    plt.plot(positions[:, 2], label='Z (vertical)')
    plt.xlabel('Time Step')
    plt.ylabel('Position (m)')
    plt.title('Robot Position Over Time')
    plt.grid(True)
    plt.legend()
    
    # Plot orientation over time
    plt.subplot(2, 3, 2)
    orientations = np.array(trajectories['orientation'])
    plt.plot(orientations[:, 0], label='Roll')
    plt.plot(orientations[:, 1], label='Pitch')
    plt.plot(orientations[:, 2], label='Yaw')
    plt.xlabel('Time Step')
    plt.ylabel('Orientation (rad)')
    plt.title('Robot Orientation Over Time')
    plt.grid(True)
    plt.legend()
    
    # Plot X-Y trajectory
    plt.subplot(2, 3, 3)
    plt.plot(positions[:, 0], positions[:, 1])
    plt.xlabel('X Position (m)')
    plt.ylabel('Y Position (m)')
    plt.title('XY Trajectory (Top View)')
    plt.axis('equal')
    plt.grid(True)
    
    # Plot joint commands over time
    plt.subplot(2, 3, 4)
    if trajectories['joint_commands']:
        joint_names = list(trajectories['joint_commands'][0].keys())
        for i, joint_name in enumerate(joint_names[:4]):  # Plot first 4 joints
            joint_values = [cmds[joint_name] for cmds in trajectories['joint_commands']]
            plt.plot(joint_values, label=f'{joint_name}')
        plt.xlabel('Time Step')
        plt.ylabel('Joint Command')
        plt.title('Joint Commands Over Time')
        plt.grid(True)
        plt.legend()
    
    # Plot CoM vs ZMP (stability analysis)
    plt.subplot(2, 3, 5)
    plt.plot(positions[:, 0], positions[:, 1], 'b-', label='CoM', alpha=0.7)
    # In a real system, ZMP would be available, here we approximate
    plt.plot(positions[:, 0], positions[:, 1], 'r--', label='Approx ZMP', alpha=0.5)
    plt.xlabel('X Position (m)')
    plt.ylabel('Y Position (m)')
    plt.title('CoM vs ZMP (Stability)')
    plt.axis('equal')
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    
    # Evaluate performance
    print(f"\nWalking Performance Summary:")
    print(f"  Distance traveled: {final_pos[0]:.3f} m")
    print(f"  Average forward speed: {final_pos[0]/5.0:.3f} m/s")
    print(f"  Lateral deviation: {max(abs(pos[1]) for pos in positions):.3f} m")
    print(f"  Vertical oscillation: {max(pos[2] for pos in positions) - min(pos[2] for pos in positions):.3f} m")

demonstrate_walking_controller()

class AdaptiveGaitLearning:
    """
    Learning system for adaptive gait generation
    """
    def __init__(self, network_config):
        self.policy_network = GaitAdaptationNetwork(
            input_size=network_config['input_size'],
            output_size=network_config['output_size']
        )
        self.optimizer = optim.Adam(
            self.policy_network.parameters(),
            lr=network_config['learning_rate']
        )
        self.replay_buffer = ExperienceReplayBuffer(network_config['buffer_size'])
        
        # Training parameters
        self.gamma = network_config['gamma']  # Discount factor
        self.tau = network_config['tau']  # Soft update factor
        self.batch_size = network_config['batch_size']
        
        # Performance monitoring
        self.performance_history = deque(maxlen=1000)
        self.loss_history = deque(maxlen=100)
    
    def train_step(self):
        """
        Perform one training step
        """
        if len(self.replay_buffer.buffer) < self.batch_size:
            return 0.0  # Not enough experience to train
        
        # Sample batch from replay buffer
        states, actions, rewards, next_states, dones = self.replay_buffer.sample_batch(self.batch_size)
        
        # Calculate target values
        with torch.no_grad():
            # For policy gradient, targets are advantages
            target_values = rewards.view(-1, 1)  # Simplified - in practice, use reward-to-go
        
        # Forward pass
        pred_values = self.policy_network(states)
        
        # Calculate loss
        loss = nn.MSELoss()(pred_values, target_values)
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_network.parameters(), 1.0)  # Gradient clipping
        self.optimizer.step()
        
        # Store loss for monitoring
        self.loss_history.append(loss.item())
        
        return loss.item()
    
    def train(self, num_episodes=1000, max_steps_per_episode=500):
        """
        Train the gait adaptation network
        """
        print(f"Starting training for {num_episodes} episodes...")
        
        for episode in range(num_episodes):
            total_reward = 0.0
            
            # Reset environment for new episode (in real system would reset robot)
            episode_experience = []
            
            for step in range(max_steps_per_episode):
                # In a real system, this would interact with the robot
                # For simulation, we'll generate fake experience
                state = np.random.randn(self.policy_network.network[0].in_features).astype(np.float32)
                action = self.policy_network(torch.from_numpy(state).unsqueeze(0)).detach().numpy().flatten()
                
                # Simulate reward (in real system, would come from performance evaluation)
                reward = np.random.randn()  # Placeholder reward
                next_state = state + np.random.randn(len(state)) * 0.1  # Small state transition
                
                done = False
                if step == max_steps_per_episode - 1:
                    done = True
                
                # Store experience
                self.replay_buffer.add_experience(state, action, reward, next_state, done)
                total_reward += reward
                
                # Train periodically
                if step % 10 == 0:
                    train_loss = self.train_step()
            
            # Log episode performance
            self.performance_history.append(total_reward)
            
            if episode % 100 == 0:
                avg_reward = np.mean(list(self.performance_history)[-100:])
                avg_loss = np.mean(list(self.loss_history)) if self.loss_history else 0.0
                print(f"Episode {episode}: Avg Reward = {avg_reward:.3f}, Avg Loss = {avg_loss:.6f}")
        
        print("Training completed!")
    
    def get_adaptive_parameters(self, current_state):
        """
        Get adaptive gait parameters for current state
        """
        with torch.no_grad():
            state_tensor = torch.from_numpy(current_state.astype(np.float32))
            adjustments = self.policy_network(state_tensor)
            
            # Convert to parameter dictionary
            param_dict = {
                'step_length': 0.3 + adjustments[0].item() * 0.1,
                'step_height': 0.05 + adjustments[1].item() * 0.02,
                'step_frequency': 1.0 + adjustments[2].item() * 0.2,
                'ankle_stiffness': 100.0 + adjustments[3].item() * 20.0,
                'hip_damping': 10.0 + adjustments[4].item() * 5.0
            }
        
        return param_dict

def run_gait_adaptation_demo():
    """
    Demonstrate gait adaptation learning
    """
    print("Running Gait Adaptation Learning Demo...")
    
    # Configuration for learning system
    network_config = {
        'input_size': 50,  # 50-dimensional sensory state
        'output_size': 10,  # 10-dimensional parameter adjustments
        'learning_rate': 0.001,
        'buffer_size': 10000,
        'gamma': 0.99,
        'tau': 0.005,
        'batch_size': 64
    }
    
    adaptation_system = AdaptiveGaitLearning(network_config)
    
    # For this demo, we'll run a shorter training to show the concept
    print("Training gait adaptation network...")
    adaptation_system.train(num_episodes=200, max_steps_per_episode=200)
    
    # Test adaptation with different states
    test_states = [
        np.random.randn(50).astype(np.float32) * 0.5,  # Nominal state
        np.random.randn(50).astype(np.float32) * 2.0,  # Perturbed state
        np.zeros(50, dtype=np.float32)  # Zero state
    ]
    
    print("\nTesting adaptive gait parameters:")
    for i, state in enumerate(test_states):
        params = adaptation_system.get_adaptive_parameters(state)
        print(f"State {i+1} adaptation:")
        for param_name, param_val in params.items():
            print(f"  {param_name}: {param_val:.3f}")
        print()

run_gait_adaptation_demo()
```

## Summary

This comprehensive section on Control Systems and Navigation for Humanoid Robots covers:

1. **Balance Control**: Center of mass and ZMP-based control systems
2. **Bipedal Locomotion**: Walking pattern generation and control
3. **Multi-Modal Navigation**: Integration of perception and navigation systems
4. **Bio-Inspired Control**: CPGs, neural networks, and reflex-based approaches
5. **Practical Implementation**: Complete walking controller with learning capabilities

Key concepts covered:
- Advanced balance control using ZMP theory
- Multi-modal navigation with perception integration
- Bio-inspired control strategies from neuroscience
- Practical implementation of walking controllers
- Learning-based adaptation for complex terrains

The implementation demonstrates how to create robust, adaptable robotic control systems that can handle the challenges of humanoid locomotion while maintaining stability and efficiency.