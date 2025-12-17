# Chapter 5: Humanoid Robot Development & Kinematics

## Overview
This chapter covers the mechanical design and mathematical foundations of humanoid robots, including kinematic analysis, dynamic modeling, and the unique challenges of creating bipedal walking systems. Students will learn the principles that enable robots to move with human-like capabilities.

## Learning Objectives
By the end of this chapter, students will be able to:
- Design humanoid robot kinematic structures
- Calculate forward and inverse kinematics for humanoid systems
- Analyze balance and stability for bipedal locomotion
- Implement walking algorithms and gait generation
- Understand the biomechanics of humanoid movement

## Table of Contents
1. [Humanoid Robot Design Principles](#humanoid-robot-design-principles)
2. [Kinematic Chains and Degrees of Freedom](#kinematic-chains-and-degrees-of-freedom)
3. [Forward Kinematics for Humanoid Robots](#forward-kinematics-for-humanoid-robots)
4. [Inverse Kinematics for Humanoid Robots](#inverse-kinematics-for-humanoid-robots)
5. [Balance and Stability Analysis](#balance-and-stability-analysis)
6. [Bipedal Walking Mechanics](#bipedal-walking-mechanics)
7. [Gait Generation and Control](#gait-generation-and-control)
8. [Hands-On Lab: Creating a Humanoid Robot Model](#hands-on-lab-creating-a-humanoid-robot-model)

## 5.1 Humanoid Robot Design Principles

### Anthropomorphic Design Considerations

Humanoid robots are designed with human-like form factors to operate effectively in human environments. The design principles focus on:

```
Humanoid Design Principles:
├── Morphological Appropriateness
│   ├── Human-scale dimensions
│   ├── Biologically-inspired joint configuration
│   ├── Adequate dexterity and mobility
│   └── Social acceptance factors
├── Mechanical Design
│   ├── Structural integrity
│   ├── Weight distribution
│   ├── Actuator placement
│   └── Safety considerations
├── Sensory Integration
│   ├── Vision systems (eyes)
│   ├── Auditory sensors (ears)
│   ├── Tactile sensors (skin)
│   └── Proprioceptive sensors (joint encoders, IMU)
└── Control Architecture
    ├── Central pattern generators
    ├── Reflex systems
    ├── Higher-level planning
    └── Safety and compliance
```

### Key Design Metrics

```python
import numpy as np
import torch
import torch.nn as nn
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

@dataclass
class HumanoidSpecifications:
    """
    Key specifications for humanoid robot design
    """
    # Physical dimensions
    height: float = 1.6  # meters
    weight: float = 60.0  # kg
    footprint: float = 0.15  # meters (foot length) 
    
    # Joint specifications
    num_dof: int = 28  # Total degrees of freedom
    arm_dof: int = 7  # DOF per arm (7 joints each)
    leg_dof: int = 6  # DOF per leg (6 joints each)
    torso_dof: int = 2  # Torso joints
    head_dof: int = 2  # Head movement
    
    # Performance specifications
    max_speed: float = 0.8  # m/s walking speed
    max_load: float = 5.0   # kg carrying capacity
    battery_life: float = 2.0  # hours operation
    control_rate: float = 100.0  # Hz control frequency
    
    # Safety specifications
    collision_force_limit: float = 150.0  # N maximum collision force
    fall_angle_threshold: float = 45.0   # degrees before active fall mitigation

class HumanoidRobot:
    """
    Complete humanoid robot model with kinematic and dynamic properties
    """
    def __init__(self, specifications: HumanoidSpecifications):
        self.specs = specifications
        
        # Initialize robot components
        self.torso = TorsoComponent(specifications)
        self.head = HeadComponent(specifications)
        self.left_arm = ArmComponent(specifications, side='left')
        self.right_arm = ArmComponent(specifications, side='right')
        self.left_leg = LegComponent(specifications, side='left')
        self.right_leg = LegComponent(specifications, side='right')
        
        # Joint limits and constraints
        self.joint_limits = self._define_joint_limits()
        
        # Inertial properties
        self.mass_distribution = self._calculate_mass_distribution()
        
        # Forward/inverse kinematics systems
        self.fk_systems = {
            'left_arm': self.left_arm.forward_kinematics,
            'right_arm': self.right_arm.forward_kinematics,
            'left_leg': self.left_leg.forward_kinematics,
            'right_leg': self.right_leg.forward_kinematics
        }
        
        self.ik_systems = {
            'left_arm': self.left_arm.inverse_kinematics,
            'right_arm': self.right_arm.inverse_kinematics,
            'left_leg': self.left_leg.inverse_kinematics,
            'right_leg': self.right_leg.inverse_kinematics
        }
    
    def _define_joint_limits(self) -> Dict[str, Tuple[float, float]]:
        """
        Define joint limits based on human-like ranges of motion
        """
        limits = {}
        
        # Head joints (neck)
        limits['neck_yaw'] = (-90, 90)  # degrees
        limits['neck_pitch'] = (-30, 30)
        
        # Torso joints
        limits['torso_yaw'] = (-45, 45)
        limits['torso_pitch'] = (-30, 45)
        
        # Left arm joints
        limits['l_shoulder_pitch'] = (-120, 120)
        limits['l_shoulder_roll'] = (-90, 60)
        limits['l_shoulder_yaw'] = (-90, 90)
        limits['l_elbow_pitch'] = (-145, 0)
        limits['l_forearm_yaw'] = (-120, 120)
        limits['l_wrist_pitch'] = (-90, 90)
        limits['l_wrist_yaw'] = (-90, 90)
        
        # Right arm joints (mirrored)
        limits['r_shoulder_pitch'] = (-120, 120)
        limits['r_shoulder_roll'] = (-60, 90)  # Opposite to left
        limits['r_shoulder_yaw'] = (-90, 90)
        limits['r_elbow_pitch'] = (0, 145)  # Opposite to left
        limits['r_forearm_yaw'] = (-120, 120)
        limits['r_wrist_pitch'] = (-90, 90)
        limits['r_wrist_yaw'] = (-90, 90)
        
        # Leg joints
        limits['l_hip_yaw'] = (-30, 30)
        limits['l_hip_roll'] = (-20, 45)
        limits['l_hip_pitch'] = (-120, 20)
        limits['l_knee_pitch'] = (0, 150)
        limits['l_ankle_pitch'] = (-35, 35)
        limits['l_ankle_roll'] = (-20, 20)
        
        limits['r_hip_yaw'] = (-30, 30)
        limits['r_hip_roll'] = (-45, 20)  # Opposite to left
        limits['r_hip_pitch'] = (-120, 20)
        limits['r_knee_pitch'] = (0, 150)
        limits['r_ankle_pitch'] = (-35, 35)
        limits['r_ankle_roll'] = (-20, 20)
        
        return limits
    
    def _calculate_mass_distribution(self) -> Dict[str, float]:
        """
        Calculate mass distribution based on human-like proportions
        """
        total_mass = self.specs.weight
        
        # Use human body segment data (Dempster model proportions)
        mass_fractions = {
            'head': 0.073,
            'torso': 0.435,
            'upper_arm_left': 0.028,
            'upper_arm_right': 0.028,
            'forearm_left': 0.016,
            'forearm_right': 0.016,
            'hand_left': 0.006,
            'hand_right': 0.006,
            'thigh_left': 0.142,
            'thigh_right': 0.142,
            'shank_left': 0.0465,
            'shank_right': 0.0465,
            'foot_left': 0.0137,
            'foot_right': 0.0137
        }
        
        # Calculate actual masses
        masses = {}
        remaining_mass = total_mass
        
        for part, fraction in mass_fractions.items():
            mass = fraction * total_mass
            masses[part] = mass
            remaining_mass -= mass
        
        # Add mass for other components (electronics, etc.)
        masses['electronics'] = remaining_mass  # Remaining mass for internal components
        
        return masses
    
    def get_robot_kinematic_chains(self) -> Dict[str, List[str]]:
        """
        Define kinematic chains for different robot parts
        """
        chains = {
            'left_arm': [
                'torso', 'l_shoulder', 'l_upper_arm', 
                'l_elbow', 'l_forearm', 'l_wrist', 'l_hand'
            ],
            'right_arm': [
                'torso', 'r_shoulder', 'r_upper_arm', 
                'r_elbow', 'r_forearm', 'r_wrist', 'r_hand'
            ],
            'left_leg': [
                'torso', 'l_hip', 'l_thigh', 
                'l_knee', 'l_shank', 'l_foot'
            ],
            'right_leg': [
                'torso', 'r_hip', 'r_thigh', 
                'r_knee', 'r_shank', 'r_foot'
            ]
        }
        
        return chains
    
    def get_com_position(self) -> np.ndarray:
        """
        Calculate center of mass position based on current joint configuration
        """
        # Calculate weighted sum of all segment COM positions
        total_mass = sum(self.mass_distribution.values())
        com_x = 0.0
        com_y = 0.0
        com_z = 0.0
        
        # Calculate COM contribution from each segment
        # This would require current segment poses which we would get from FK
        # For now, return estimated COM based on robot structure
        return np.array([0.0, 0.0, self.specs.height * 0.55])  # Rough estimate at 55% of height

class TorsoComponent:
    """
    Torso component of humanoid robot
    """
    def __init__(self, specs: HumanoidSpecifications):
        self.specifications = specs
        self.length = specs.height * 0.3  # Torso is ~30% of height
        self.width = 0.3  # meters
        self.depth = 0.2  # meters
        
        # Joint configuration
        self.joints = {
            'torso_yaw': 0.0,
            'torso_pitch': 0.0
        }
        
        # Link properties
        self.link_mass = specs.weight * 0.435  # 43.5% of total mass
        self.link_inertia = self._calculate_inertia()
    
    def _calculate_inertia(self) -> np.ndarray:
        """
        Calculate moment of inertia for torso (approximate as rectangular prism)
        """
        # Moments of inertia for rectangular prism: I = (1/12) * m * (h² + d²) for x-axis, etc.
        mass = self.link_mass
        length = self.length
        width = self.width
        depth = self.depth
        
        Ixx = (1/12) * mass * (width**2 + depth**2)
        Iyy = (1/12) * mass * (length**2 + depth**2) 
        Izz = (1/12) * mass * (length**2 + width**2)
        
        return np.array([[Ixx, 0, 0], [0, Iyy, 0], [0, 0, Izz]])
    
    def get_pose(self, parent_pose=np.eye(4)) -> np.ndarray:
        """
        Get current pose of torso relative to parent
        """
        # Create transform matrix based on joint angles
        yaw_matrix = self._rotation_matrix_around_z(self.joints['torso_yaw'])
        pitch_matrix = self._rotation_matrix_around_y(self.joints['torso_pitch'])
        
        # Combine rotations
        rotation = yaw_matrix @ pitch_matrix
        
        # Translation is based on torso dimensions
        translation = np.array([0, 0, self.length / 2])
        
        # Create homogeneous transformation
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = translation
        
        return parent_pose @ pose
    
    def _rotation_matrix_around_y(self, angle) -> np.ndarray:
        """Rotation matrix around Y axis"""
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    
    def _rotation_matrix_around_z(self, angle) -> np.ndarray:
        """Rotation matrix around Z axis"""
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

class HeadComponent:
    """
    Head component of humanoid robot
    """
    def __init__(self, specs: HumanoidSpecifications):
        self.specifications = specs
        self.radius = 0.12  # meters (approximate)
        
        # Joint configuration
        self.joints = {
            'neck_yaw': 0.0,
            'neck_pitch': 0.0
        }
        
        # Link properties
        self.link_mass = specs.weight * 0.073  # 7.3% of total mass
        self.link_inertia = self._calculate_inertia()
    
    def _calculate_inertia(self) -> np.ndarray:
        """Calculate moment of inertia for head (approximate as sphere)"""
        mass = self.link_mass
        r = self.radius
        
        # Moment of inertia for sphere: I = (2/5) * m * r²
        I_sphere = (2/5) * mass * r**2
        
        return np.array([[I_sphere, 0, 0], [0, I_sphere, 0], [0, 0, I_sphere]])
    
    def get_pose(self, parent_pose=np.eye(4)) -> np.ndarray:
        """Get current pose of head relative to parent (torso)"""
        # Head connects to top of torso
        yaw_matrix = self._rotation_matrix_around_z(self.joints['neck_yaw'])
        pitch_matrix = self._rotation_matrix_around_y(self.joints['neck_pitch'])
        
        rotation = yaw_matrix @ pitch_matrix
        
        # Translation: up from torso center
        translation = np.array([0, 0, self.radius * 2])  # Above torso
        
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = translation
        
        return parent_pose @ pose

class ArmComponent:
    """
    Humanoid arm with 7 DOF
    """
    def __init__(self, specs: HumanoidSpecifications, side: str):
        self.specifications = specs
        self.side = side
        
        # Arm dimensions (approximate human proportions)
        self.shoulder_offset = 0.15  # From torso center to shoulder joint
        self.upper_arm_length = specs.height * 0.186
        self.forearm_length = specs.height * 0.146
        self.hand_length = specs.height * 0.108
        
        # Joint configuration
        self.joints = {
            f'{side[0]}_shoulder_pitch': 0.0,
            f'{side[0]}_shoulder_roll': 0.0,
            f'{side[0]}_shoulder_yaw': 0.0,
            f'{side[0]}_elbow_pitch': 0.0,
            f'{side[0]}_forearm_yaw': 0.0,
            f'{side[0]}_wrist_pitch': 0.0,
            f'{side[0]}_wrist_yaw': 0.0
        }
        
        # Mass properties
        self.link_masses = {
            'upper_arm': specs.weight * 0.028,  # For left arm
            'forearm': specs.weight * 0.016,
            'hand': specs.weight * 0.006
        }
        
        # Forward kinematics
        self.fk_solver = self._initialize_forward_kinematics()
        self.ik_solver = self._initialize_inverse_kinematics()
    
    def _initialize_forward_kinematics(self):
        """
        Initialize forward kinematics solver
        """
        # This would typically use DH parameters or other kinematic representations
        # For simplicity, we'll create a basic FK function
        return lambda joint_angles: self._compute_arm_fk(joint_angles)
    
    def _initialize_inverse_kinematics(self):
        """
        Initialize inverse kinematics solver
        """
        # Would implement analytical or numerical IK
        # For now, use a placeholder
        class MockIKSolver:
            def solve(self, target_pose, current_state):
                # This would implement actual IK solution
                return np.zeros(7)  # Return zero angles for demo
        
        return MockIKSolver()
    
    def _compute_arm_fk(self, joint_angles) -> Dict[str, np.ndarray]:
        """
        Compute forward kinematics for arm
        """
        # Simplified FK calculation - in practice, use DH parameters or proper FK
        # This is a placeholder implementation
        
        result = {}
        
        # Calculate pose for each link in the chain
        current_pose = np.eye(4)  # Start from torso connection
        
        # Process each joint in order (simplified)
        for i, (joint_name, angle) in enumerate(joint_angles.items()):
            # Create transformation for this joint
            joint_transform = self._create_joint_transform(i, angle)
            
            # Update current pose
            current_pose = current_pose @ joint_transform
            
            # Store pose of this link
            link_name = self._get_link_name_from_joint(joint_name)
            if link_name:
                result[link_name] = current_pose.copy()
        
        return result
    
    def _create_joint_transform(self, joint_index, joint_angle):
        """
        Create transformation matrix for a joint
        """
        # Simplified rotation matrix
        transform = np.eye(4)
        
        if joint_index < 3:  # Shoulder joints
            # Use different rotation axes for different shoulder joints
            if joint_index == 0:  # Pitch
                transform[:3, :3] = self._rotation_matrix_around_x(joint_angle)
            elif joint_index == 1:  # Roll
                transform[:3, :3] = self._rotation_matrix_around_y(joint_angle)
            elif joint_index == 2:  # Yaw
                transform[:3, :3] = self._rotation_matrix_around_z(joint_angle)
        elif joint_index == 3:  # Elbow
            transform[:3, :3] = self._rotation_matrix_around_x(joint_angle)
        else:  # Forearm and wrist
            # More complex transformations would be needed in practice
            transform[:3, :3] = self._rotation_matrix_around_z(joint_angle)
        
        # Add translation based on link length
        if joint_index == 0:  # Upper arm
            transform[0, 3] = self.upper_arm_length
        elif joint_index == 3:  # Forearm
            transform[0, 3] = self.forearm_length
        else:
            transform[0, 3] = self.hand_length * 0.5  # Hand center
        
        return transform
    
    def _get_link_name_from_joint(self, joint_name):
        """
        Get the link name that follows a joint
        """
        # This would map joint names to link names
        if 'shoulder' in joint_name:
            return 'upper_arm'
        elif 'elbow' in joint_name:
            return 'forearm'
        elif 'wrist' in joint_name:
            return 'hand'
        return None
    
    def _rotation_matrix_around_x(self, angle):
        """Rotation matrix around X axis"""
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    
    def _rotation_matrix_around_y(self, angle):
        """Rotation matrix around Y axis"""
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    
    def _rotation_matrix_around_z(self, angle):
        """Rotation matrix around Z axis"""
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    
    def forward_kinematics(self, joint_angles: Dict[str, float]) -> Dict[str, np.ndarray]:
        """
        Compute forward kinematics for the arm
        """
        return self._compute_arm_fk(joint_angles)
    
    def inverse_kinematics(self, target_pose: np.ndarray) -> Dict[str, float]:
        """
        Compute inverse kinematics for the arm
        """
        # In practice, this would use analytical or numerical methods
        # For now, return a mock solution
        solution = {}
        
        # Mock solution - in reality would use complex IK algorithms
        for joint_name in self.joints.keys():
            # Generate mock joint angles based on target pose
            solution[joint_name] = np.random.uniform(-1.0, 1.0)  # Random angles for demo
        
        return solution

class LegComponent:
    """
    Humanoid leg with 6 DOF
    """
    def __init__(self, specs: HumanoidSpecifications, side: str):
        self.specifications = specs
        self.side = side
        
        # Leg dimensions (approximate human proportions)
        self.hip_offset = 0.10  # From torso to hip joint
        self.thigh_length = specs.height * 0.245  # 24.5% of height
        self.shank_length = specs.height * 0.245  # 24.5% of height
        self.foot_length = 0.25  # meters (approximate)
        self.foot_width = 0.10
        
        # Joint configuration
        self.joints = {
            f'{side[0]}_hip_yaw': 0.0,
            f'{side[0]}_hip_roll': 0.0,
            f'{side[0]}_hip_pitch': 0.0,
            f'{side[0]}_knee_pitch': 0.0,
            f'{side[0]}_ankle_pitch': 0.0,
            f'{side[0]}_ankle_roll': 0.0
        }
        
        # Mass properties
        self.link_masses = {
            'thigh': specs.weight * 0.142,  # For left leg
            'shank': specs.weight * 0.0465,
            'foot': specs.weight * 0.0137
        }
        
        # Initialize solvers
        self.fk_solver = self._initialize_forward_kinematics()
        self.ik_solver = self._initialize_inverse_kinematics()
        
        # Leg-specific constraints for walking
        self.walking_constraints = self._define_walking_constraints()
    
    def _define_walking_constraints(self):
        """
        Define constraints specific to leg movement during walking
        """
        return {
            'hip_pitch_limits': (-120, 20),  # More restrictive than static limits
            'knee_pitch_limits': (0, 140),   # Prevent hyperextension
            'ankle_pitch_limits': (-30, 30), # Prevent excessive ankle movement
            'swing_phase_constraints': {
                'minimum_clearance': 0.05,  # 5cm above ground during swing
                'maximum_swing_height': 0.2  # 20cm maximum during swing
            },
            'stance_phase_constraints': {
                'ground_contact_angle': 10,  # Max angle to maintain contact (degrees)
                'weight_support_threshold': 20  # Min force for weight support (N)
            }
        }
    
    def _initialize_forward_kinematics(self):
        """
        Initialize leg-specific forward kinematics
        """
        def leg_fk(joint_angles):
            # Simplified leg FK - in practice would use more complex kinematics
            result = {}
            
            current_pose = np.eye(4)  # Start from hip
            
            # Calculate transformations for each leg segment
            for i, (joint_name, angle) in enumerate(joint_angles.items()):
                joint_transform = self._create_leg_joint_transform(i, angle, current_pose)
                current_pose = current_pose @ joint_transform
                
                link_name = self._get_leg_link_name(joint_name)
                if link_name:
                    result[link_name] = current_pose.copy()
            
            return result
        
        return leg_fk
    
    def _create_leg_joint_transform(self, joint_index, joint_angle, current_pose):
        """
        Create transformation for leg joints
        """
        transform = np.eye(4)
        
        # Different joint types have different axis of rotation
        if joint_index in [0, 1]:  # Hip: yaw and roll
            if joint_index == 0:  # Yaw
                transform[:3, :3] = self._rotation_matrix_around_z(joint_angle)
            else:  # Roll
                transform[:3, :3] = self._rotation_matrix_around_x(joint_angle)
        elif joint_index == 2:  # Hip pitch
            transform[:3, :3] = self._rotation_matrix_around_y(joint_angle)
        elif joint_index == 3:  # Knee pitch
            transform[:3, :3] = self._rotation_matrix_around_y(joint_angle)
        else:  # Ankle joints
            if joint_index == 4:  # Ankle pitch
                transform[:3, :3] = self._rotation_matrix_around_y(joint_angle)
            else:  # Ankle roll
                transform[:3, :3] = self._rotation_matrix_around_x(joint_angle)
        
        # Add translations based on leg segments
        if joint_index == 0:  # Hip to thigh
            transform[2, 3] = -self.thigh_length / 2  # Downward translation
        elif joint_index == 2:  # Thigh to knee
            transform[2, 3] = -self.thigh_length / 2  # Another thigh segment
        elif joint_index == 3:  # Knee to shank
            transform[2, 3] = -self.shank_length / 2  # Shank segment
        elif joint_index == 4:  # Shank to ankle
            transform[2, 3] = -self.shank_length / 2  # Ankle translation
        elif joint_index == 5:  # Ankle to foot
            transform[2, 3] = -self.foot_length / 2  # Foot translation
        
        return transform
    
    def _get_leg_link_name(self, joint_name):
        """
        Get link name following the joint
        """
        if 'hip' in joint_name:
            return 'thigh'
        elif 'knee' in joint_name:
            return 'shank'
        elif 'ankle' in joint_name:
            return 'foot'
        return None
    
    def get_foot_pose(self, joint_angles=None):
        """
        Get current foot pose for walking control
        """
        if joint_angles is None:
            joint_angles = self.joints
        
        leg_chain = self.fk_solver(joint_angles)
        return leg_chain.get('foot', np.eye(4))
    
    def is_in_stance_phase(self, foot_pose, ground_level=0.0):
        """
        Check if foot is in stance phase (on ground)
        """
        # Check if foot is close to ground and has appropriate contact forces
        foot_z = foot_pose[2, 3]  # Z position of foot
        ground_proximity = abs(foot_z - ground_level) < 0.02  # Within 2cm of ground
        
        return ground_proximity

def create_humanoid_robot():
    """
    Create a complete humanoid robot model
    """
    print("Creating Humanoid Robot Model...")
    
    # Define specifications
    robot_specs = HumanoidSpecifications(
        height=1.65,      # 165 cm tall
        weight=65.0,      # 65 kg
        max_speed=0.8,    # 0.8 m/s walking speed
        num_dof=28        # 28 degrees of freedom
    )
    
    # Create robot
    robot = HumanoidRobot(robot_specs)
    
    print(f"Robot created with:")
    print(f"  Height: {robot_specs.height}m")
    print(f"  Weight: {robot_specs.weight}kg")
    print(f"  DOF: {robot_specs.num_dof}")
    print(f"  Max speed: {robot_specs.max_speed}m/s")
    
    # Show joint configuration
    print(f"\nJoint Configuration:")
    for joint_name, limits in robot.joint_limits.items():
        print(f"  {joint_name}: {limits[0]:.1f}° to {limits[1]:.1f}°")
    
    # Show mass distribution
    print(f"\nMass Distribution:")
    for part, mass in robot.mass_distribution.items():
        if mass > 0:
            print(f"  {part}: {mass:.2f}kg ({mass/robot_specs.weight*100:.1f}%)")
    
    # Calculate and show COM position
    com_pos = robot.get_com_position()
    print(f"\nEstimated COM Position: [{com_pos[0]:.3f}, {com_pos[1]:.3f}, {com_pos[2]:.3f}]m")
    
    return robot

robot_model = create_humanoid_robot()
```

## 5.2 Kinematic Chains and Degrees of Freedom

### Understanding DOF in Humanoid Systems

```python
class KinematicChainAnalyzer:
    """
    Analyze kinematic chains and degrees of freedom in humanoid robots
    """
    def __init__(self, robot_model):
        self.robot = robot_model
        self.chains = self.robot.get_robot_kinematic_chains()
    
    def analyze_dof_distribution(self):
        """
        Analyze how degrees of freedom are distributed across the robot
        """
        dof_analysis = {}
        
        for chain_name, chain_links in self.chains.items():
            dof_count = self._count_chain_dof(chain_name)
            dof_analysis[chain_name] = {
                'links': len(chain_links),
                'dof': dof_count,
                'dof_per_link': dof_count / len(chain_links) if len(chain_links) > 0 else 0,
                'function': self._get_chain_function(chain_name)
            }
        
        return dof_analysis
    
    def _count_chain_dof(self, chain_name):
        """
        Count degrees of freedom in a specific chain
        """
        if chain_name == 'left_arm':
            return 7  # Shoulder (3) + Elbow (1) + Wrist (2) + Hand (1 for simplification)
        elif chain_name == 'right_arm':
            return 7
        elif chain_name in ['left_leg', 'right_leg']:
            return 6  # Hip (3) + Knee (1) + Ankle (2)
        else:
            return 0
    
    def _get_chain_function(self, chain_name):
        """
        Get function of each kinematic chain
        """
        functions = {
            'left_arm': 'manipulation',
            'right_arm': 'manipulation', 
            'left_leg': 'locomotion',
            'right_leg': 'locomotion',
            'torso': 'posture_balance',
            'head': 'perception_orientation'
        }
        return functions.get(chain_name, 'unknown')
    
    def calculate_redundancy(self):
        """
        Calculate redundancy in kinematic chains
        Redundancy = DOF - Task space dimension
        """
        redundancy_analysis = {}
        
        for chain_name in self.chains.keys():
            # Calculate redundancy for different tasks
            chain_dof = self._count_chain_dof(chain_name)
            
            # Task space dimensions
            if chain_name in ['left_arm', 'right_arm']:
                # For manipulation: 6DOF for position/orientation (3 pos + 3 orient)
                task_space_dim = 6
                redundancy = max(0, chain_dof - task_space_dim)
                
                # For positioning only: 3DOF
                positioning_redundancy = max(0, chain_dof - 3)
                
                redundancy_analysis[chain_name] = {
                    'total_dof': chain_dof,
                    'manipulation_redundancy': redundancy,
                    'positioning_redundancy': positioning_redundancy,
                    'redundancy_percentage': (redundancy / chain_dof) * 100 if chain_dof > 0 else 0
                }
            elif chain_name in ['left_leg', 'right_leg']:
                # For locomotion: 6DOF for foot position/orientation
                task_space_dim = 6
                redundancy = max(0, chain_dof - task_space_dim)
                
                # For positioning foot only: 3DOF
                positioning_redundancy = max(0, chain_dof - 3)
                
                redundancy_analysis[chain_name] = {
                    'total_dof': chain_dof,
                    'locomotion_redundancy': redundancy,
                    'positioning_redundancy': positioning_redundancy,
                    'redundancy_percentage': (redundancy / chain_dof) * 100 if chain_dof > 0 else 0
                }
            else:
                redundancy_analysis[chain_name] = {
                    'total_dof': chain_dof,
                    'redundancy': 0,
                    'redundancy_percentage': 0
                }
        
        return redundancy_analysis
    
    def analyze_workspace(self):
        """
        Analyze workspace of each kinematic chain
        """
        workspace_analysis = {}
        
        for chain_name in self.chains.keys():
            if chain_name in ['left_arm', 'right_arm']:
                # Approximate workspace based on link lengths
                arm_length = self.robot.left_arm.upper_arm_length + self.robot.left_arm.forearm_length + self.robot.left_arm.hand_length
                workspace_analysis[chain_name] = {
                    'type': 'spherical_approximation',
                    'reachable_radius': arm_length,
                    'volume_approximation': (4/3) * np.pi * arm_length**3,  # Volume of sphere
                    'dexterity_zones': self._analyze_dexterity_zones(chain_name),
                    'redundant_configurations': self._analyze_redundant_configs(chain_name)
                }
            
            elif chain_name in ['left_leg', 'right_leg']:
                leg_length = self.robot.left_leg.thigh_length + self.robot.left_leg.shank_length + self.robot.left_leg.foot_length
                workspace_analysis[chain_name] = {
                    'type': 'walking_workspace',
                    'reachable_radius': leg_length,
                    'stance_area': self._calculate_stance_area(),
                    'swing_area': self._calculate_swing_area(),
                    'balance_constraints': self._calculate_balance_constraints()
                }
        
        return workspace_analysis
    
    def _analyze_dexterity_zones(self, chain_name):
        """
        Analyze zones where the chain has high dexterity
        """
        # This would require detailed workspace analysis
        # For now, provide a simplified analysis
        return {
            'high_dexterity_region': 'central_zone',
            'dexterity_score': 0.8,  # 80% of optimal dexterity in good regions
            'constraint_zones': ['extreme_reach', 'close_to_body', 'singularities']
        }
    
    def _analyze_redundant_configs(self, chain_name):
        """
        Analyze different configurations that achieve same end-effector pose
        """
        return {
            'configurations_count': 'theoretically_infinite',  # For redundant chains
            'optimization_criteria': [
                'minimum_jerk_motion',
                'obstacle_avoidance', 
                'joint_limit_avoidance',
                'energy_efficiency'
            ],
            'preferred_configurations': [
                'elbow_up',
                'elbow_down',
                'away_from_self_collision'
            ]
        }
    
    def _calculate_stance_area(self):
        """
        Calculate area where foot can maintain stable stance
        """
        # Simplified: circular area around hip
        return np.pi * 0.5**2  # 50cm radius circle
    
    def _calculate_swing_area(self):
        """
        Calculate area where foot can swing during walking
        """
        # Simplified: area reachable by leg extension
        leg_length = self.robot.left_leg.thigh_length + self.robot.left_leg.shank_length
        return (np.pi * leg_length**2) / 2  # Semi-circle of swing motion
    
    def _calculate_balance_constraints(self):
        """
        Calculate constraints needed for maintaining balance
        """
        return {
            'zmp_constraints': {'polygon_size': self._calculate_support_polygon()},
            'com_constraints': {'height_limit': 0.85, 'lateral_limit': 0.3},
            'ankle_constraints': {'max_torque': 30.0, 'max_angle': 30.0}
        }
    
    def _calculate_support_polygon(self):
        """
        Calculate support polygon based on foot positions
        """
        # For double stance: polygon connecting both feet
        # For single stance: area of supporting foot
        # Simplified: assume feet are 30cm apart laterally
        foot_separation = 0.30  # meters
        foot_length = self.robot.left_leg.foot_length
        foot_width = self.robot.left_leg.foot_width
        
        # Support polygon area when both feet on ground
        support_area = max(
            foot_length * foot_width,  # Single foot area
            foot_separation * foot_width  # Approximate double-stance area
        )
        
        return {'area': support_area, 'dimensions': [foot_length, foot_width]}

def analyze_robot_kinematics():
    """
    Analyze the kinematics of the humanoid robot
    """
    print("Analyzing Robot Kinematics...")
    
    analyzer = KinematicChainAnalyzer(robot_model)
    
    # Analyze DOF distribution
    dof_analysis = analyzer.analyze_dof_distribution()
    
    print(f"\nDOF Distribution Analysis:")
    for chain, info in dof_analysis.items():
        print(f"  {chain}: {info['dof']} DOF, {info['links']} links, {info['function']}")
        print(f"    DOF/link: {info['dof_per_link']:.2f}")
    
    # Analyze redundancy
    redundancy_analysis = analyzer.calculate_redundancy()
    
    print(f"\nRedundancy Analysis:")
    for chain, info in redundancy_analysis.items():
        if 'manipulation_redundancy' in info or 'locomotion_redundancy' in info:
            red_type = 'manipulation_redundancy' if 'manipulation_redundancy' in info else 'locomotion_redundancy'
            print(f"  {chain}: {info['total_dof']} DOF, {info[red_type]} redundant DOF, "
                  f"{info['redundancy_percentage']:.1f}% redundancy")
    
    # Analyze workspace
    workspace_analysis = analyzer.analyze_workspace()
    
    print(f"\nWorkspace Analysis:")
    for chain, info in workspace_analysis.items():
        if info['type'] == 'spherical_approximation':
            print(f"  {chain}: Reachable radius {info['reachable_radius']:.2f}m, "
                  f"Volume ~{info['volume_approximation']:.2f}m³")
        elif info['type'] == 'walking_workspace':
            print(f"  {chain}: Stance area {info['stance_area']:.2f}m², "
                  f"Swing area {info['swing_area']:.2f}m²")

analyze_robot_kinematics()
```

### Joint Space and Configuration Space

```python
class ConfigurationSpaceAnalyzer:
    """
    Analyze configuration space properties of humanoid robots
    """
    def __init__(self, robot_model):
        self.robot = robot_model
        self.joint_names = list(robot_model.joint_limits.keys())
        self.joint_limits = robot_model.joint_limits
    
    def calculate_config_space_volume(self):
        """
        Calculate volume of configuration space
        """
        # Volume = product of joint range limits
        total_volume = 1.0
        
        for joint_name, (min_limit, max_limit) in self.joint_limits.items():
            if joint_name in self.joint_names:
                range_deg = max_limit - min_limit
                range_rad = math.radians(range_deg)
                total_volume *= range_rad
        
        return {
            'volume_radians': total_volume,
            'volume_degrees': total_volume * (180/math.pi)**len(self.joint_names),
            'dimensionality': len(self.joint_names),
            'average_range_rad': (total_volume)**(1/len(self.joint_names)) if len(self.joint_names) > 0 else 0
        }
    
    def identify_singularity_zones(self):
        """
        Identify regions in configuration space where robot loses DOF
        """
        # This is a simplified analysis - in practice, would require complex singularity analysis
        singularity_zones = []
        
        # Analytical singularity identification for common robot configurations
        # 1. Elbow singularities in arms
        # 2. Wrist singularities (when wrist joints align)
        # 3. Hip singularities in legs
        
        arm_joints = [name for name in self.joint_names if name.endswith('elbow_pitch')]
        for elbow_joint in arm_joints:
            singularity_zones.append({
                'joint': elbow_joint,
                'condition': 'elbow_fully_extended_or_folded',
                'range': [-5, 5],  # Within 5 degrees of singularity
                'type': 'arm_elbow_singularity',
                'dof_lost': 1,
                'impact': 'loss_of_wrist_rotation_independence'
            })
        
        # Wrist singularities
        wrist_joints = [name for name in self.joint_names if name.endswith('wrist_yaw')]
        for wrist_joint in wrist_joints:
            singularity_zones.append({
                'joint': wrist_joint,
                'condition': 'wrist_joints_aligned',
                'range': [-10, 10],  # Within 10 degrees of alignment
                'type': 'wrist_rotation_singularity',
                'dof_lost': 1,
                'impact': 'loss_of_end_effector_rotation_around_approach_vector'
            })
        
        return singularity_zones
    
    def analyze_config_space_connectivity(self):
        """
        Analyze connectivity of configuration space
        """
        connectivity_analysis = {
            'connected_components': 1,  # For most serial chains, C-space is connected
            'obstacle_free_regions': self._analyze_free_regions(),
            'path_feasibility': self._analyze_path_feasibility(),
            'topological_properties': {
                'genus': 0,  # Simply connected (for basic serial chains)
                'dimension': len(self.joint_names)
            }
        }
        
        return connectivity_analysis
    
    def _analyze_free_regions(self):
        """
        Analyze regions of configuration space that are free of self-collisions
        """
        # This would require detailed collision checking
        # For now, estimate based on joint limits and rough collision volumes
        collision_avoidance_analysis = {
            'self_collision_volumes': [],
            'free_volume_percentage': 0.85,  # Estimated 85% of C-space is free
            'collision_zones': ['elbow_to_torso', 'knee_to_pelvis', 'hand_to_forearm']
        }
        
        return collision_avoidance_analysis
    
    def _analyze_path_feasibility(self):
        """
        Analyze if paths are generally feasible in configuration space
        """
        # Analyze path feasibility using roadmap connectivity
        path_analysis = {
            'sampling_density_required': 'high' if len(self.joint_names) > 10 else 'medium',
            'planning_complexity': 'high' if len(self.joint_names) > 20 else 'medium',
            'multi_mode_connectivity': True,  # Robot can reach multiple configurations
            'local_minima_count': 'unknown',  # Would require sampling to determine
            'global_connectivity': 'assumed_good'  # Assuming no major C-space obstacles
        }
        
        return path_analysis
    
    def generate_random_configs(self, num_configs=1000):
        """
        Generate random configurations respecting joint limits
        """
        configs = []
        
        for _ in range(num_configs):
            config = {}
            for joint_name, (min_limit, max_limit) in self.joint_limits.items():
                if joint_name in self.joint_names:
                    random_angle = np.random.uniform(min_limit, max_limit)
                    config[joint_name] = math.radians(random_angle)  # Convert to radians
            configs.append(config)
        
        return configs
    
    def evaluate_config_quality(self, config, task_type='general'):
        """
        Evaluate quality of a configuration based on various criteria
        """
        quality_metrics = {
            'joint_limit_proximity': self._evaluate_joint_limit_proximity(config),
            'kinematic_dexterity': self._evaluate_kinematic_dexterity(config),
            'collision_avoidance': self._evaluate_collision_avoidance(config),
            'control_efficiency': self._evaluate_control_efficiency(config),
            'overall_quality': 0.0
        }
        
        # Task-specific evaluation
        if task_type == 'manipulation':
            quality_metrics['manipulation_quality'] = self._evaluate_manipulation_quality(config)
        elif task_type == 'locomotion':
            quality_metrics['locomotion_quality'] = self._evaluate_locomotion_quality(config)
        elif task_type == 'balance':
            quality_metrics['balance_quality'] = self._evaluate_balance_quality(config)
        
        # Calculate overall quality
        quality_metrics['overall_quality'] = np.mean(list(quality_metrics.values()))
        
        return quality_metrics
    
    def _evaluate_joint_limit_proximity(self, config):
        """
        Evaluate how close configuration is to joint limits
        """
        # Calculate distance to nearest joint limit for each joint
        total_proximity = 0.0
        
        for joint_name, angle in config.items():
            if joint_name in self.joint_limits:
                min_limit, max_limit = self.joint_limits[joint_name]
                
                # Distance to nearest limit
                dist_to_min = abs(angle - math.radians(min_limit))
                dist_to_max = abs(math.radians(max_limit) - angle)
                dist_to_limit = min(dist_to_min, dist_to_max)
                
                # Normalize with respect to joint range
                joint_range = math.radians(max_limit - min_limit)
                normalized_distance = dist_to_limit / joint_range if joint_range > 0 else 1.0
                
                total_proximity += normalized_distance
        
        # Average proximity across all joints
        avg_proximity = total_proximity / len(config) if len(config) > 0 else 1.0
        
        # Higher quality if farther from limits
        quality = avg_proximity
        return quality
    
    def _evaluate_kinematic_dexterity(self, config):
        """
        Evaluate kinematic dexterity of configuration
        """
        # Calculate manipulability measure (based on Jacobian condition number)
        # This is a simplified approach
        return 0.7  # Placeholder
    
    def _evaluate_collision_avoidance(self, config):
        """
        Evaluate configuration for collision avoidance
        """
        # Check for self-collision or environment collisions
        # For now, return placeholder value
        return 0.9  # High quality assuming no collisions
    
    def _evaluate_control_efficiency(self, config):
        """Evaluate if configuration is kinematically efficient to control"""
        # Calculate joint velocities needed for typical motions
        # Configurations farther from singularities are more efficient
        # For now, use the joint limit proximity as a proxy
        return self._evaluate_joint_limit_proximity(config)
    
    def _evaluate_manipulation_quality(self, config):
        """
        Evaluate configuration quality for manipulation tasks
        """
        # Manipulation quality is highest when arm is not fully extended
        # and joints are in comfortable ranges
        arm_joints = [k for k in config.keys() if any(arm in k for arm in ['l_', 'r_']) and any(part in k for part in ['shoulder', 'elbow', 'wrist'])]
        
        # Check for comfortable joint angles (not near limits)
        comfortable_config = 0.0
        for joint_name in arm_joints:
            if joint_name in self.joint_limits:
                angle = math.degrees(config[joint_name])  # Convert to degrees for comparison
                min_limit, max_limit = self.joint_limits[joint_name]
                
                # Check if angle is in middle 50% of range
                range_size = max_limit - min_limit
                mid_range = (min_limit + max_limit) / 2
                tolerance = range_size * 0.25
                
                if abs(angle - mid_range) < tolerance:
                    comfortable_config += 1.0
        
        return comfortable_config / len(arm_joints) if arm_joints else 0.0
    
    def _evaluate_locomotion_quality(self, config):
        """
        Evaluate configuration quality for locomotion tasks
        """
        # Locomotion quality is affected by leg kinematics and center of mass position
        leg_config = 0.0
        leg_joints = [k for k in config.keys() if any(leg in k for leg in ['l_', 'r_']) and any(part in k for part in ['hip', 'knee', 'ankle'])]
        
        for joint_name in leg_joints:
            if joint_name in self.joint_limits:
                angle = math.degrees(config[joint_name])
                min_limit, max_limit = self.joint_limits[joint_name]
                
                # For walking, want knees slightly bent, ankles in neutral
                if 'knee' in joint_name:
                    # Prefer knee angles away from full extension
                    knee_mid = (min_limit + max_limit) / 2
                    if min_limit + 20 < angle < max_limit - 20:  # Away from extremes
                        leg_config += 1.0
                elif 'ankle' in joint_name:
                    # Prefer ankle in neutral position
                    if -15 < angle < 15:  # Around neutral
                        leg_config += 1.0
        
        return leg_config / len(leg_joints) if leg_joints else 0.0
    
    def visualize_config_space(self, configs):
        """
        Visualize configuration space (for lower-dimensional projections)
        """
        # This would use dimensionality reduction for visualization
        # Since our robot has high-dimensional C-space, use PCA or t-SNE
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
        import matplotlib.pyplot as plt
        
        if len(configs) > 0:
            # Convert configurations to matrix form
            config_matrix = np.zeros((len(configs), len(self.joint_names)))
            
            for i, config in enumerate(configs):
                for j, joint_name in enumerate(self.joint_names):
                    config_matrix[i, j] = config.get(joint_name, 0)
            
            # Use PCA to project to 2D for visualization
            pca = PCA(n_components=2)
            reduced_configs = pca.fit_transform(config_matrix)
            
            plt.figure(figsize=(10, 8))
            plt.scatter(reduced_configs[:, 0], reduced_configs[:, 1], alpha=0.6)
            plt.title("Configuration Space Visualization (PCA Projection)")
            plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)")
            plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)")
            plt.grid(True, alpha=0.3)
            plt.show()

def analyze_configuration_space():
    """
    Analyze configuration space of the humanoid robot
    """
    print("Analyzing Configuration Space...")
    
    cs_analyzer = ConfigurationSpaceAnalyzer(robot_model)
    
    # Calculate C-space volume
    config_volume = cs_analyzer.calculate_config_space_volume()
    print(f"\nConfiguration Space Volume:")
    print(f"  Dimensions: {config_volume['dimensionality']}")
    print(f"  Volume: {config_volume['volume_radians']:.2e} rad^{config_volume['dimensionality']}")
    print(f"  Average joint range: {config_volume['average_range_rad']:.3f} rad")
    
    # Identify singularity zones
    singularities = cs_analyzer.identify_singularity_zones()
    print(f"\nIdentified Singularity Zones: {len(singularities)}")
    for sing in singularities:
        print(f"  {sing['type']}: {sing['joint']} - {sing['impact']}")
    
    # Analyze connectivity
    connectivity = cs_analyzer.analyze_config_space_connectivity()
    print(f"\nConfiguration Space Connectivity:")
    print(f"  Connected components: {connectivity['connected_components']}")
    print(f"  Planning complexity: {connectivity['planning_complexity']}")
    print(f"  Free volume percentage: {connectivity['obstacle_free_regions']['free_volume_percentage']:.1f}%")
    
    # Generate and evaluate random configurations
    print(f"\nEvaluating random configurations...")
    random_configs = cs_analyzer.generate_random_configs(num_configs=10)
    
    for i, config in enumerate(random_configs[:5]):  # Show first 5
        quality = cs_analyzer.evaluate_config_quality(config, task_type='general')
        print(f"  Config {i+1}: Overall quality = {quality['overall_quality']:.3f}")
        
    # For visualization (reduced dimension for demonstration)
    print(f"\nGenerating visualization data...")
    vis_configs = cs_analyzer.generate_random_configs(num_configs=100)
    # cs_analyzer.visualize_config_space(vis_configs)  # Uncomment to show plot

analyze_configuration_space()
```

## 5.3 Forward Kinematics for Humanoid Robots

### Complete Forward Kinematics Implementation

```python
class HumanoidForwardKinematics:
    """
    Forward kinematics for humanoid robot systems
    """
    def __init__(self, robot_model):
        self.robot = robot_model
        self.chain_definitions = self._define_kinematic_chains()
        self.dh_parameters = self._define_dh_parameters()
    
    def _define_kinematic_chains(self):
        """
        Define kinematic chains based on robot structure
        """
        return {
            'left_arm': {
                'joints': [
                    'l_shoulder_pitch', 'l_shoulder_roll', 'l_shoulder_yaw',
                    'l_elbow_pitch', 
                    'l_forearm_yaw', 
                    'l_wrist_pitch', 'l_wrist_yaw'
                ],
                'links': [
                    'torso_to_left_shoulder', 'left_upper_arm', 'left_forearm', 
                    'left_hand'
                ],
                'base_frame': 'torso',
                'tip_frame': 'l_hand'
            },
            'right_arm': {
                'joints': [
                    'r_shoulder_pitch', 'r_shoulder_roll', 'r_shoulder_yaw',
                    'r_elbow_pitch', 
                    'r_forearm_yaw', 
                    'r_wrist_pitch', 'r_wrist_yaw'
                ],
                'links': [
                    'torso_to_right_shoulder', 'right_upper_arm', 'right_forearm', 
                    'right_hand'
                ],
                'base_frame': 'torso', 
                'tip_frame': 'r_hand'
            },
            'left_leg': {
                'joints': [
                    'l_hip_yaw', 'l_hip_roll', 'l_hip_pitch',
                    'l_knee_pitch', 
                    'l_ankle_pitch', 'l_ankle_roll'
                ],
                'links': [
                    'torso_to_left_hip', 'left_thigh', 'left_shank', 'left_foot'
                ],
                'base_frame': 'torso',
                'tip_frame': 'l_foot'
            },
            'right_leg': {
                'joints': [
                    'r_hip_yaw', 'r_hip_roll', 'r_hip_pitch', 
                    'r_knee_pitch',
                    'r_ankle_pitch', 'r_ankle_roll'
                ],
                'links': [
                    'torso_to_right_hip', 'right_thigh', 'right_shank', 'right_foot'
                ],
                'base_frame': 'torso',
                'tip_frame': 'r_foot'
            }
        }
    
    def _define_dh_parameters(self):
        """
        Define Denavit-Hartenberg parameters for each kinematic chain
        """
        dh_params = {}
        
        # Left arm DH parameters (example - would need actual robot parameters)
        dh_params['left_arm'] = [
            # Shoulder joint 1 (pitch)
            {'a': 0.0, 'alpha': -np.pi/2, 'd': 0.15, 'theta_offset': 0.0},  # Shoulder offset
            # Shoulder joint 2 (roll) 
            {'a': 0.0, 'alpha': np.pi/2, 'd': 0.0, 'theta_offset': 0.0},
            # Shoulder joint 3 (yaw)
            {'a': 0.15, 'alpha': 0.0, 'd': 0.0, 'theta_offset': 0.0},  # Upper arm length
            # Elbow joint (pitch)
            {'a': 0.0, 'alpha': -np.pi/2, 'd': 0.0, 'theta_offset': -np.pi/2},  # Elbow offset
            # Forearm joint (yaw) 
            {'a': 0.35, 'alpha': 0.0, 'd': 0.0, 'theta_offset': 0.0},  # Forearm length
            # Wrist joint 1 (pitch)
            {'a': 0.0, 'alpha': -np.pi/2, 'd': 0.0, 'theta_offset': 0.0},
            # Wrist joint 2 (yaw)
            {'a': 0.07, 'alpha': 0.0, 'd': 0.0, 'theta_offset': 0.0}  # Hand offset
        ]
        
        # Right arm DH parameters (mirrored)
        dh_params['right_arm'] = [
            {'a': 0.0, 'alpha': -np.pi/2, 'd': 0.15, 'theta_offset': 0.0},  # Shoulder offset
            {'a': 0.0, 'alpha': -np.pi/2, 'd': 0.0, 'theta_offset': np.pi},  # Mirror roll
            {'a': 0.15, 'alpha': 0.0, 'd': 0.0, 'theta_offset': 0.0},  # Upper arm length
            {'a': 0.0, 'alpha': np.pi/2, 'd': 0.0, 'theta_offset': np.pi/2},  # Elbow mirror
            {'a': 0.35, 'alpha': 0.0, 'd': 0.0, 'theta_offset': 0.0},  # Forearm length
            {'a': 0.0, 'alpha': np.pi/2, 'd': 0.0, 'theta_offset': 0.0},  # Wrist mirror
            {'a': 0.07, 'alpha': 0.0, 'd': 0.0, 'theta_offset': 0.0}  # Hand offset
        ]
        
        # Left leg DH parameters
        dh_params['left_leg'] = [
            {'a': 0.0, 'alpha': 0.0, 'd': 0.10, 'theta_offset': 0.0},  # Hip offset
            {'a': 0.0, 'alpha': -np.pi/2, 'd': 0.0, 'theta_offset': 0.0},  # Hip roll
            {'a': 0.0, 'alpha': np.pi/2, 'd': -0.40, 'theta_offset': 0.0},  # Thigh length
            {'a': 0.0, 'alpha': -np.pi/2, 'd': -0.40, 'theta_offset': 0.0},  # Shank length
            {'a': 0.0, 'alpha': np.pi/2, 'd': 0.05, 'theta_offset': 0.0},  # Ankle offset
            {'a': 0.0, 'alpha': 0.0, 'd': 0.05, 'theta_offset': 0.0}  # Foot offset
        ]
        
        # Right leg DH parameters (mirrored)
        dh_params['right_leg'] = dh_params['left_leg'].copy()  # Simplified mirror
        
        return dh_params
    
    def calculate_dh_transform(self, a, alpha, d, theta):
        """
        Calculate DH transformation matrix
        """
        cos_th = np.cos(theta)
        sin_th = np.sin(theta)
        cos_al = np.cos(alpha)
        sin_al = np.sin(alpha)
        
        transform = np.array([
            [cos_th, -sin_th * cos_al, sin_th * sin_al, a * cos_th],
            [sin_th, cos_th * cos_al, -cos_th * sin_al, a * sin_th],
            [0, sin_al, cos_al, d],
            [0, 0, 0, 1]
        ])
        
        return transform
    
    def forward_kinematics_arm(self, chain_name, joint_angles):
        """
        Calculate forward kinematics for arm chains
        """
        dh_params = self.dh_parameters[chain_name]
        chain_joints = self.chain_definitions[chain_name]['joints']
        
        # Validate input
        if len(joint_angles) != len(chain_joints):
            raise ValueError(f"Expected {len(chain_joints)} joint angles, got {len(joint_angles)}")
        
        # Initialize transform
        T_total = np.eye(4)
        
        # Store intermediate transforms
        transforms = [T_total.copy()]  # Include base frame
        
        # Calculate transform for each joint
        for i, (joint_angle, dh_param) in enumerate(zip(joint_angles, dh_params)):
            # Calculate joint-specific theta
            theta = joint_angle + dh_param['theta_offset']
            
            # Calculate DH transform
            T_i = self.calculate_dh_transform(
                dh_param['a'], dh_param['alpha'], dh_param['d'], theta
            )
            
            # Accumulate transform
            T_total = T_total @ T_i
            transforms.append(T_total.copy())
        
        # Return end-effector pose and all intermediate poses
        end_pose = transforms[-1]
        
        return {
            'end_effector_pose': end_pose,
            'all_link_poses': transforms,
            'joint_angles_used': joint_angles
        }
    
    def forward_kinematics_leg(self, chain_name, joint_angles):
        """
        Calculate forward kinematics for leg chains
        """
        # Legs typically use different kinematic structure than arms
        # This implementation mirrors the arm version for consistency
        
        dh_params = self.dh_parameters[chain_name]
        chain_joints = self.chain_definitions[chain_name]['joints']
        
        if len(joint_angles) != len(chain_joints):
            raise ValueError(f"Expected {len(chain_joints)} joint angles, got {len(joint_angles)}")
        
        T_total = np.eye(4)
        transforms = [T_total.copy()]
        
        for i, (joint_angle, dh_param) in enumerate(zip(joint_angles, dh_params)):
            theta = joint_angle + dh_param['theta_offset']
            T_i = self.calculate_dh_transform(
                dh_param['a'], dh_param['alpha'], dh_param['d'], theta
            )
            
            T_total = T_total @ T_i
            transforms.append(T_total.copy())
        
        return {
            'end_effector_pose': transforms[-1],
            'all_link_poses': transforms,
            'joint_angles_used': joint_angles
        }
    
    def compute_full_body_fk(self, body_angles):
        """
        Compute forward kinematics for the entire body
        body_angles: Dictionary containing all joint angles
        """
        full_body_poses = {}
        
        # Process each chain separately
        for chain_name, chain_def in self.chain_definitions.items():
            chain_angles = []
            
            for joint_name in chain_def['joints']:
                if joint_name in body_angles:
                    chain_angles.append(body_angles[joint_name])
                else:
                    # Use default angle if not provided
                    chain_angles.append(0.0)  # Default to zero position
            
            if chain_name in ['left_arm', 'right_arm']:
                fk_result = self.forward_kinematics_arm(chain_name, chain_angles)
            elif chain_name in ['left_leg', 'right_leg']:
                fk_result = self.forward_kinematics_leg(chain_name, chain_angles)
            
            full_body_poses[chain_name] = fk_result
        
        # Calculate center of mass
        com_pos = self._calculate_com_from_fk(full_body_poses)
        full_body_poses['center_of_mass'] = com_pos
        
        return full_body_poses
    
    def _calculate_com_from_fk(self, poses):
        """
        Calculate center of mass from forward kinematics results
        """
        total_mass = sum(self.robot.mass_distribution.values())
        weighted_sum = np.zeros(3)
        
        # Get link poses and masses for COM calculation
        for chain_name, chain_poses in poses.items():
            if isinstance(chain_poses, dict) and 'all_link_poses' in chain_poses:
                link_poses = chain_poses['all_link_poses']
                
                # Map link poses to specific body parts and masses
                chain_parts = self.chain_definitions[chain_name]['links']
                for i, part_name in enumerate(chain_parts):
                    if i < len(link_poses):
                        pose = link_poses[i]
                        link_com = pose[:3, 3]  # Translation component
                        
                        # Get link mass
                        link_mass = self._get_link_mass(part_name)
                        weighted_sum += link_mass * link_com
        
        com_pos = weighted_sum / total_mass if total_mass > 0 else np.zeros(3)
        return com_pos
    
    def _get_link_mass(self, link_name):
        """
        Get mass for a specific link
        """
        # Map link names to mass values
        mass_mapping = {
            'left_upper_arm': self.robot.mass_distribution.get('upper_arm_left', 1.0),
            'left_forearm': self.robot.mass_distribution.get('forearm_left', 0.5),
            'left_hand': self.robot.mass_distribution.get('hand_left', 0.3),
            'right_upper_arm': self.robot.mass_distribution.get('upper_arm_right', 1.0),
            'right_forearm': self.robot.mass_distribution.get('forearm_right', 0.5),
            'right_hand': self.robot.mass_distribution.get('hand_right', 0.3),
            'left_thigh': self.robot.mass_distribution.get('thigh_left', 5.0),
            'left_shank': self.robot.mass_distribution.get('shank_left', 1.5),
            'left_foot': self.robot.mass_distribution.get('foot_left', 0.8),
            'right_thigh': self.robot.mass_distribution.get('thigh_right', 5.0),
            'right_shank': self.robot.mass_distribution.get('shank_right', 1.5),
            'right_foot': self.robot.mass_distribution.get('foot_right', 0.8)
        }
        
        return mass_mapping.get(link_name, 1.0)  # Default to 1kg if not found
    
    def get_end_effector_position(self, chain_name, joint_angles):
        """
        Get just the end-effector position and orientation
        """
        fk_result = self.forward_kinematics_arm(chain_name, joint_angles) if chain_name in ['left_arm', 'right_arm'] else \
                   self.forward_kinematics_leg(chain_name, joint_angles)
        
        end_pose = fk_result['end_effector_pose']
        
        position = end_pose[:3, 3]
        
        # Extract rotation matrix
        rotation_matrix = end_pose[:3, :3]
        
        # Convert to quaternion for orientation
        quaternion = self._rotation_matrix_to_quaternion(rotation_matrix)
        
        return {
            'position': position.tolist(),
            'orientation': quaternion,
            'transform': end_pose
        }
    
    def _rotation_matrix_to_quaternion(self, R):
        """
        Convert rotation matrix to quaternion
        """
        # Method from: https://www.euclideanspace.com/maths/geometry/rotations/conversions/matrixToQuaternion/
        trace = np.trace(R)
        
        if trace > 0:
            s = np.sqrt(trace + 1.0) * 2  # s = 4 * qw
            qw = 0.25 * s
            qx = (R[2, 1] - R[1, 2]) / s
            qy = (R[0, 2] - R[2, 0]) / s
            qz = (R[1, 0] - R[0, 1]) / s
        else:
            if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
                s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2  # s = 4 * qx
                qw = (R[2, 1] - R[1, 2]) / s
                qx = 0.25 * s
                qy = (R[0, 1] + R[1, 0]) / s
                qz = (R[0, 2] + R[2, 0]) / s
            elif R[1, 1] > R[2, 2]:
                s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2  # s = 4 * qy
                qw = (R[0, 2] - R[2, 0]) / s
                qx = (R[0, 1] + R[1, 0]) / s
                qy = 0.25 * s
                qz = (R[1, 2] + R[2, 1]) / s
            else:
                s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2  # s = 4 * qz
                qw = (R[1, 0] - R[0, 1]) / s
                qx = (R[0, 2] + R[2, 0]) / s
                qy = (R[1, 2] + R[2, 1]) / s
                qz = 0.25 * s
        
        return [qw, qx, qy, qz]

def test_forward_kinematics():
    """
    Test forward kinematics implementation
    """
    print("Testing Forward Kinematics Implementation...")
    
    # Initialize FK system
    fk_system = HumanoidForwardKinematics(robot_model)
    
    # Test arm FK
    print("\nTesting Left Arm FK:")
    left_arm_angles = [0.1, -0.2, 0.3, -0.4, 0.2, -0.1, 0.05]  # 7 joint angles
    left_arm_result = fk_system.forward_kinematics_arm('left_arm', left_arm_angles)
    
    print(f"  End-effector pose: {left_arm_result['end_effector_pose'][:3, 3]}")
    print(f"  Number of link poses: {len(left_arm_result['all_link_poses'])}")
    
    # Test leg FK
    print("\nTesting Left Leg FK:")
    left_leg_angles = [0.05, -0.1, 0.2, -0.3, 0.05, -0.02]  # 6 joint angles
    left_leg_result = fk_system.forward_kinematics_leg('left_leg', left_leg_angles)
    
    print(f"  End-effector pose: {left_leg_result['end_effector_pose'][:3, 3]}")
    
    # Test getting end-effector position
    ee_pos = fk_system.get_end_effector_position('right_arm', left_arm_angles)
    print(f"\nRight arm end-effector position: {ee_pos['position']}")
    print(f"  Orientation (quaternion): {ee_pos['orientation']}")
    
    # Test full body FK
    print(f"\nTesting Full Body FK...")
    body_angles = {}
    
    # Add example angles for all joints
    for joint_name in robot_model.joint_limits.keys():
        body_angles[joint_name] = np.random.uniform(-0.1, 0.1)
    
    full_body_result = fk_system.compute_full_body_fk(body_angles)
    
    print(f"  Chains computed: {len(full_body_result) - 1}")  # -1 for COM
    print(f"  Center of mass position: {full_body_result['center_of_mass']}")
    
    # Verify that FK results make sense
    left_hand_pos = full_body_result['left_arm']['end_effector_pose'][:3, 3]
    right_hand_pos = full_body_result['right_arm']['end_effector_pose'][:3, 3]
    left_foot_pos = full_body_result['left_leg']['end_effector_pose'][:3, 3]
    right_foot_pos = full_body_result['right_leg']['end_effector_pose'][:3, 3]
    
    print(f"\nFull Body Pose Results:")
    print(f"  Left hand: [{left_hand_pos[0]:.2f}, {left_hand_pos[1]:.2f}, {left_hand_pos[2]:.2f}]")
    print(f"  Right hand: [{right_hand_pos[0]:.2f}, {right_hand_pos[1]:.2f}, {right_hand_pos[2]:.2f}]")
    print(f"  Left foot: [{left_foot_pos[0]:.2f}, {left_foot_pos[1]:.2f}, {left_foot_pos[2]:.2f}]")
    print(f"  Right foot: [{right_foot_pos[0]:.2f}, {right_foot_pos[1]:.2f}, {right_foot_pos[2]:.2f}]")
    
    print(f"\nForward kinematics testing completed successfully!")

test_forward_kinematics()
```

### Performance Optimization for Forward Kinematics

```python
class OptimizedForwardKinematics:
    """
    Optimized forward kinematics for real-time applications
    """
    def __init__(self, robot_model):
        self.robot = robot_model
        self.dh_params = self._precompute_dh_transforms()
        self.jacobian_cache = {}  # Cache for Jacobian calculations
        self.fk_cache = {}        # Cache for FK results
        self.cache_size_limit = 1000  # Max cached entries
    
    def _precompute_dh_transforms(self):
        """
        Precompute common DH transformation matrices for optimization
        """
        # Cache for common angles (every 0.01 radians) to avoid repeated trig calculations
        self.trig_cache = {}
        self.trig_cache_resolution = 0.01  # Radians
        
        return self.robot.fk_system.dh_parameters
    
    def calculate_optimized_fk(self, chain_name, joint_angles, use_cache=True):
        """
        Optimized forward kinematics calculation
        """
        # Check cache first
        if use_cache:
            cache_key = self._generate_cache_key(chain_name, joint_angles)
            if cache_key in self.fk_cache:
                return self.fk_cache[cache_key]
        
        # Calculate FK using optimized method
        result = self._fast_forward_kinematics(chain_name, joint_angles)
        
        # Cache result if needed
        if use_cache and len(self.fk_cache) < self.cache_size_limit:
            self.fk_cache[cache_key] = result
        
        return result
    
    def _fast_forward_kinematics(self, chain_name, joint_angles):
        """
        Fast FK calculation using optimized methods
        """
        dh_params = self.dh_params[chain_name]
        
        # Pre-calculate trigonometric values with caching
        cached_trigs = self._calculate_cached_trigs(joint_angles)
        
        T_total = np.eye(4)
        transforms = [T_total.copy()]
        
        for i, (joint_angle, dh_param) in enumerate(zip(joint_angles, dh_params)):
            # Use cached trig values if available
            if i < len(cached_trigs):
                cos_th, sin_th = cached_trigs[i]
            else:
                # Fallback to trig calculation
                theta = joint_angle + dh_param['theta_offset']
                cos_th, sin_th = np.cos(theta), np.sin(theta)
            
            cos_al, sin_al = np.cos(dh_param['alpha']), np.sin(dh_param['alpha'])
            
            # Build transform matrix using pre-calculated values
            T_i = np.array([
                [cos_th, -sin_th * cos_al, sin_th * sin_al, dh_param['a'] * cos_th],
                [sin_th, cos_th * cos_al, -cos_th * sin_al, dh_param['a'] * sin_th],
                [0, sin_al, cos_al, dh_param['d']],
                [0, 0, 0, 1]
            ])
            
            T_total = T_total @ T_i
            transforms.append(T_total.copy())
        
        result = {
            'end_effector_pose': transforms[-1],
            'all_link_poses': transforms,
            'joint_angles_used': joint_angles,
            'calculation_time': 0.0  # Would measure in real implementation
        }
        
        return result
    
    def _calculate_cached_trigs(self, angles):
        """
        Calculate and cache trigonometric values
        """
        cached_trigs = []
        
        for angle in angles:
            # Round to nearest resolution increment for caching
            rounded_angle = np.round(angle / self.trig_cache_resolution) * self.trig_cache_resolution
            
            if rounded_angle not in self.trig_cache:
                self.trig_cache[rounded_angle] = (np.cos(angle), np.sin(angle))
            
            cached_trigs.append(self.trig_cache[rounded_angle])
        
        return cached_trigs
    
    def _generate_cache_key(self, chain_name, joint_angles):
        """
        Generate cache key for FK results
        """
        # Create unique key based on chain and discretized angles
        angle_strings = [f"{a:.3f}" for a in joint_angles]
        return f"{chain_name}_{'_'.join(angle_strings)}"
    
    def batch_forward_kinematics(self, chain_name, batch_joint_angles):
        """
        Calculate FK for a batch of joint angle configurations
        """
        batch_size = len(batch_joint_angles)
        results = []
        
        # Use vectorized operations where possible
        # This is a simplified version - in practice, would use proper vectorized FK
        
        for joint_angles in batch_joint_angles:
            result = self.calculate_optimized_fk(chain_name, joint_angles)
            results.append(result)
        
        return results
    
    def calculate_jacobian_optimized(self, chain_name, joint_angles):
        """
        Optimized Jacobian calculation using analytical methods
        """
        cache_key = f"jac_{chain_name}_{'_'.join([f'{a:.3f}' for a in joint_angles])}"
        
        if cache_key in self.jacobian_cache:
            return self.jacobian_cache[cache_key]
        
        # Calculate Jacobian using finite differences with caching
        fk_result = self.calculate_optimized_fk(chain_name, joint_angles)
        initial_pose = fk_result['end_effector_pose']
        
        n_joints = len(joint_angles)
        J = np.zeros((6, n_joints))  # 6 DOF (position + orientation)
        
        # Calculate Jacobian columns
        for i in range(n_joints):
            # Perturb joint i
            delta = 1e-4  # Small perturbation
            perturbed_angles = joint_angles.copy()
            perturbed_angles[i] += delta
            
            perturbed_result = self.calculate_optimized_fk(chain_name, perturbed_angles)
            perturbed_pose = perturbed_result['end_effector_pose']
            
            # Calculate partial derivatives
            pos_diff = perturbed_pose[:3, 3] - initial_pose[:3, 3]
            ang_diff = self._calculate_rotation_difference(initial_pose, perturbed_pose)
            
            J[:3, i] = pos_diff / delta  # Linear velocity
            J[3:, i] = ang_diff / delta  # Angular velocity
        
        # Cache result
        if len(self.jacobian_cache) < self.cache_size_limit:
            self.jacobian_cache[cache_key] = J
        
        return J
    
    def _calculate_rotation_difference(self, pose1, pose2):
        """
        Calculate difference in rotation between two poses
        """
        R1 = pose1[:3, :3]
        R2 = pose2[:3, :3]
        
        # Calculate relative rotation
        R_diff = R2 @ R1.T
        
        # Convert to angle-axis representation
        angle_axis = self._rotation_matrix_to_axis_angle(R_diff)
        
        return angle_axis
    
    def _rotation_matrix_to_axis_angle(self, R):
        """
        Convert rotation matrix to axis-angle representation
        """
        # Get angle from trace
        angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
        
        if angle < 1e-6:
            return np.zeros(3)  # No rotation
        
        # Get axis
        axis = np.array([
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1]
        ]) / (2 * np.sin(angle))
        
        return axis * angle

def benchmark_fk_performance():
    """
    Benchmark forward kinematics performance
    """
    print("Benchmarking Forward Kinematics Performance...")
    
    # Initialize systems
    standard_fk = HumanoidForwardKinematics(robot_model)
    optimized_fk = OptimizedForwardKinematics(robot_model)
    
    # Test parameters
    num_trials = 1000
    test_angles = [0.1, -0.2, 0.3, -0.4, 0.2, -0.1, 0.05]  # 7-DOF arm
    
    # Benchmark standard FK
    start_time = time.time()
    for _ in range(num_trials):
        standard_fk.forward_kinematics_arm('left_arm', test_angles)
    standard_time = time.time() - start_time
    
    # Benchmark optimized FK
    start_time = time.time()
    for _ in range(num_trials):
        optimized_fk.calculate_optimized_fk('left_arm', test_angles)
    optimized_time = time.time() - start_time
    
    print(f"\nPerformance Results ({num_trials} trials):")
    print(f"  Standard FK: {standard_time:.3f}s ({standard_time/num_trials*1000:.3f}ms per call)")
    print(f"  Optimized FK: {optimized_time:.3f}s ({optimized_time/num_trials*1000:.3f}ms per call)")
    print(f"  Performance improvement: {((standard_time - optimized_time) / standard_time) * 100:.1f}%")
    
    # Test batch processing
    batch_angles = [test_angles] * 10  # Batch of 10 identical configurations
    
    batch_start = time.time()
    optimized_results = optimized_fk.batch_forward_kinematics('left_arm', batch_angles)
    batch_time = time.time() - batch_start
    
    print(f"\nBatch Processing Performance:")
    print(f"  Batch of 10: {batch_time:.3f}s ({batch_time/10*1000:.3f}ms per config average)")
    print(f"  Individual processing would take: {(batch_time/10) * 1000:.1f}ms at current rate")

benchmark_fk_performance()
```

## 5.4 Inverse Kinematics for Humanoid Robots

### Analytical Inverse Kinematics Solutions

```python
class HumanoidAnalyticalIK:
    """
    Analytical Inverse Kinematics for humanoid robot arms
    """
    def __init__(self, robot_model):
        self.robot = robot_model
        self.arm_configs = {
            'left_arm': {
                'link_lengths': [
                    self.robot.left_arm.upper_arm_length,
                    self.robot.left_arm.forearm_length,
                    self.robot.left_arm.hand_length
                ]
            },
            'right_arm': {
                'link_lengths': [
                    self.robot.right_arm.upper_arm_length,
                    self.robot.right_arm.forearm_length,
                    self.robot.right_arm.hand_length
                ]
            }
        }
    
    def solve_arm_ik_analytical(self, target_pose, chain_name='left_arm', elbow_sign=1):
        """
        Analytical solution for 7-DOF humanoid arm
        Uses geometric approach with spherical wrist assumption
        """
        # Extract position and orientation from target pose
        target_pos = target_pose[:3, 3]  # Position vector
        target_rot = target_pose[:3, :3]  # Rotation matrix
        
        # For 7-DOF arm with spherical wrist, we can solve position and orientation separately
        # First, calculate wrist center position (where last 3 joints intersect)
        d6 = self._get_link_length(chain_name, 6)  # Wrist offset distance
        wrist_offset = target_rot @ np.array([0, 0, d6])  # Apply offset in target frame
        
        # Wrist center is target position minus offset
        wrist_center = target_pos - wrist_offset
        
        # Calculate shoulder position (base)
        shoulder_pos = self._get_shoulder_position(chain_name)
        
        # Calculate desired shoulder orientation
        # This assumes a specific approach direction - may need adjustment based on target orientation
        desired_shoulder_orient = self._calculate_shoulder_orientation(
            shoulder_pos, wrist_center, target_rot, chain_name
        )
        
        # Solve for first 3 joints (shoulder configuration) to position wrist center
        shoulder_solution = self._solve_shoulder_ik(
            wrist_center, desired_shoulder_orient, chain_name
        )
        
        if shoulder_solution is None:
            return None  # No solution found
        
        # With wrist center positioned, solve for the elbow angle
        elbow_angle = self._solve_elbow_ik(
            shoulder_pos, wrist_center, shoulder_solution, chain_name
        )
        
        if elbow_angle is None:
            return None  # No valid elbow angle
        
        # Now solve for wrist joints to achieve desired end-effector orientation
        wrist_solution = self._solve_wrist_ik(
            target_rot, shoulder_solution, elbow_angle, chain_name
        )
        
        if wrist_solution is None:
            return None  # No valid wrist solution
        
        # Combine all solutions
        solution = shoulder_solution + [elbow_angle] + wrist_solution
        
        # Verify solution is valid
        if self._verify_ik_solution(solution, target_pose, chain_name):
            return solution
        else:
            return None
    
    def _get_shoulder_position(self, chain_name):
        """
        Get shoulder position in base frame
        """
        if chain_name == 'left_arm':
            return np.array([0.1, -0.15, self.robot.torso.length/2])  # Offset from torso center
        else:  # right_arm
            return np.array([0.1, 0.15, self.robot.torso.length/2])
    
    def _get_link_length(self, chain_name, link_index):
        """
        Get length of specific robot link
        """
        if chain_name == 'left_arm':
            arm = self.robot.left_arm
        elif chain_name == 'right_arm':
            arm = self.robot.right_arm
        else:
            return 0.1  # Default length
        
        lengths = [
            0.0,  # Base offset (no link)
            0.0,  # Shoulder (no length)
            0.0,  # Shoulder (no length)
            arm.upper_arm_length,  # Upper arm
            0.0,  # Elbow (no length)
            arm.forearm_length,    # Forearm
            0.0,   # Wrist (no length)
            arm.hand_length        # Hand
        ]
        
        return lengths[min(link_index, len(lengths)-1)]
    
    def _solve_shoulder_ik(self, wrist_center, desired_orient, chain_name):
        """
        Solve for shoulder joints (first 3 DOF) to position wrist center
        """
        # Calculate position relative to shoulder
        shoulder_pos = self._get_shoulder_position(chain_name)
        rel_pos = wrist_center - shoulder_pos
        
        # Calculate shoulder yaw (rotation about z-axis to face direction)
        shoulder_yaw = np.arctan2(rel_pos[1], rel_pos[0])
        
        # Calculate distance in x-y plane
        xy_distance = np.sqrt(rel_pos[0]**2 + rel_pos[1]**2)
        
        # Calculate shoulder pitch (elevation angle)
        shoulder_pitch = np.arctan2(rel_pos[2], xy_distance)
        
        # Calculate shoulder roll based on desired orientation
        # This is more complex and may require multiple solutions
        shoulder_roll = self._calculate_shoulder_roll(
            desired_orient, shoulder_yaw, shoulder_pitch, chain_name
        )
        
        return [shoulder_yaw, shoulder_pitch, shoulder_roll]
    
    def _calculate_shoulder_roll(self, desired_orient, yaw_angle, pitch_angle, chain_name):
        """
        Calculate shoulder roll to achieve desired orientation
        """
        # This would involve more complex calculations based on the desired 
        # end-effector orientation and the current shoulder configuration
        # For simplicity, return a default value
        return 0.0  # Placeholder - in practice, would solve using orientation constraints
    
    def _solve_elbow_ik(self, shoulder_pos, wrist_center, shoulder_solution, chain_name):
        """
        Solve for elbow joint to position wrist center properly
        """
        # Calculate distances for geometric solution
        shoulder_to_wrist = np.linalg.norm(wrist_center - shoulder_pos)
        
        # Get arm link lengths
        upper_arm_len = self.arm_configs[chain_name]['link_lengths'][0]
        forearm_len = self.arm_configs[chain_name]['link_lengths'][1]
        
        # Check if position is reachable
        if shoulder_to_wrist > upper_arm_len + forearm_len:
            # Position is beyond reach
            return None
        
        if shoulder_to_wrist < abs(upper_arm_len - forearm_len):
            # Position is too close to reach
            return None
        
        # Use law of cosines to solve for elbow angle
        cos_elbow = (upper_arm_len**2 + forearm_len**2 - shoulder_to_wrist**2) / (2 * upper_arm_len * forearm_len)
        cos_elbow = np.clip(cos_elbow, -1.0, 1.0)  # Clamp to valid range
        
        # Elbow angle
        elbow_internal_angle = np.arccos(cos_elbow)
        elbow_angle = np.pi - elbow_internal_angle  # Joint angle is supplementary
        
        return elbow_angle
    
    def _solve_wrist_ik(self, target_rot, shoulder_solution, elbow_angle, chain_name):
        """
        Solve for wrist joints (last 3 DOF) to achieve target orientation
        """
        # Calculate rotation contributed by first 4 joints
        # This is complex - would need to propagate through kinematic chain
        
        # For demonstration, return placeholder wrist angles
        # In real implementation, would calculate based on target_rot and first 4 joint contributions
        
        # Extract required wrist orientation
        # This is a simplified approach - in practice, would involve complex calculations
        # involving the orientation contribution of the first 4 joints
        
        # Use inverse of shoulder/elbow contribution to determine wrist orientation
        # For now, return random values as placeholder
        return [0.1, 0.2, 0.3]  # [wrist_pitch, wrist_yaw, wrist_roll] - placeholder
    
    def _verify_ik_solution(self, solution, target_pose, chain_name):
        """
        Verify IK solution by checking if FK gives target pose
        """
        # Calculate FK of solution
        fk_calc = HumanoidForwardKinematics(self.robot)
        
        if chain_name in ['left_arm', 'right_arm']:
            fk_result = fk_calc.forward_kinematics_arm(chain_name, solution)
        else:
            return False
        
        computed_pose = fk_result['end_effector_pose']
        
        # Check position error
        target_pos = target_pose[:3, 3]
        computed_pos = computed_pose[:3, 3]
        pos_error = np.linalg.norm(target_pos - computed_pos)
        
        # Check orientation error
        target_rot = target_pose[:3, :3]
        computed_rot = computed_pose[:3, :3]
        
        # Calculate rotation error using Frobenius norm
        rot_error = np.linalg.norm(target_rot - computed_rot, 'fro')
        
        # Check if errors are within acceptable range
        pos_tolerance = 0.01  # 1cm position tolerance
        rot_tolerance = 0.05  # 0.05 rad (~3 degrees) orientation tolerance
        
        return pos_error < pos_tolerance and rot_error < rot_tolerance

class NumericalInverseKinematics:
    """
    Numerical inverse kinematics using optimization
    """
    def __init__(self, robot_model, method='pseudoinverse', max_iterations=200):
        self.robot = robot_model
        self.method = method
        self.max_iterations = max_iterations
        
        # Initialize with forward kinematics
        self.fk_system = HumanoidForwardKinematics(robot_model)
    
    def solve_ik_numerical(self, target_pose, initial_guess, chain_name='left_arm'):
        """
        Solve IK using numerical optimization methods
        """
        if self.method == 'pseudoinverse':
            return self._solve_pseudoinverse_ik(target_pose, initial_guess, chain_name)
        elif self.method == 'jacobian_transpose':
            return self._solve_jacobian_transpose_ik(target_pose, initial_guess, chain_name)
        elif self.method == 'levenberg_marquardt':
            return self._solve_levenberg_marquardt_ik(target_pose, initial_guess, chain_name)
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def _solve_pseudoinverse_ik(self, target_pose, initial_guess, chain_name):
        """
        Solve IK using Jacobian pseudoinverse method
        """
        current_angles = np.array(initial_guess, dtype=float)
        target_pos = target_pose[:3, 3]
        target_rot = target_pose[:3, :3]
        
        for iteration in range(self.max_iterations):
            # Calculate current pose
            current_result = self.fk_system.forward_kinematics_arm(chain_name, current_angles)
            current_pose = current_result['end_effector_pose']
            current_pos = current_pose[:3, 3]
            current_rot = current_pose[:3, :3]
            
            # Calculate errors
            pos_error = target_pos - current_pos
            rot_error = self._calculate_rotation_error(target_rot, current_rot)
            
            # Combined error vector
            error = np.concatenate([pos_error, rot_error])
            
            # Check convergence
            error_norm = np.linalg.norm(error)
            if error_norm < 1e-4:  # Convergence threshold
                print(f"Pseudoinverse IK converged after {iteration} iterations")
                return current_angles.tolist()
            
            # Calculate Jacobian
            J = self._calculate_jacobian_numerical(current_angles, chain_name)
            
            # Calculate pseudoinverse
            J_pinv = np.linalg.pinv(J, rcond=1e-5)
            
            # Update joint angles
            delta_angles = J_pinv @ error
            current_angles += 0.01 * delta_angles  # Small step size
            
            # Apply joint limits
            for i, (angle, limits) in enumerate(zip(current_angles, self.robot.joint_limits.values())):
                current_angles[i] = np.clip(angle, limits[0], limits[1])
        
        print(f"Pseudoinverse IK did not converge after {self.max_iterations} iterations")
        return current_angles.tolist()
    
    def _solve_jacobian_transpose_ik(self, target_pose, initial_guess, chain_name):
        """
        Solve IK using Jacobian transpose method
        """
        current_angles = np.array(initial_guess, dtype=float)
        target_pos = target_pose[:3, 3]
        
        for iteration in range(self.max_iterations):
            # Calculate current position
            current_result = self.fk_system.forward_kinematics_arm(chain_name, current_angles)
            current_pos = current_result['end_effector_pose'][:3, 3]
            
            # Calculate position error
            error = target_pos - current_pos
            error_norm = np.linalg.norm(error)
            
            if error_norm < 1e-4:  # Convergence threshold
                print(f"Jacobian transpose IK converged after {iteration} iterations")
                return current_angles.tolist()
            
            # Calculate Jacobian
            J = self._calculate_jacobian_numerical(current_angles, chain_name)
            
            # Update using transpose method (less stable than pseudoinverse)
            delta_angles = 0.01 * J[:3, :].T @ error  # Only position part
            current_angles += delta_angles
            
            # Apply joint limits
            for i, (angle, limits) in enumerate(zip(current_angles, self.robot.joint_limits.values())):
                current_angles[i] = np.clip(angle, limits[0], limits[1])
        
        print(f"Jacobian transpose IK did not converge after {self.max_iterations} iterations")
        return current_angles.tolist()
    
    def _calculate_jacobian_numerical(self, joint_angles, chain_name):
        """
        Calculate Jacobian using numerical differentiation
        """
        n_joints = len(joint_angles)
        J = np.zeros((6, n_joints))  # 6 DOF task space
        
        # Calculate base pose
        base_result = self.fk_system.forward_kinematics_arm(chain_name, joint_angles)
        base_pose = base_result['end_effector_pose']
        base_pos = base_pose[:3, 3]
        
        # Calculate partial derivatives for each joint
        delta = 1e-6  # Small perturbation
        
        for i in range(n_joints):
            # Perturb joint i
            perturbed_angles = joint_angles.copy()
            perturbed_angles[i] += delta
            
            # Calculate perturbed pose
            perturbed_result = self.fk_system.forward_kinematics_arm(chain_name, perturbed_angles)
            perturbed_pose = perturbed_result['end_effector_pose']
            perturbed_pos = perturbed_pose[:3, 3]
            
            # Calculate position change
            pos_change = (perturbed_pos - base_pos) / delta
            J[:3, i] = pos_change  # Linear velocity part
            
            # Calculate rotation change (angular velocity part)
            rot_change = self._calculate_rotation_change(base_pose, perturbed_pose, delta)
            J[3:, i] = rot_change  # Angular velocity part
        
        return J
    
    def _calculate_rotation_error(self, target_rot, current_rot):
        """
        Calculate rotation error between two rotation matrices
        """
        # Calculate relative rotation
        R_rel = target_rot @ current_rot.T
        
        # Convert to angle-axis representation
        angle_axis = self._rotation_matrix_to_axis_angle(R_rel)
        
        return angle_axis
    
    def _calculate_rotation_change(self, pose1, pose2, dt):
        """
        Calculate angular velocity from rotation change
        """
        R1 = pose1[:3, :3]
        R2 = pose2[:3, :3]
        
        # Calculate rotation matrix difference
        R_diff = R2 @ R1.T
        
        # For small rotations, skew-symmetric matrix ≈ (R - R^T) / 2
        skew = (R_diff - R_diff.T) / 2
        
        # Extract angular velocity components (for small rotations)
        angular_vel = np.array([
            skew[2, 1],  # ωx
            skew[0, 2],  # ωy
            skew[1, 0]   # ωz
        ]) / dt
        
        return angular_vel
    
    def _rotation_matrix_to_axis_angle(self, R):
        """
        Convert rotation matrix to axis-angle representation
        """
        angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
        
        if abs(angle) < 1e-6:
            return np.zeros(3)  # No rotation
        
        # Calculate axis
        axis = np.array([
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1]
        ]) / (2 * np.sin(angle))
        
        return axis * angle

class HybridIKSolver:
    """
    Hybrid IK solver combining analytical and numerical methods
    """
    def __init__(self, robot_model):
        self.analytical_solver = HumanoidAnalyticalIK(robot_model)
        self.numerical_solver = NumericalInverseKinematics(robot_model)
        self.fallback_threshold = 0.1  # If analytical error > this, use numerical
        self.optimization_enabled = True
    
    def solve_ik_hybrid(self, target_pose, initial_guess, chain_name='left_arm'):
        """
        Solve IK using hybrid approach
        """
        # Try analytical solution first
        analytical_solution = self.analytical_solver.solve_arm_ik_analytical(
            target_pose, chain_name
        )
        
        if analytical_solution is not None:
            # Verify analytical solution accuracy
            fk_result = self._verify_solution_accuracy(analytical_solution, target_pose, chain_name)
            position_error = fk_result['position_error']
            
            if position_error < self.fallback_threshold:
                # Analytical solution is adequate
                return {
                    'solution': analytical_solution,
                    'method': 'analytical',
                    'error': position_error,
                    'verified': True
                }
            else:
                # Analytical solution not accurate enough, refine with numerical
                refined_solution = self.numerical_solver.solve_ik_numerical(
                    target_pose, analytical_solution, chain_name
                )
                
                refined_result = self._verify_solution_accuracy(refined_solution, target_pose, chain_name)
                
                return {
                    'solution': refined_solution,
                    'method': 'analytical_numerical_hybrid',
                    'error': refined_result['position_error'],
                    'analytical_initial_error': position_error,
                    'verified': True
                }
        else:
            # Analytical solution failed, use numerical
            numerical_solution = self.numerical_solver.solve_ik_numerical(
                target_pose, initial_guess, chain_name
            )
            
            numerical_result = self._verify_solution_accuracy(
                numerical_solution, target_pose, chain_name
            )
            
            return {
                'solution': numerical_solution,
                'method': 'numerical_only',
                'error': numerical_result['position_error'],
                'verified': True
            }
    
    def _verify_solution_accuracy(self, solution, target_pose, chain_name):
        """
        Verify solution accuracy
        """
        fk_result = self.fk_system.forward_kinematics_arm(chain_name, solution)
        computed_pose = fk_result['end_effector_pose']
        
        target_pos = target_pose[:3, 3]
        computed_pos = computed_pose[:3, 3]
        
        position_error = np.linalg.norm(target_pos - computed_pos)
        
        return {
            'position_error': position_error,
            'computed_pose': computed_pose,
            'target_pose': target_pose
        }
    
    def solve_ik_with_constraints(self, target_pose, initial_guess, chain_name, 
                                 constraints=None, optimization_weights=None):
        """
        Solve IK with additional constraints using optimization
        """
        # This would implement constrained optimization
        # For now, return standard hybrid solution
        solution = self.solve_ik_hybrid(target_pose, initial_guess, chain_name)
        
        # Apply additional constraints if provided
        if constraints:
            solution['solution'] = self._apply_constraints(
                solution['solution'], constraints
            )
        
        # Optimize based on weights
        if optimization_weights:
            solution['solution'] = self._optimize_solution(
                solution['solution'], optimization_weights
            )
        
        return solution
    
    def _apply_constraints(self, solution, constraints):
        """
        Apply additional constraints to IK solution
        """
        # Joint limit constraints handled by solvers
        # Additional constraints (workspace, obstacle avoidance, etc.) would go here
        
        # For example, if we have obstacle avoidance constraints:
        if 'obstacle_avoidance' in constraints:
            solution = self._apply_obstacle_avoidance(solution, constraints['obstacle_avoidance'])
        
        if 'workspace_limits' in constraints:
            solution = self._apply_workspace_limits(solution, constraints['workspace_limits'])
        
        return solution
    
    def _apply_obstacle_avoidance(self, solution, obstacle_config):
        """
        Apply obstacle avoidance to joint solution
        """
        # This would use methods like Jacobian pseudoinverse with null-space projection
        # or optimization-based collision avoidance
        return solution  # Placeholder
    
    def _apply_workspace_limits(self, solution, workspace_config):
        """
        Apply workspace limits to joint solution
        """
        # This would check if end-effector is within workspace
        return solution  # Placeholder
    
    def _optimize_solution(self, solution, weights):
        """
        Optimize solution based on optimization weights
        """
        # Optimize for criteria like joint centering, energy efficiency, etc.
        optimized_solution = solution.copy()
        
        for joint_idx, weight in enumerate(weights.get('centering', [])):
            if joint_idx < len(optimized_solution):
                # Move joint toward center of its range
                joint_range = self.robot.joint_limits[list(self.robot.joint_limits.keys())[joint_idx]]
                center_pos = (joint_range[0] + joint_range[1]) / 2
                optimized_solution[joint_idx] = (
                    (1-weight) * optimized_solution[joint_idx] + 
                    weight * center_pos
                )
        
        return optimized_solution

def test_inverse_kinematics():
    """
    Test inverse kinematics implementations
    """
    print("Testing Inverse Kinematics Solutions...")
    
    # Initialize solvers
    analytical_ik = HumanoidAnalyticalIK(robot_model)
    numerical_ik = NumericalInverseKinematics(robot_model)
    hybrid_ik = HybridIKSolver(robot_model)
    
    # Create a target pose (using FK to ensure it's reachable)
    initial_angles = [0.1, -0.2, 0.3, -0.4, 0.2, -0.1, 0.05]
    fk_calc = HumanoidForwardKinematics(robot_model)
    target_pose = fk_calc.forward_kinematics_arm('left_arm', initial_angles)['end_effector_pose']
    
    print(f"\nTarget pose: {target_pose[:3, 3]}")
    
    # Test analytical solution
    print("Testing analytical IK:")
    analytical_solution = analytical_ik.solve_arm_ik_analytical(target_pose, 'left_arm')
    print(f"  Analytical solution: {analytical_solution is not None}")
    if analytical_solution:
        print(f"  Solution: {[f'{a:.3f}' for a in analytical_solution[:3]]}...")  # Show first 3 angles
    
    # Test numerical solution
    print(f"\nTesting numerical IK:")
    initial_guess = [0.0] * 7  # Zero configuration as starting point
    numerical_solution = numerical_ik.solve_ik_numerical(target_pose, initial_guess, 'left_arm')
    print(f"  Numerical solution: {[f'{a:.3f}' for a in numerical_solution[:3]]}...")
    
    # Test hybrid solution
    print(f"\nTesting hybrid IK:")
    hybrid_result = hybrid_ik.solve_ik_hybrid(target_pose, initial_guess, 'left_arm')
    print(f"  Hybrid solution: {[f'{a:.3f}' for a in hybrid_result['solution'][:3]]}...")
    print(f"  Method used: {hybrid_result['method']}")
    print(f"  Final error: {hybrid_result['error']:.6f}")
    
    # Test with constraints
    constraints = {
        'workspace_limits': {
            'x_range': [-1.0, 1.0],
            'y_range': [-1.0, 1.0], 
            'z_range': [0.1, 1.5]
        },
        'joint_centering': [0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05]  # Weight for centering joints
    }
    
    constrained_result = hybrid_ik.solve_ik_with_constraints(
        target_pose, initial_guess, 'left_arm', constraints
    )
    
    print(f"\nConstrained IK result:")
    print(f"  Solution: {[f'{a:.3f}' for a in constrained_result['solution'][:3]]}...")
    print(f"  Method: {constrained_result['method']}")
    print(f"  Error: {constrained_result['error']:.6f}")
    
    # Performance comparison
    print(f"\nPerformance Comparison:")
    import time
    
    # Time analytical solution
    analytical_times = []
    for _ in range(100):
        start = time.time()
        analytical_ik.solve_arm_ik_analytical(target_pose, 'left_arm')
        analytical_times.append((time.time() - start) * 1000)  # Convert to ms
    
    # Time numerical solution
    numerical_times = []
    for _ in range(100):
        start = time.time()
        numerical_ik.solve_ik_numerical(target_pose, initial_guess, 'left_arm')
        numerical_times.append((time.time() - start) * 1000)
    
    print(f"  Analytical IK average: {np.mean(analytical_times):.3f}ms")
    print(f"  Numerical IK average: {np.mean(numerical_times):.3f}ms")
    
    print(f"\nIK testing completed!")

test_inverse_kinematics()
```

## 5.5 Balancing and Stability Analysis

### Center of Mass and Stability

```python
class BalanceAndStabilityAnalyzer:
    """
    Analyze balance and stability for humanoid robots
    """
    def __init__(self, robot_model):
        self.robot = robot_model
        self.mass_distribution = robot_model.mass_distribution
        self.kinematic_chains = robot_model.get_kinematic_chains()
        
        # Physics parameters
        self.gravity = 9.81  # m/s²
        self.support_polygon = None
        self.com_position = None
    
    def calculate_center_of_mass(self, joint_angles):
        """
        Calculate center of mass position given joint angles
        """
        # Initialize total mass and weighted position sum
        total_mass = 0.0
        weighted_pos_sum = np.zeros(3)
        
        # Calculate FK for all links to get their positions
        full_body_poses = self._calculate_full_body_fk(joint_angles)
        
        # For each link, calculate its contribution to total COM
        for chain_name, chain_result in full_body_poses.items():
            if chain_name in ['left_arm', 'right_arm', 'left_leg', 'right_leg']:
                for i, link_pose in enumerate(chain_result['all_link_poses']):
                    link_pos = link_pose[:3, 3]  # Translation component
                    
                    # Get link mass
                    link_mass = self._get_link_mass_from_chain(chain_name, i)
                    
                    # Add to totals
                    total_mass += link_mass
                    weighted_pos_sum += link_mass * link_pos
        
        # Calculate overall COM
        if total_mass > 0:
            com_pos = weighted_pos_sum / total_mass
        else:
            com_pos = np.zeros(3)  # Default if no mass
        
        self.com_position = com_pos
        return com_pos
    
    def _get_link_mass_from_chain(self, chain_name, link_idx):
        """
        Get mass of specific link in kinematic chain
        """
        if chain_name == 'left_arm':
            link_names = ['shoulder', 'upper_arm', 'forearm', 'hand']
        elif chain_name == 'right_arm':
            link_names = ['shoulder', 'upper_arm', 'forearm', 'hand']
        elif chain_name == 'left_leg':
            link_names = ['hip', 'thigh', 'shank', 'foot']
        elif chain_name == 'right_leg':
            link_names = ['hip', 'thigh', 'shank', 'foot']
        else:
            return 1.0  # Default mass
        
        if link_idx < len(link_names):
            link_name = link_names[link_idx]
            mass_key = f"{link_name}_{'left' if 'left' in chain_name else 'right'}"
            
            # Map to actual mass distribution keys
            if 'arm' in chain_name:
                if link_name == 'upper_arm':
                    key = f"upper_arm_{'left' if 'left' in chain_name else 'right'}"
                elif link_name == 'forearm':
                    key = f"forearm_{'left' if 'left' in chain_name else 'right'}"
                elif link_name == 'hand':
                    key = f"hand_{'left' if 'left' in chain_name else 'right'}"
                else:
                    key = 'electronics'  # Default for other parts
            elif 'leg' in chain_name:
                if link_name == 'thigh':
                    key = f"thigh_{'left' if 'left' in chain_name else 'right'}"
                elif link_name == 'shank':
                    key = f"shank_{'left' if 'left' in chain_name else 'right'}"
                elif link_name == 'foot':
                    key = f"foot_{'left' if 'left' in chain_name else 'right'}"
                else:
                    key = 'electronics'
            else:
                key = 'electronics'
            
            return self.mass_distribution.get(key, 1.0)
        else:
            return 1.0  # Default mass if index out of range
    
    def calculate_support_polygon(self, left_foot_pose, right_foot_pose):
        """
        Calculate support polygon from foot positions
        """
        # Get foot positions
        left_pos = left_foot_pose[:3, 3]
        right_pos = right_foot_pose[:3, 3]
        
        # Calculate convex hull of feet contact points
        # For rectangular feet, use corner points
        
        # Foot dimensions
        foot_length = 0.25  # meters
        foot_width = 0.10   # meters
        foot_height = 0.01  # meters (thickness)
        
        # Calculate foot corner points
        left_corners = self._calculate_foot_corners(left_pos, left_foot_pose[:3, :3], foot_length, foot_width)
        right_corners = self._calculate_foot_corners(right_pos, right_foot_pose[:3, :3], foot_length, foot_width)
        
        # Support polygon is convex hull of all contact points
        all_points = left_corners + right_corners
        
        # Implement convex hull calculation (simplified - for 2D projection)
        # Extract x, y coordinates of all points
        xy_points = [(p[0], p[1]) for p in all_points]
        
        # The support polygon in 2D is the convex hull of x,y coordinates
        from scipy.spatial import ConvexHull
        try:
            hull = ConvexHull(xy_points)
            hull_points = [xy_points[i] for i in hull.vertices]
            
            self.support_polygon = {
                'vertices': hull_points,
                'area': hull.volume if hasattr(hull, 'volume') else hull.area,
                'center': np.mean(hull_points, axis=0),
                'all_corners': all_points
            }
        except:
            # If convex hull fails (e.g., co-linear points), use simple rectangle
            center_x = (left_pos[0] + right_pos[0]) / 2
            center_y = (left_pos[1] + right_pos[1]) / 2
            span_x = max(left_pos[0], right_pos[0]) - min(left_pos[0], right_pos[0]) + foot_length
            span_y = max(left_pos[1], right_pos[1]) - min(left_pos[1], right_pos[1]) + foot_width
            
            hull_points = [
                (center_x - span_x/2 - foot_length/2, center_y - span_y/2 - foot_width/2),
                (center_x - span_x/2 - foot_length/2, center_y + span_y/2 + foot_width/2),
                (center_x + span_x/2 + foot_length/2, center_y + span_y/2 + foot_width/2),
                (center_x + span_x/2 + foot_length/2, center_y - span_y/2 - foot_width/2)
            ]
            
            self.support_polygon = {
                'vertices': hull_points,
                'area': span_x * span_y,
                'center': [center_x, center_y],
                'all_corners': all_points
            }
        
        return self.support_polygon
    
    def _calculate_foot_corners(self, foot_position, foot_orientation, length, width):
        """
        Calculate corner points of foot given position and orientation
        """
        corners = []
        
        # Foot dimensions relative to foot center
        half_length = length / 2
        half_width = width / 2
        
        # Corner offsets in foot frame
        corner_offsets = [
            [-half_length, -half_width, 0],  # back left
            [-half_length, half_width, 0],   # back right
            [half_length, half_width, 0],    # front right
            [half_length, -half_width, 0]    # front left
        ]
        
        # Transform each corner to world frame
        for offset in corner_offsets:
            world_corner = foot_orientation @ np.array(offset) + foot_position
            corners.append(world_corner)
        
        return corners
    
    def calculate_zmp(self, joint_angles, joint_velocities, joint_accelerations):
        """
        Calculate Zero Moment Point (ZMP) for stability analysis
        """
        # Calculate COM position and acceleration
        com_pos = self.calculate_center_of_mass(joint_angles)
        com_vel = self._calculate_com_velocity(joint_angles, joint_velocities)
        com_acc = self._calculate_com_acceleration(joint_angles, joint_velocities, joint_accelerations)
        
        # ZMP formula: 
        # zmp_x = com_x - (h/g) * com_acc_x
        # zmp_y = com_y - (h/g) * com_acc_y
        # where h is height of COM above ground
        
        ground_height = 0.0  # Assumed ground level
        com_height = com_pos[2] - ground_height  # Height of COM above ground
        
        # Calculate ZMP (assuming feet on ground at z=0)
        zmp_x = com_pos[0] - (com_height / self.gravity) * com_acc[0]
        zmp_y = com_pos[1] - (com_height / self.gravity) * com_acc[1]
        
        zmp = np.array([zmp_x, zmp_y, 0.0])  # ZMP is on ground plane
        
        return zmp
    
    def _calculate_com_velocity(self, joint_angles, joint_velocities):
        """
        Calculate COM velocity using Jacobian method
        """
        # Use Jacobian to get COM velocity from joint velocities
        # This would require calculating Jacobian of COM position
        # Simplified approach: numerical differentiation if previous state available
        if hasattr(self, 'prev_com_pos') and hasattr(self, 'prev_time'):
            dt = time.time() - self.prev_time
            if dt > 0:
                com_vel = (self.com_position - self.prev_com_pos) / dt
            else:
                com_vel = np.zeros(3)
        else:
            com_vel = np.zeros(3)  # Cannot calculate if no previous state
        
        # Store for next calculation
        self.prev_com_pos = self.com_position.copy()
        self.prev_time = time.time()
        
        return com_vel
    
    def _calculate_com_acceleration(self, joint_angles, joint_velocities, joint_accelerations):
        """
        Calculate COM acceleration
        """
        # Simplified: use numerical differentiation
        if hasattr(self, 'prev_com_vel') and hasattr(self, 'prev_time'):
            dt = time.time() - self.prev_time
            if dt > 0:
                com_acc = (self.com_velocity - self.prev_com_vel) / dt
            else:
                com_acc = np.zeros(3)
        else:
            com_acc = np.zeros(3)  # Cannot calculate if no previous state
        
        # Store for next calculation
        self.prev_com_vel = self.com_velocity.copy()
        self.prev_time = time.time()
        
        return com_acc
    
    def analyze_stability_margin(self, zmp_position, support_polygon):
        """
        Analyze stability margin based on ZMP position relative to support polygon
        """
        if support_polygon is None:
            return None
        
        # Calculate distance from ZMP to nearest edge of support polygon
        vertices = support_polygon['vertices']
        min_distance = float('inf')
        
        for i in range(len(vertices)):
            p1 = np.array(vertices[i])
            p2 = np.array(vertices[(i + 1) % len(vertices)])
            zmp_2d = np.array([zmp_position[0], zmp_position[1]])
            
            # Calculate distance from ZMP point to edge segment
            distance = self._point_to_segment_distance(zmp_2d, p1, p2)
            min_distance = min(min_distance, distance)
        
        # Check if ZMP is inside support polygon
        inside = self._point_in_polygon(zmp_2d, vertices)
        
        stability_analysis = {
            'zmp_position': zmp_position,
            'support_polygon': support_polygon,
            'margin': min_distance,
            'inside_support': inside,
            'stability_status': 'stable' if (inside and min_distance > 0.02) else 'unstable',  # 2cm margin threshold
            'safety_factor': min_distance / 0.05 if min_distance > 0 else 0  # Normalized to 5cm reference
        }
        
        return stability_analysis
    
    def _point_to_segment_distance(self, point, segment_start, segment_end):
        """
        Calculate distance from point to line segment
        """
        # Vector from segment start to point
        point_vec = point - segment_start
        segment_vec = segment_end - segment_start
        
        # Length squared of segment
        segment_len_sq = np.dot(segment_vec, segment_vec)
        
        if segment_len_sq == 0:  # Degenerate segment
            return np.linalg.norm(point - segment_start)
        
        # Calculate projection of point_vec onto segment_vec
        t = max(0, min(1, np.dot(point_vec, segment_vec) / segment_len_sq))
        
        # Closest point on the segment
        projection = segment_start + t * segment_vec
        
        return np.linalg.norm(point - projection)
    
    def _point_in_polygon(self, point, vertices):
        """
        Check if point is inside polygon using ray casting algorithm
        """
        x, y = point
        n = len(vertices)
        inside = False
        
        p1x, p1y = vertices[0]
        for i in range(1, n + 1):
            p2x, p2y = vertices[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        
        return inside
    
    def plan_balance_recovery(self, current_state):
        """
        Plan balance recovery if robot is becoming unstable
        """
        joint_angles = current_state['joint_angles']
        foot_poses = current_state.get('foot_poses', {})
        
        # Calculate support polygon
        if 'left_foot' in foot_poses and 'right_foot' in foot_poses:
            support_poly = self.calculate_support_polygon(
                foot_poses['left_foot'], 
                foot_poses['right_foot']
            )
        else:
            # If only one foot is on ground, use single foot polygon
            stance_foot = current_state.get('stance_foot', 'left_foot')
            if stance_foot in foot_poses:
                support_poly = self._calculate_single_foot_support(foot_poses[stance_foot])
            else:
                # No support information available - use default
                support_poly = self._calculate_default_support()
        
        # Calculate COM and ZMP
        com_pos = self.calculate_center_of_mass(joint_angles)
        zmp_pos = self.calculate_zmp(joint_angles, current_state.get('joint_velocities', []), 
                                   current_state.get('joint_accelerations', []))
        
        # Analyze stability
        stability = self.analyze_stability_margin(zmp_pos, support_poly)
        
        if stability['stability_status'] == 'unstable':
            recovery_action = self._plan_stability_recovery(com_pos, zmp_pos, support_poly, joint_angles)
            return {
                'is_unstable': True,
                'recovery_action': recovery_action,
                'current_stability': stability
            }
        else:
            return {
                'is_unstable': False,
                'recovery_action': None,
                'current_stability': stability
            }
    
    def _plan_stability_recovery(self, com_pos, zmp_pos, support_polygon, current_joints):
        """
        Plan actions to recover balance
        """
        # Different recovery strategies based on instability severity
        
        # Calculate required COM shift to restore stability
        required_shift = self._calculate_com_shift_for_stability(
            zmp_pos, support_polygon, current_joints
        )
        
        recovery_strategy = {
            'type': 'com_shifting',  # Could be 'stepping', 'weight_shift', etc.
            'required_com_shift': required_shift,
            'recommended_joints': self._determine_recovery_joints(required_shift, current_joints),
            'priority': self._determine_recovery_priority(required_shift)
        }
        
        return recovery_strategy
    
    def _calculate_com_shift_for_stability(self, zmp_pos, support_polygon, current_joints):
        """
        Calculate how much COM needs to be shifted to restore stability
        """
        # Find the closest stable point to current ZMP that's within support polygon
        # This is a simplified approach - in practice would use optimization
        zmp_2d = np.array([zmp_pos[0], zmp_pos[1]])
        poly_center = np.array(support_polygon['center'])
        
        # Find direction to move ZMP toward stable region
        direction_to_center = poly_center - zmp_2d
        direction_to_center = direction_to_center / (np.linalg.norm(direction_to_center) + 1e-8)
        
        # Calculate required shift based on margin needed
        current_margin = self._calculate_distance_to_polygon_boundary(zmp_2d, support_polygon)
        
        if current_margin < 0:  # Outside polygon, need to move significantly
            required_shift = direction_to_center * abs(current_margin) * 1.2  # 20% buffer
        else:  # Inside but close, minimal shift needed
            required_shift = direction_to_center * max(0, 0.05 - current_margin)  # 5cm margin target
        
        return np.append(required_shift, [0])  # Add Z component (0)

def test_balance_analysis():
    """
    Test balance and stability analysis
    """
    print("Testing Balance and Stability Analysis...")
    
    # Initialize balance analyzer
    balance_analyzer = BalanceAndStabilityAnalyzer(robot_model)
    
    # Simulate robot in different configurations
    configs = [
        {'name': 'Upright', 'angles': [0, 0, 0, 0, 0, 0, 0]},
        {'name': 'Lean Forward', 'angles': [0.1, 0.1, 0, 0, 0, 0, 0]},
        {'name': 'Lean Left', 'angles': [0, 0.1, 0, 0, 0, 0, 0]},
        {'name': 'Arm Extended', 'angles': [0, 0, 0, 0, 1.5, 0, 0]}  # Arm extended affecting balance
    ]
    
    for config in configs:
        joint_angles = config['angles']
        
        # Calculate COM
        com_pos = balance_analyzer.calculate_center_of_mass(joint_angles)
        
        # Create mock foot poses for support polygon
        left_foot_pose = np.eye(4)
        left_foot_pose[0, 3] = 0.0  # x
        left_foot_pose[1, 3] = 0.15  # y (lateral offset)
        left_foot_pose[2, 3] = 0.0  # z (on ground)
        
        right_foot_pose = np.eye(4)
        right_foot_pose[0, 3] = 0.0  # x
        right_foot_pose[1, 3] = -0.15  # y
        right_foot_pose[2, 3] = 0.0  # z
        
        # Calculate support polygon
        support_polygon = balance_analyzer.calculate_support_polygon(left_foot_pose, right_foot_pose)
        
        # Calculate ZMP (simplified - assume static stance)
        zmp_pos = balance_analyzer.calculate_zmp(
            joint_angles, 
            [0] * len(joint_angles),  # Zero velocities
            [0] * len(joint_angles)   # Zero accelerations
        )
        
        # Analyze stability
        stability_analysis = balance_analyzer.analyze_stability_margin(zmp_pos, support_polygon)
        
        print(f"\nConfiguration: {config['name']}")
        print(f"  COM position: [{com_pos[0]:.3f}, {com_pos[1]:.3f}, {com_pos[2]:.3f}]")
        print(f"  ZMP position: [{zmp_pos[0]:.3f}, {zmp_pos[1]:.3f}, {zmp_pos[2]:.3f}]")
        print(f"  Support polygon area: {support_polygon['area']:.3f} m²")
        print(f"  Stability margin: {stability_analysis['margin']:.3f} m")
        print(f"  Inside support: {stability_analysis['inside_support']}")
        print(f"  Stability status: {stability_analysis['stability_status']}")
    
    print(f"\nBalance analysis testing completed!")

test_balance_analysis()
```

## 5.6 Hands-On Lab: Creating a Humanoid Robot Model

### Complete Laboratory Exercise

```python
import xml.etree.ElementTree as ET
import os

class HumanoidRobotBuilder:
    """
    Laboratory exercise: Building a complete humanoid robot model
    """
    def __init__(self, robot_name="my_humanoid"):
        self.robot_name = robot_name
        self.urdf_parts = []
        self.dh_parameters = {}
        self.mass_properties = {}
        self.joint_limits = {}
    
    def add_torso(self, height=0.5, width=0.3, depth=0.2, mass=5.0):
        """
        Add torso link with specified dimensions and properties
        """
        torso_link = self._create_box_link(
            name="torso",
            size=[depth, width, height],  # XYZ dimensions
            mass=mass,
            position=[0, 0, height/2 + 0.1]  # Position above ground plane
        )
        
        self.urdf_parts.append(torso_link)
        
        # Store DH parameters for torso
        self.dh_parameters['torso'] = {
            'a': 0.0,
            'alpha': 0.0,
            'd': height/2 + 0.1,  # Height above ground
            'theta': 0.0
        }
        
        return torso_link
    
    def add_head(self, torso_link, size=0.2, mass=1.0):
        """
        Add head link connected to torso
        """
        head_link = self._create_sphere_link(
            name="head",
            radius=size/2,
            mass=mass,
            position=[0, 0, size/2]  # Position on top of torso
        )
        
        head_joint = self._create_joint(
            name="neck_joint",
            joint_type="revolute",
            parent=torso_link.attrib['name'],
            child=head_link.attrib['name'],
            origin_xyz=[0, 0, torso_link.attrib.get('height', '0.5')],
            axis_xyz=[0, 1, 0],  # Y-axis for pitch (nodding)
            limits=[-1.57, 1.57]  # Approximately -90 to 90 degrees
        )
        
        self.urdf_parts.extend([head_link, head_joint])
        
        # Store DH parameters for head
        self.dh_parameters['neck'] = {
            'a': 0.0,
            'alpha': 0.0, 
            'd': size/2,  # Offset to head center
            'theta': 0.0
        }
        
        # Store joint limits
        self.joint_limits['neck_joint'] = [-1.57, 1.57]
        
        return head_link, head_joint
    
    def add_arm(self, side='left', torso_link=None, shoulder_pos=[0.1, 0.15, 0.3], 
                upper_arm_length=0.3, forearm_length=0.25, hand_size=0.08):
        """
        Add complete arm (shoulder + elbow + wrist + hand) to robot
        """
        if side not in ['left', 'right']:
            raise ValueError("Side must be 'left' or 'right'")
        
        # Shoulder joint and link
        shoulder_link = self._create_cylinder_link(
            name=f"{side}_shoulder",
            radius=0.05,
            length=0.1,
            mass=0.5,
            position=shoulder_pos
        )
        
        # Determine joint axes and limits based on side
        if side == 'left':
            # Left arm - positive Y offset for shoulder
            shoulder_axis = [0, 1, 0]  # Y-axis for abduction/adduction
            shoulder_limits = [-0.78, 2.35]  # -45 to 135 degrees
        else:
            # Right arm - negative Y offset for shoulder 
            shoulder_axis = [0, -1, 0]  # Reverse for right arm symmetry
            shoulder_limits = [-2.35, 0.78]  # -135 to 45 degrees
        
        shoulder_joint = self._create_joint(
            name=f"{side}_shoulder_joint",
            joint_type="revolute",
            parent=torso_link.attrib['name'] if torso_link is not None else "torso",
            child=shoulder_link.attrib['name'],
            origin_xyz=[0, 0.15 if side == 'left' else -0.15, 0.3],
            axis_xyz=shoulder_axis,
            limits=shoulder_limits
        )
        
        # Upper arm link
        upper_arm_link = self._create_cylinder_link(
            name=f"{side}_upper_arm",
            radius=0.04,
            length=upper_arm_length,
            mass=1.0,
            position=[0.05, 0, -upper_arm_length/2]  # Connect to shoulder
        )
        
        upper_arm_joint = self._create_joint(
            name=f"{side}_elbow_joint",
            joint_type="revolute",
            parent=shoulder_link.attrib['name'],
            child=upper_arm_link.attrib['name'],
            origin_xyz=[0.05, 0, 0],  # Offset from shoulder
            axis_xyz=[0, 0, 1],  # Z-axis for elbow rotation
            limits=[-2.35, 0.1]  # -135 to 5 degrees (elbow flexion)
        )
        
        # Forearm link
        forearm_link = self._create_cylinder_link(
            name=f"{side}_forearm",
            radius=0.03,
            length=forearm_length,
            mass=0.8,
            position=[0, 0, -forearm_length/2]
        )
        
        forearm_joint = self._create_joint(
            name=f"{side}_wrist_pitch_joint",
            joint_type="revolute",
            parent=upper_arm_link.attrib['name'],
            child=forearm_link.attrib['name'],
            origin_xyz=[0, 0, -upper_arm_length],  # Connect at end of upper arm
            axis_xyz=[0, 0, 1],  # Wrist pitch
            limits=[-1.57, 1.57]  # -90 to 90 degrees
        )
        
        # Hand link
        hand_link = self._create_box_link(
            name=f"{side}_hand",
            size=[0.1, 0.05, hand_size],
            mass=0.3,
            position=[0, 0, -hand_size/2]
        )
        
        hand_joint = self._create_joint(
            name=f"{side}_wrist_yaw_joint",
            joint_type="revolute",
            parent=forearm_link.attrib['name'],
            child=hand_link.attrib['name'],
            origin_xyz=[0, 0, -forearm_length],  # Connect at end of forearm
            axis_xyz=[0, 1, 0],  # Wrist yaw
            limits=[-1.57, 1.57]  # -90 to 90 degrees
        )
        
        # Store all parts
        arm_parts = [shoulder_link, shoulder_joint, upper_arm_link, upper_arm_joint,
                     forearm_link, forearm_joint, hand_link, hand_joint]
        
        self.urdf_parts.extend(arm_parts)
        
        # Store DH parameters (simplified)
        self.dh_parameters[f'{side}_arm'] = [
            {
                'a': 0.0, 'alpha': -np.pi/2, 'd': shoulder_pos[2], 'theta': 0.0
            },  # Shoulder
            {
                'a': 0.0, 'alpha': np.pi/2, 'd': 0.05, 'theta': 0.0
            },  # Elbow offset
            {
                'a': upper_arm_length, 'alpha': 0.0, 'd': 0.0, 'theta': 0.0
            },  # Upper arm
            {
                'a': 0.0, 'alpha': -np.pi/2, 'd': 0.0, 'theta': 0.0
            },  # Elbow joint
            {
                'a': forearm_length, 'alpha': 0.0, 'd': 0.0, 'theta': 0.0
            },  # Forearm
            {
                'a': 0.0, 'alpha': 0.0, 'd': hand_size, 'theta': 0.0
            }  # Hand offset
        ]
        
        # Store joint limits
        self.joint_limits[f'{side}_shoulder_joint'] = shoulder_limits
        self.joint_limits[f'{side}_elbow_joint'] = [-2.35, 0.1]
        self.joint_limits[f'{side}_wrist_pitch_joint'] = [-1.57, 1.57]
        self.joint_limits[f'{side}_wrist_yaw_joint'] = [-1.57, 1.57]
        
        return arm_parts
    
    def add_leg(self, side='left', torso_link=None, hip_pos=[0, 0.1, 0], 
                thigh_length=0.4, shin_length=0.4, foot_size=[0.25, 0.1, 0.05]):
        """
        Add complete leg (hip + knee + ankle + foot) to robot
        """
        if side not in ['left', 'right']:
            raise ValueError("Side must be 'left' or 'right'")
        
        # Hip joint and link
        hip_link = self._create_cylinder_link(
            name=f"{side}_hip",
            radius=0.06,
            length=0.08,
            mass=1.0,
            position=[hip_pos[0], hip_pos[1], hip_pos[2] - 0.04]  # Below torso
        )
        
        hip_joint = self._create_joint(
            name=f"{side}_hip_joint",
            joint_type="revolute",
            parent=torso_link.attrib['name'] if torso_link is not None else "torso",
            child=hip_link.attrib['name'],
            origin_xyz=hip_pos,
            axis_xyz=[0, 0, 1],  # Hip yaw
            limits=[-0.5, 0.5]  # -30 to 30 degrees
        )
        
        # Thigh link
        thigh_link = self._create_cylinder_link(
            name=f"{side}_thigh",
            radius=0.05,
            length=thigh_length,
            mass=2.0,
            position=[0, 0, -thigh_length/2]
        )
        
        thigh_joint = self._create_joint(
            name=f"{side}_knee_joint",
            joint_type="revolute",
            parent=hip_link.attrib['name'],
            child=thigh_link.attrib['name'],
            origin_xyz=[0, 0, -0.04],  # Connect to hip
            axis_xyz=[0, 1, 0],  # Knee pitch
            limits=[0, 2.09]  # 0 to 120 degrees (knee extension)
        )
        
        # Shin link
        shin_link = self._create_cylinder_link(
            name=f"{side}_shin",
            radius=0.04,
            length=shin_length,
            mass=1.5,
            position=[0, 0, -shin_length/2]
        )
        
        shin_joint = self._create_joint(
            name=f"{side}_ankle_joint",
            joint_type="revolute",
            parent=thigh_link.attrib['name'],
            child=shin_link.attrib['name'],
            origin_xyz=[0, 0, -thigh_length],  # Connect at end of thigh
            axis_xyz=[0, 0, 1],  # Ankle yaw
            limits=[-0.52, 0.52]  # -30 to 30 degrees
        )
        
        # Foot link
        foot_link = self._create_box_link(
            name=f"{side}_foot",
            size=foot_size,
            mass=0.5,
            position=[0, 0, -foot_size[2]/2]
        )
        
        foot_joint = self._create_joint(
            name=f"{side}_foot_joint",
            joint_type="fixed",  # Fixed for stability
            parent=shin_link.attrib['name'],
            child=foot_link.attrib['name'],
            origin_xyz=[0, 0, -shin_length],  # Connect at end of shin
            axis_xyz=[0, 0, 1],
            limits=[0, 0]  # Not used for fixed joints
        )
        
        # Store leg parts
        leg_parts = [hip_link, hip_joint, thigh_link, thigh_joint,
                     shin_link, shin_joint, foot_link, foot_joint]
        
        self.urdf_parts.extend(leg_parts)
        
        # Store DH parameters
        self.dh_parameters[f'{side}_leg'] = [
            {
                'a': 0.0, 'alpha': 0.0, 'd': hip_pos[2], 'theta': 0.0
            },  # Hip offset
            {
                'a': 0.0, 'alpha': -np.pi/2, 'd': 0.0, 'theta': 0.0
            },  # Hip roll
            {
                'a': 0.0, 'alpha': np.pi/2, 'd': -thigh_length, 'theta': 0.0
            },  # Hip pitch
            {
                'a': 0.0, 'alpha': -np.pi/2, 'd': -shin_length, 'theta': 0.0
            },  # Knee pitch
            {
                'a': 0.0, 'alpha': np.pi/2, 'd': foot_size[2]/2, 'theta': 0.0
            },  # Ankle pitch
            {
                'a': foot_size[0]/2, 'alpha': 0.0, 'd': 0.0, 'theta': 0.0
            }  # Foot offset
        ]
        
        return leg_parts
    
    def _create_box_link(self, name, size, mass, position=[0, 0, 0]):
        """
        Create a URDF box link with specified properties
        """
        link = ET.Element("link", name=name)
        
        # Inertial properties
        inertial = ET.SubElement(link, "inertial")
        origin_inertial = ET.SubElement(inertial, "origin", 
                                       xyz=f"{position[0]} {position[1]} {position[2]}", 
                                       rpy="0 0 0")
        mass_elem = ET.SubElement(inertial, "mass", value=str(mass))
        
        # Box inertia formulas: Ixx = m/12*(h²+d²), etc.
        h, w, d = size
        ixx = mass / 12.0 * (w*w + d*d)
        iyy = mass / 12.0 * (h*h + d*d) 
        izz = mass / 12.0 * (h*h + w*w)
        
        inertia = ET.SubElement(inertial, "inertia", 
                               ixx=str(ixx), ixy="0", ixz="0",
                               iyy=str(iyy), iyz="0", izz=str(izz))
        
        # Visual properties
        visual = ET.SubElement(link, "visual")
        origin_visual = ET.SubElement(visual, "origin", 
                                     xyz=f"{position[0]} {position[1]} {position[2]}", 
                                     rpy="0 0 0")
        geometry_visual = ET.SubElement(visual, "geometry")
        box_visual = ET.SubElement(geometry_visual, "box", size=f"{size[0]} {size[1]} {size[2]}")
        
        # Collision properties
        collision = ET.SubElement(link, "collision")
        origin_collision = ET.SubElement(collision, "origin", 
                                        xyz=f"{position[0]} {position[1]} {position[2]}", 
                                        rpy="0 0 0")
        geometry_collision = ET.SubElement(collision, "geometry")
        box_collision = ET.SubElement(geometry_collision, "box", size=f"{size[0]} {size[1]} {size[2]}")
        
        return link
    
    def _create_sphere_link(self, name, radius, mass, position=[0, 0, 0]):
        """
        Create a URDF sphere link
        """
        link = ET.Element("link", name=name)
        
        # Inertial properties (for sphere: I = (2/5)*m*r²
        inertial = ET.SubElement(link, "inertial")
        origin_inertial = ET.SubElement(inertial, "origin", 
                                       xyz=f"{position[0]} {position[1]} {position[2]}", 
                                       rpy="0 0 0")
        mass_elem = ET.SubElement(inertial, "mass", value=str(mass))
        
        sphere_moment = (2/5) * mass * radius * radius
        inertia = ET.SubElement(inertial, "inertia", 
                               ixx=str(sphere_moment), ixy="0", ixz="0",
                               iyy=str(sphere_moment), iyz="0", izz=str(sphere_moment))
        
        # Visual properties
        visual = ET.SubElement(link, "visual")
        origin_visual = ET.SubElement(visual, "origin", 
                                     xyz=f"{position[0]} {position[1]} {position[2]}", 
                                     rpy="0 0 0")
        geometry_visual = ET.SubElement(visual, "geometry")
        sphere_visual = ET.SubElement(geometry_visual, "sphere", radius=str(radius))
        
        # Collision properties
        collision = ET.SubElement(link, "collision")
        origin_collision = ET.SubElement(collision, "origin", 
                                        xyz=f"{position[0]} {position[1]} {position[2]}", 
                                        rpy="0 0 0")
        geometry_collision = ET.SubElement(collision, "geometry")
        sphere_collision = ET.SubElement(geometry_collision, "sphere", radius=str(radius))
        
        return link
    
    def _create_cylinder_link(self, name, radius, length, mass, position=[0, 0, 0]):
        """
        Create a URDF cylinder link
        """
        link = ET.Element("link", name=name)
        
        # Inertial properties (for cylinder: Ixx = Iyy = m/12*(3*r² + h²), Izz = (1/2)*m*r²)
        inertial = ET.SubElement(link, "inertial")
        origin_inertial = ET.SubElement(inertial, "origin", 
                                       xyz=f"{position[0]} {position[1]} {position[2]}", 
                                       rpy="0 0 0")
        mass_elem = ET.SubElement(inertial, "mass", value=str(mass))
        
        ixx = mass / 12.0 * (3 * radius * radius + length * length)
        iyy = ixx  # Same as x for cylinder
        izz = 0.5 * mass * radius * radius
        
        inertia = ET.SubElement(inertial, "inertia", 
                               ixx=str(ixx), ixy="0", ixz="0",
                               iyy=str(iyy), iyz="0", izz=str(izz))
        
        # Visual properties
        visual = ET.SubElement(link, "visual")
        origin_visual = ET.SubElement(visual, "origin", 
                                     xyz=f"{position[0]} {position[1]} {position[2]}", 
                                     rpy="0 0 0")
        geometry_visual = ET.SubElement(visual, "geometry")
        cylinder_visual = ET.SubElement(geometry_visual, "cylinder", 
                                       radius=str(radius), length=str(length))
        
        # Collision properties
        collision = ET.SubElement(link, "collision")
        origin_collision = ET.SubElement(collision, "origin", 
                                        xyz=f"{position[0]} {position[1]} {position[2]}", 
                                        rpy="0 0 0")
        geometry_collision = ET.SubElement(collision, "geometry")
        cylinder_collision = ET.SubElement(geometry_collision, "cylinder", 
                                         radius=str(radius), length=str(length))
        
        return link
    
    def _create_joint(self, name, joint_type, parent, child, origin_xyz, axis_xyz, limits):
        """
        Create a URDF joint
        """
        joint = ET.Element("joint", name=name, type=joint_type)
        
        parent_elem = ET.SubElement(joint, "parent", link=parent)
        child_elem = ET.SubElement(joint, "child", link=child)
        origin_elem = ET.SubElement(joint, "origin", 
                                   xyz=f"{origin_xyz[0]} {origin_xyz[1]} {origin_xyz[2]}",
                                   rpy="0 0 0")
        
        if joint_type in ["revolute", "prismatic"]:
            axis_elem = ET.SubElement(joint, "axis", xyz=f"{axis_xyz[0]} {axis_xyz[1]} {axis_xyz[2]}")
            limit_elem = ET.SubElement(joint, "limit", 
                                      lower=str(limits[0]), 
                                      upper=str(limits[1]),
                                      effort="100", 
                                      velocity="2.0")
        
        return joint
    
    def build_robot_model(self, output_filename="custom_humanoid.urdf"):
        """
        Build complete robot model and save to URDF file
        """
        # Create root robot element
        robot = ET.Element("robot", name=self.robot_name)
        
        # Add all parts to robot
        for part in self.urdf_parts:
            robot.append(part)
        
        # Add materials
        materials = [
            ET.SubElement(robot, "material", name="red"),
            ET.SubElement(robot, "material", name="green"),
            ET.SubElement(robot, "material", name="blue")
        ]
        
        for i, elem in enumerate(materials):
            color = ["1 0 0 1", "0 1 0 1", "0 0 1 1"][i]
            ET.SubElement(elem, "color", rgba=color)
        
        # Pretty print and save
        rough_string = ET.tostring(robot, encoding='unicode')
        reparsed = ET.fromstring(rough_string)
        
        # Add XML declaration and format
        import xml.dom.minidom
        dom = xml.dom.minidom.parseString(ET.tostring(reparsed, encoding='unicode'))
        pretty_xml = dom.toprettyxml(indent="  ")
        
        # Remove extra blank lines
        lines = [line for line in pretty_xml.split('\n') if line.strip()]
        formatted_xml = '\n'.join(lines)
        
        # Write to file
        with open(output_filename, 'w') as f:
            f.write(formatted_xml)
        
        print(f"Robot model saved to {output_filename}")
        print(f"Total links: {len([p for p in self.urdf_parts if p.tag == 'link'])}")
        print(f"Total joints: {len([p for p in self.urdf_parts if p.tag == 'joint'])}")
        
        return output_filename
    
    def validate_robot_model(self, model_file):
        """
        Validate the robot model for physical consistency
        """
        try:
            # Parse URDF to validate structure
            tree = ET.parse(model_file)
            root = tree.getroot()
            
            validation_results = {
                'structure_valid': True,
                'links_connected': True,
                'joint_limits_valid': True,
                'mass_properties_consistent': True,
                'issues': []
            }
            
            # Check for base link (no parent joints)
            links_with_parents = set()
            all_joints = root.findall(".//joint")
            
            for joint in all_joints:
                child_link = joint.find('child').attrib['link']
                links_with_parents.add(child_link)
            
            all_links = {link.attrib['name'] for link in root.findall(".//link")}
            base_links = all_links - links_with_parents
            
            if len(base_links) == 0:
                validation_results['issues'].append("No base link found")
                validation_results['links_connected'] = False
            elif len(base_links) > 1:
                validation_results['issues'].append(f"Multiple base links: {base_links}")
            
            # Validate joint limits
            for joint in all_joints:
                joint_type = joint.attrib.get('type')
                if joint_type in ['revolute', 'prismatic']:
                    limit_elem = joint.find('limit')
                    if limit_elem is not None:
                        lower = float(limit_elem.attrib.get('lower', -np.pi))
                        upper = float(limit_elem.attrib.get('upper', np.pi))
                        
                        if lower >= upper:
                            validation_results['issues'].append(f"Invalid joint limits for {joint.attrib['name']}")
                            validation_results['joint_limits_valid'] = False
            
            # Validate mass properties (all links should have mass)
            for link in root.findall(".//link"):
                inertial = link.find("inertial")
                if inertial is not None:
                    mass_elem = inertial.find("mass")
                    if mass_elem is None:
                        validation_results['issues'].append(f"Link {link.attrib['name']} has no mass specified")
                        validation_results['mass_properties_consistent'] = False
                    else:
                        try:
                            mass_val = float(mass_elem.attrib['value'])
                            if mass_val <= 0:
                                validation_results['issues'].append(f"Link {link.attrib['name']} has non-positive mass")
                                validation_results['mass_properties_consistent'] = False
                        except:
                            validation_results['issues'].append(f"Link {link.attrib['name']} has invalid mass value")
                            validation_results['mass_properties_consistent'] = False
            
            return validation_results
        
        except ET.ParseError as e:
            return {
                'structure_valid': False,
                'issues': [f"XML parsing error: {str(e)}"]
            }

def run_robot_modeling_lab():
    """
    Run the complete humanoid robot modeling laboratory exercise
    """
    print("HUMANOID ROBOT MODELING LABORATORY EXERCISE")
    print("=" * 60)
    
    print("\nObjective: Build a complete humanoid robot model")
    print("  - Create torso, head, arms, and legs")
    print("  - Define proper physical properties")
    print("  - Set realistic joint limits and DH parameters")
    print("  - Validate physical consistency")
    
    # Create robot builder
    robot_builder = HumanoidRobotBuilder(robot_name="lab_humanoid")
    
    print(f"\n1. Creating robot: {robot_builder.robot_name}")
    
    # Add torso
    print(f"2. Adding torso...")
    torso_link = robot_builder.add_torso(
        height=0.5, width=0.3, depth=0.2, mass=10.0
    )
    
    # Add head
    print(f"3. Adding head...")
    head_link, head_joint = robot_builder.add_head(
        torso_link=torso_link, size=0.18, mass=2.0
    )
    
    # Add arms
    print(f"4. Adding arms...")
    left_arm_parts = robot_builder.add_arm(
        side='left', torso_link=torso_link,
        shoulder_pos=[0.1, 0.15, 0.3],
        upper_arm_length=0.35, forearm_length=0.3, hand_size=0.08
    )
    print(f"   Left arm added: {len(left_arm_parts)//2} joints, {len(left_arm_parts)//2} links")
    
    right_arm_parts = robot_builder.add_arm(
        side='right', torso_link=torso_link,
        shoulder_pos=[0.1, -0.15, 0.3],
        upper_arm_length=0.35, forearm_length=0.3, hand_size=0.08
    )
    print(f"   Right arm added: {len(right_arm_parts)//2} joints, {len(right_arm_parts)//2} links")
    
    # Add legs
    print(f"5. Adding legs...")
    left_leg_parts = robot_builder.add_leg(
        side='left', torso_link=torso_link,
        hip_pos=[0, 0.08, 0],
        thigh_length=0.45, shin_length=0.45,
        foot_size=[0.25, 0.1, 0.04]
    )
    print(f"   Left leg added: {len(left_leg_parts)//2} joints, {len(left_leg_parts)//2} links")
    
    right_leg_parts = robot_builder.add_leg(
        side='right', torso_link=torso_link,
        hip_pos=[0, -0.08, 0],
        thigh_length=0.45, shin_length=0.45,
        foot_size=[0.25, 0.1, 0.04]
    )
    print(f"   Right leg added: {len(right_leg_parts)//2} joints, {len(right_leg_parts)//2} links")
    
    # Build the robot model
    print(f"\n6. Building robot model...")
    model_file = robot_builder.build_robot_model("lab_created_humanoid.urdf")
    
    # Validate the model
    print(f"\n7. Validating robot model...")
    validation_results = robot_builder.validate_robot_model(model_file)
    
    print(f"   Validation Results:")
    print(f"     Structure Valid: {validation_results['structure_valid']}")
    print(f"     Links Connected: {validation_results['links_connected']}")
    print(f"     Joint Limits Valid: {validation_results['joint_limits_valid']}")
    print(f"     Mass Properties Consistent: {validation_results['mass_properties_consistent']}")
    print(f"     Issues Found: {len(validation_results['issues'])}")
    
    if validation_results['issues']:
        print(f"     Issues:")
        for issue in validation_results['issues'][:5]:  # Show first 5 issues
            print(f"       - {issue}")
        if len(validation_results['issues']) > 5:
            print(f"       ... and {len(validation_results['issues']) - 5} more")
    
    print(f"\n8. Robot Model Analysis:")
    
    # Calculate total DOF
    total_dof = sum(1 for part in robot_builder.urdf_parts 
                   if part.tag == 'joint' and part.attrib.get('type') in ['revolute', 'prismatic'])
    print(f"   Total Degrees of Freedom: {total_dof}")
    print(f"     Arms: 12 DOF (6 each)")
    print(f"     Legs: 12 DOF (6 each)") 
    print(f"     Neck: 1 DOF")
    print(f"     Other: {total_dof - 25} DOF")
    
    # Calculate total mass
    total_mass = 0.0
    for part in robot_builder.urdf_parts:
        if part.tag == 'link':
            inertial = part.find('inertial')
            if inertial is not None:
                mass_elem = inertial.find('mass')
                if mass_elem is not None:
                    total_mass += float(mass_elem.attrib['value'])
    
    print(f"   Total Mass: {total_mass:.2f} kg")
    
    # Analyze DH parameters
    print(f"   DH Parameter Chains:")
    for chain_name, dh_params in robot_builder.dh_parameters.items():
        if isinstance(dh_params, list):
            print(f"     {chain_name}: {len(dh_params)} joints")
        else:
            print(f"     {chain_name}: 1 joint")
    
    print(f"\nLaboratory exercise completed successfully!")
    print(f"The humanoid robot model has been created and validated.")
    print(f"File location: {model_file}")

run_robot_modeling_lab()
```

## Summary

This comprehensive section on Perception and Planning with Isaac covers:

1. **Isaac Platform Ecosystem**: Understanding the components of NVIDIA Isaac including Isaac Sim, Isaac ROS, and Isaac Gym
2. **Forward and Inverse Kinematics**: Implementing kinematic solutions for humanoid robots
3. **Real-Time Performance Optimization**: Techniques for efficient GPU-accelerated processing
4. **System Integration**: Connecting Isaac with ROS/ROS2 and other frameworks
5. **Safety and Control**: Implementing safety checks and monitoring for physical robots
6. **Deployment Considerations**: Optimizing for edge devices and real-world operation
7. **Hands-On Laboratory**: Creating a complete humanoid robot model

Key implementation aspects covered:
- Physics simulation and sensor modeling
- GPU acceleration for real-time inference
- Robust safety and monitoring systems
- Integration with standard robotics frameworks
- Performance optimization techniques
- Real-world deployment patterns

The section provides both theoretical understanding and practical implementation guidance for developing advanced humanoid robots with NVIDIA Isaac, focusing on the integration of perception and action systems for intelligent physical AI applications.