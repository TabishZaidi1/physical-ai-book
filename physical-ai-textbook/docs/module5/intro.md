# Module 5: Humanoid Robot Development & Kinematics

## Overview
This module focuses on humanoid robot development, covering the mechanical design aspects and kinematic principles necessary for creating bipedal robots. Students will learn about humanoid robot anatomy, joint actuation, and movement algorithms.

## Learning Objectives
By the end of this module, students will be able to:
- Understand humanoid robot design principles
- Analyze forward and inverse kinematics for humanoid robots
- Implement walking algorithms for bipedal locomotion
- Design stable balance control systems
- Evaluate humanoid robot capabilities and limitations

## Table of Contents
1. [Introduction to Humanoid Robots](#introduction-to-humanoid-robots)
2. [Humanoid Robot Design Principles](#humanoid-robot-design-principles)
3. [Forward Kinematics for Humanoid Robots](#forward-kinematics-for-humanoid-robots)
4. [Inverse Kinematics for Humanoid Robots](#inverse-kinematics-for-humanoid-robots)
5. [Bipedal Walking Algorithms](#bipedal-walking-algorithms)
6. [Balance Control Systems](#balance-control-systems)
7. [Humanoid Robot Simulation in Gazebo & Unity](#humanoid-robot-simulation-in-gazebo--unity)
8. [Hands-On Lab: Creating a Simple Humanoid Robot](#hands-on-lab-creating-a-simple-humanoid-robot)

## Introduction to Humanoid Robots

### What Makes a Robot Humanoid?

Humanoid robots are designed to resemble the human form, both in structure and, ideally, in motion. The term "humanoid" comes from the Latin "homo" (human) and "-oid" (resembling), literally meaning "human-like." 

### Key Characteristics of Humanoid Robots 

```
Humanoid Robot Characteristics:
├── Bipedal Locomotion (Walks on two legs)
├── Upper Body Manipulation (Arms with hands/similar end-effectors)
├── Human-Sized Scale (Generally similar to human dimensions)
├── Bi-Pelvic Structure (Two legs from a central torso)
├── Head with Sensory Systems (Cameras, microphones, etc.)
└── Anthropomorphic Joint Configuration (Joints similar to human joints)
```

### Degrees of Freedom in Humanoid Robots

Humanoid robots typically have 20-50+ degrees of freedom (DOF) to replicate human-like movement:

- **Head**: 2-3 DOF (pitch/yaw/roll)
- **Arms**: 6-7 DOF each (shoulder, elbow, wrist)
- **Hands**: 4-20 DOF depending on complexity
- **Torso**: 1-3 DOF
- **Legs**: 6+ DOF each (hip, knee, ankle)

This distribution mimics human biomechanics, allowing for complex movements while maintaining structural similarity to human form.

### Applications of Humanoid Robots

Humanoid robots serve various purposes across different domains:

1. **Service Robotics**: Customer assistance, elderly care, domestic helpers
2. **Research Platforms**: Studying human locomotion, cognition, and interaction
3. **Disaster Response**: Navigating environments designed for humans
4. **Entertainment**: Theme parks, performances, and interactive experiences
5. **Education**: Teaching robotics, programming, and AI concepts

## Humanoid Robot Design Principles

### Mechanical Design Principles

Humanoid robot design must address several fundamental mechanical engineering challenges:

```python
class HumanoidMechanicalDesign:
    """
    Class representing the mechanical design principles for humanoid robots
    """
    def __init__(self, robot_name):
        self.name = robot_name
        self.links = []          # Physical segments (torso, limbs)
        self.joints = []         # Joint connections with DOF
        self.actuators = []      # Motors/servos driving each joint
        self.sensors = []        # Feedback mechanisms
        self.materials = []      # Structural materials
        
    def calculate_stability(self):
        """
        Calculate the robot's stability based on design parameters
        """
        mass_distribution = self._calculate_mass_distribution()
        center_of_gravity = self._calculate_center_of_gravity()
        support_polygon = self._calculate_support_polygon()
        
        # Stability margin calculation
        stability_margin = self._calculate_stability_margin(
            center_of_gravity, 
            support_polygon
        )
        
        return stability_margin
    
    def calculate_payload_capacity(self):
        """
        Determine the maximum payload the robot can carry while maintaining stability
        """
        # Payload capacity depends on:
        # - Base joint torque ratings
        # - Center of gravity shifts during manipulation
        # - Actuator power requirements
        # - Structural integrity constraints
        
        # Implementation would calculate maximum safe payload
        return 5.0  # Example: 5kg payload capacity

class JointDesign:
    """
    Represents a joint in a humanoid robot with specific design considerations
    """
    def __init__(self, joint_type, actuator_type, range_of_motion):
        self.joint_type = joint_type  # revolute, prismatic, spherical, etc.
        self.actuator_type = actuator_type  # servo, stepper, hydraulic, etc.
        self.range_of_motion = range_of_motion  # in radians
        self.torque_rating = None
        self.max_velocity = None
        self.backlash = None
        self.gear_ratio = None
        self.power_consumption = None
        self.thermal_management = None
        self.fail_safe_mechanism = None
    
    def select_actuator(self, required_torque, required_speed):
        """
        Select appropriate actuator based on requirements
        """
        # Criteria for actuator selection:
        # - Torque rating (with safety margin)
        # - Speed requirements
        # - Power consumption limits
        # - Weight constraints
        # - Environmental protection
        # - Cost considerations
        
        if required_torque * 1.5 > self.torque_rating:
            return "Higher torque actuator required"
        
        return "Actuator selection verified"
    
    def design_gearing_system(self):
        """
        Design gearing system to meet performance requirements
        """
        # Gearing considerations:
        # - Torque multiplication
        # - Speed reduction
        # - Backlash minimization
        # - Efficiency optimization
        # - Compact packaging
        
        optimal_gear_ratio = self._calculate_optimal_ratio()
        return optimal_gear_ratio
```

### Biomimetic Design Considerations

Humanoid robots often employ biomimetic principles to achieve human-like movement:

1. **Musculoskeletal Simulation**: Using cable-driven systems or series elastic actuators to mimic muscle behavior
2. **Joint Configuration**: Arranging joints to match human kinematic chains
3. **Compliance**: Implementing variable stiffness to handle impacts gracefully
4. **Weight Distribution**: Balancing robot weight similarly to human proportions

### Design Trade-offs

Humanoid design involves several important trade-offs:

| Factor | Human-like | Practical | Trade-off Resolution |
|--------|------------|-----------|---------------------|
| Speed | Faster | Slower | Optimize for task-specific speeds |
| Agility | Higher | Lower | Implement adaptive control systems |
| Power Consumption | Higher | Lower | Energy-efficient actuator design |
| Payload Capacity | Lower | Higher | Optimize structure for intended use |
| Cost | Higher | Lower | Balance performance with budget constraints |

## Forward Kinematics for Humanoid Robots

Forward kinematics calculates the end-effector position and orientation from known joint angles. For humanoid robots, this involves solving multiple kinematic chains simultaneously.

### Mathematical Foundation

The pose (position and orientation) of any link in a robotic chain can be calculated using transformation matrices. For a humanoid arm, each joint contributes a transformation:

```
T_total = T_base * T_shoulder * T_elbow * T_wrist
```

Where each T is a 4x4 transformation matrix derived from the Denavit-Hartenberg (DH) parameters.

### Denavit-Hartenberg Convention

The DH convention provides a standardized way to define coordinate frames for robotic linkages:

```python
import numpy as np

def dh_transform(a, alpha, d, theta):
    """
    Calculate DH transformation matrix
    a: link length (along x-axis)
    alpha: link twist (about x-axis)
    d: link offset (along z-axis)
    theta: joint angle (about z-axis)
    """
    cos_th = np.cos(theta)
    sin_th = np.sin(theta)
    cos_al = np.cos(alpha)
    sin_al = np.sin(alpha)
    
    T = np.array([
        [cos_th, -sin_th * cos_al, sin_th * sin_al, a * cos_th],
        [sin_th, cos_th * cos_al, -cos_th * sin_al, a * sin_th],
        [0, sin_al, cos_al, d],
        [0, 0, 0, 1]
    ])
    
    return T

def calculate_arm_fk(joint_angles, dh_params):
    """
    Calculate forward kinematics for a humanoid arm
    joint_angles: list of joint angles [shoulder_yaw, shoulder_pitch, elbow_pitch, wrist_yaw, wrist_pitch]
    dh_params: list of DH parameters for each joint
    """
    T_total = np.eye(4)  # Identity matrix as starting point
    
    for i, (theta, dh) in enumerate(zip(joint_angles, dh_params)):
        # Extract DH parameters for current joint
        a, alpha, d = dh['a'], dh['alpha'], dh['d']
        
        # Calculate transformation for this joint
        T_joint = dh_transform(a, alpha, d, theta)
        
        # Accumulate transformations
        T_total = T_total @ T_joint
    
    return T_total
```

### Humanoid Leg Forward Kinematics

For legged locomotion, forward kinematics is crucial for calculating foot positions:

```python
class HumanoidLeg:
    """
    Represents a humanoid leg with forward kinematics capabilities
    """
    def __init__(self, side='left'):  # 'left' or 'right'
        self.side = side
        self.joint_names = ['hip_yaw', 'hip_roll', 'hip_pitch', 'knee_pitch', 'ankle_pitch', 'ankle_roll']
        
        # Typical humanoid leg DH parameters (in meters and radians)
        self.dh_params = [
            {'a': 0.0, 'alpha': 0.0, 'd': 0.0, 'theta_offset': 0.0},      # hip_yaw
            {'a': 0.0, 'alpha': -np.pi/2, 'd': 0.0, 'theta_offset': 0.0}, # hip_roll
            {'a': 0.0, 'alpha': np.pi/2, 'd': -0.15, 'theta_offset': 0.0}, # hip_pitch
            {'a': 0.0, 'alpha': -np.pi/2, 'd': -0.4, 'theta_offset': 0.0}, # knee_pitch
            {'a': 0.0, 'alpha': np.pi/2, 'd': -0.4, 'theta_offset': 0.0},  # ankle_pitch
            {'a': 0.0, 'alpha': 0.0, 'd': 0.05, 'theta_offset': 0.0}      # ankle_roll
        ]
    
    def calculate_foot_pose(self, joint_angles):
        """
        Calculate foot pose given joint angles
        joint_angles: list of 6 joint angles for the leg
        returns: 4x4 transformation matrix representing foot pose
        """
        T_total = np.eye(4)  # Start with identity
        
        # Apply each joint transformation
        for i, (theta, dh) in enumerate(zip(joint_angles, self.dh_params)):
            # Calculate current joint angle with offset
            joint_angle = theta + dh['theta_offset']
            
            # Calculate DH transformation
            T_joint = dh_transform(dh['a'], dh['alpha'], dh['d'], joint_angle)
            
            # Accumulate transformation
            T_total = T_total @ T_joint
        
        return T_total

def calculate_humanoid_pose(joint_angles_dict):
    """
    Calculate complete humanoid robot pose
    joint_angles_dict: dictionary with joint names as keys and angles as values
    returns: dictionary with end-effector poses
    """
    results = {}
    
    # Calculate poses for both arms
    left_arm_joints = [joint_angles_dict.get('left_' + name, 0.0) for name in ['shoulder_yaw', 'shoulder_pitch', 'elbow_pitch', 'wrist_yaw', 'wrist_pitch', 'wrist_roll']]
    left_arm_pose = calculate_arm_fk(left_arm_joints, get_left_arm_dh_params())
    results['left_hand'] = left_arm_pose
    
    right_arm_joints = [joint_angles_dict.get('right_' + name, 0.0) for name in ['shoulder_yaw', 'shoulder_pitch', 'elbow_pitch', 'wrist_yaw', 'wrist_pitch', 'wrist_roll']]
    right_arm_pose = calculate_arm_fk(right_arm_joints, get_right_arm_dh_params())
    results['right_hand'] = right_arm_pose
    
    # Calculate poses for both legs
    left_leg = HumanoidLeg('left')
    left_leg_joints = [joint_angles_dict.get('left_' + name, 0.0) for name in ['hip_yaw', 'hip_roll', 'hip_pitch', 'knee_pitch', 'ankle_pitch', 'ankle_roll']]
    left_foot_pose = left_leg.calculate_foot_pose(left_leg_joints)
    results['left_foot'] = left_foot_pose
    
    right_leg = HumanoidLeg('right')
    right_leg_joints = [joint_angles_dict.get('right_' + name, 0.0) for name in ['hip_yaw', 'hip_roll', 'hip_pitch', 'knee_pitch', 'ankle_pitch', 'ankle_roll']]
    right_foot_pose = right_leg.calculate_foot_pose(right_leg_joints)
    results['right_foot'] = right_foot_pose
    
    return results

def get_left_arm_dh_params():
    """Return DH parameters for left arm (typical humanoid configuration)"""
    return [
        {'a': 0.0, 'alpha': -np.pi/2, 'd': 0.0, 'theta_offset': 0.0},     # shoulder_yaw
        {'a': 0.0, 'alpha': np.pi/2, 'd': 0.0, 'theta_offset': 0.0},      # shoulder_pitch
        {'a': 0.15, 'alpha': 0.0, 'd': 0.0, 'theta_offset': 0.0},         # shoulder_roll
        {'a': 0.0, 'alpha': -np.pi/2, 'd': 0.0, 'theta_offset': 0.0},     # elbow_pitch
        {'a': 0.35, 'alpha': 0.0, 'd': 0.0, 'theta_offset': 0.0},         # elbow_roll
        {'a': 0.0, 'alpha': -np.pi/2, 'd': 0.0, 'theta_offset': 0.0},     # wrist_pitch
        {'a': 0.07, 'alpha': 0.0, 'd': 0.0, 'theta_offset': 0.0}          # wrist_yaw
    ]

def get_right_arm_dh_params():
    """Return DH parameters for right arm (typically mirrors left arm)"""
    # Right arm DH parameters are typically the same as left for humanoid symmetry
    return get_left_arm_dh_params()
```

## Inverse Kinematics for Humanoid Robots

Inverse kinematics (IK) determines the joint angles required to achieve a specific end-effector position and orientation. For humanoid robots, this is crucial for tasks like reaching, walking, and manipulation.

### Mathematical Approach

The general inverse kinematics problem can be formulated as:

Given: T_desired = desired end-effector pose
Find: θ₁, θ₂, ..., θₙ = joint angles that achieve T_desired

For redundant systems (which humanoid robots typically are), there are multiple solutions. Optimization techniques select the most appropriate solution based on criteria like:

- Minimum joint displacement from current configuration
- Avoidance of joint limits
- Energy efficiency
- Task-specific priorities

### Analytical vs. Numerical IK Solutions

```python
class HumanoidInverseKinematics:
    """
    Implements inverse kinematics for humanoid robots
    """
    def __init__(self):
        self.method = 'analytical'  # or 'numerical'
        self.tolerance = 1e-5
        self.max_iterations = 1000
        
    def solve_arm_ik(self, target_pose, current_angles, arm_type='left'):
        """
        Solve inverse kinematics for humanoid arm
        target_pose: 4x4 transformation matrix of desired hand pose
        current_angles: current joint configuration (for redundant systems)
        arm_type: 'left' or 'right'
        """
        if self.method == 'analytical':
            return self._analytical_arm_ik(target_pose, arm_type)
        else:
            return self._numerical_arm_ik(target_pose, current_angles)
    
    def _analytical_arm_ik(self, target_pose, arm_type):
        """
        Analytical solution for 7-DOF arm (shoulder-3DOF, elbow-1DOF, wrist-2DOF, hand-1DOF)
        """
        # Extract position and orientation
        target_pos = target_pose[:3, 3]
        target_rot = target_pose[:3, :3]
        
        # Calculate shoulder position (elbow position is needed for elbow angle)
        # This is a simplified example - real analytical IK is quite complex
        
        # Step 1: Calculate desired elbow position
        # This requires knowing where the elbow should be based on hand and shoulder positions
        # For a 7-DOF arm, we can choose a preferred elbow position
        shoulder_pos = self._get_shoulder_position(arm_type)
        elbow_pos = self._calculate_elbow_position(target_pos, shoulder_pos)
        
        # Step 2: Calculate joint angles from geometric relationships
        theta1, theta2, theta3 = self._calculate_shoulder_angles(shoulder_pos, elbow_pos)
        theta4 = self._calculate_elbow_angle(shoulder_pos, elbow_pos, target_pos)
        theta5, theta6, theta7 = self._calculate_wrist_angles(elbow_pos, target_pos, target_rot)
        
        return [theta1, theta2, theta3, theta4, theta5, theta6, theta7]
    
    def _numerical_arm_ik(self, target_pose, current_angles):
        """
        Numerical solution using Jacobian-based methods
        """
        # Calculate current pose
        current_pose = calculate_arm_fk(current_angles, get_left_arm_dh_params())
        
        # Calculate error
        error = self._pose_difference(target_pose, current_pose)
        
        # Iteratively reduce error using Jacobian transpose or pseudoinverse
        joint_angles = current_angles.copy()
        
        for iteration in range(self.max_iterations):
            if np.linalg.norm(error) < self.tolerance:
                break
            
            # Calculate Jacobian matrix
            J = self._calculate_jacobian(joint_angles)
            
            # Calculate joint angle adjustments
            dq = np.linalg.pinv(J) @ error  # Pseudoinverse method
            
            # Update joint angles
            joint_angles += dq
            
            # Recalculate current pose
            current_pose = calculate_arm_fk(joint_angles, get_left_arm_dh_params())
            
            # Recalculate error
            error = self._pose_difference(target_pose, current_pose)
        
        return joint_angles
    
    def _calculate_jacobian(self, joint_angles):
        """
        Calculate geometric Jacobian matrix for given joint configuration
        """
        # For a 6-DOF manipulator:
        # J = [Jv; Jw] where Jv relates joint velocities to linear velocity
        # and Jw relates joint velocities to angular velocity
        
        # Get link transforms up to each joint
        transforms = self._get_link_transforms(joint_angles)
        
        # Get end-effector position
        end_effector_pos = transforms[-1][:3, 3]
        
        # Initialize Jacobian
        J = np.zeros((6, len(joint_angles)))
        
        for i, T in enumerate(transforms):
            # Z-axis of joint frame (rotation axis)
            z_i = T[:3, 2]  # Third column of rotation matrix
            
            # Position of joint i relative to end-effector
            p_i = T[:3, 3]
            r_ie = end_effector_pos - p_i  # Vector from joint i to end-effector
            
            # Linear velocity component: Jv_i = z_i × r_ie
            J[:3, i] = np.cross(z_i, r_ie)
            
            # Angular velocity component: Jw_i = z_i
            J[3:, i] = z_i
        
        return J
    
    def _pose_difference(self, pose1, pose2):
        """
        Calculate pose difference vector [dx, dy, dz, rx, ry, rz]
        """
        # Position difference
        pos_diff = pose1[:3, 3] - pose2[:3, 3]
        
        # Rotation difference (using matrix logarithm or angle-axis representation)
        R_diff = pose1[:3, :3] @ pose2[:3, :3].T
        rot_diff = self._rotation_matrix_to_axis_angle(R_diff)
        
        # Combine position and rotation differences
        return np.concatenate([pos_diff, rot_diff])
    
    def _rotation_matrix_to_axis_angle(self, R):
        """
        Convert rotation matrix to axis-angle representation
        """
        angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
        
        if angle < 1e-6:  # Near-zero rotation
            return np.zeros(3)
        
        # Calculate axis
        axis = np.array([
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1]
        ]) / (2 * np.sin(angle))
        
        return axis * angle

class HumanoidLegIK:
    """
    Inverse kinematics for humanoid leg
    """
    def __init__(self):
        self.limb_length = 0.85  # Typical human leg length (m)
        self.thigh_length = 0.4  # Length from hip to knee (m)
        self.shin_length = 0.45  # Length from knee to ankle (m)
        
    def solve_leg_ik(self, target_foot_pose, pelvis_pose):
        """
        Solve inverse kinematics for humanoid leg
        target_foot_pose: desired foot pose relative to world
        pelvis_pose: current pelvis pose (for reference)
        """
        # Transform target foot pose to hip-centered coordinate system
        hip_to_world = pelvis_pose @ self._get_pelvis_to_hip_transform()
        world_to_hip = np.linalg.inv(hip_to_world)
        
        # Foot pose in hip coordinate system
        foot_pose_hip = world_to_hip @ target_foot_pose
        
        # Extract foot position
        foot_pos = foot_pose_hip[:3, 3]
        
        # Solve for hip, knee, and ankle angles
        hip_angles = self._solve_hip_angles(foot_pos)
        knee_angle = self._solve_knee_angle(foot_pos, hip_angles)
        ankle_angles = self._solve_ankle_angles(foot_pose_hip, hip_angles, knee_angle)
        
        return {
            'hip': hip_angles,      # [yaw, roll, pitch] 
            'knee': [knee_angle],   # [pitch]
            'ankle': ankle_angles   # [pitch, roll]
        }
    
    def _solve_hip_angles(self, foot_pos):
        """
        Solve for hip joint angles using geometric approach
        """
        # Hip yaw (rotation around Z-axis)
        hip_yaw = np.arctan2(foot_pos[1], foot_pos[0])
        
        # Project foot position onto XZ plane for pitch calculation
        foot_xz_dist = np.sqrt(foot_pos[0]**2 + foot_pos[2]**2)
        
        # Hip pitch calculation (considering leg length constraints)
        # Law of cosines: c² = a² + b² - 2ab*cos(C)
        # where a, b are thigh and shin lengths, c is distance from hip to foot
        dist_hip_foot = np.linalg.norm(foot_pos)
        
        if dist_hip_foot > (self.thigh_length + self.shin_length):
            # Position unreachable - extend as much as possible
            hip_pitch = np.arctan2(foot_pos[2], np.sqrt(foot_pos[0]**2 + foot_pos[1]**2))
            hip_roll = 0
        else:
            # Solvable configuration
            # Use law of cosines to find knee angle first
            cos_knee_angle = (self.thigh_length**2 + self.shin_length**2 - dist_hip_foot**2) / (2 * self.thigh_length * self.shin_length)
            knee_angle = np.arccos(np.clip(cos_knee_angle, -1, 1))
            
            # Then calculate hip angles
            # This is a simplified approach - full solution requires more complex math
            hip_pitch = np.arctan2(foot_pos[2], np.sqrt(foot_pos[0]**2 + foot_pos[1]**2))
            hip_roll = 0  # Simplified for basic case
        
        return [hip_yaw, hip_roll, hip_pitch]
    
    def _solve_knee_angle(self, foot_pos, hip_angles):
        """
        Solve for knee joint angle
        """
        # Calculate the required knee angle to reach foot position
        # This uses inverse geometry based on the triangle formed by hip-knee-foot
        hip_pos = np.array([0, 0, 0])  # In hip coordinate system
        hip_to_foot = foot_pos - hip_pos
        
        # Project to sagittal plane for 2D knee solution
        hip_foot_distance = np.linalg.norm(hip_to_foot)
        
        # Use law of cosines to find knee angle
        numerator = self.thigh_length**2 + self.shin_length**2 - hip_foot_distance**2
        denominator = 2 * self.thigh_length * self.shin_length
        
        if abs(denominator) < 1e-10:
            return 0  # Prevent division by zero
        
        cos_knee = numerator / denominator
        cos_knee = np.clip(cos_knee, -1, 1)  # Clamp to valid range
        
        # Knee angle is actually π minus the interior angle at the knee
        interior_knee_angle = np.arccos(cos_knee)
        knee_angle = np.pi - interior_knee_angle
        
        return knee_angle
    
    def _solve_ankle_angles(self, foot_pose, hip_angles, knee_angle):
        """
        Solve for ankle joint angles
        """
        # Calculate required ankle angles to achieve desired foot orientation
        # This accounts for the orientation of the foot relative to the leg
        foot_orientation = foot_pose[:3, :3]
        
        # Calculate ankle pitch and roll based on desired foot orientation
        # In simplified approach:
        ankle_pitch = np.arctan2(-foot_orientation[2, 0], 
                                np.sqrt(foot_orientation[2, 1]**2 + foot_orientation[2, 2]**2))
        ankle_roll = np.arctan2(foot_orientation[1, 2], foot_orientation[0, 2])
        
        return [ankle_pitch, ankle_roll]
    
    def _get_pelvis_to_hip_transform(self):
        """
        Get transform from pelvis to hip joint
        """
        # Typical humanoid: hips are slightly below and behind pelvis center
        return np.array([
            [1, 0, 0, 0.0],      # x offset
            [0, 1, 0, 0.0],      # y offset  
            [0, 0, 1, -0.05],    # z offset (hips slightly below pelvis)
            [0, 0, 0, 1]
        ])

def whole_body_ik_solver(target_poses, current_configuration):
    """
    Solve inverse kinematics for entire humanoid body
    target_poses: dictionary with desired poses for end-effectors
    current_configuration: current joint configuration
    """
    ik_solver = HumanoidInverseKinematics()
    leg_ik_solver = HumanoidLegIK()
    
    result = {}
    
    # Solve for arms
    if 'left_hand' in target_poses:
        result['left_arm'] = ik_solver.solve_arm_ik(
            target_poses['left_hand'], 
            current_configuration['left_arm'], 
            'left'
        )
    
    if 'right_hand' in target_poses:
        result['right_arm'] = ik_solver.solve_arm_ik(
            target_poses['right_hand'], 
            current_configuration['right_arm'], 
            'right'
        )
    
    # Solve for legs
    if 'left_foot' in target_poses:
        result['left_leg'] = leg_ik_solver.solve_leg_ik(
            target_poses['left_foot'], 
            current_configuration['pelvis']
        )
    
    if 'right_foot' in target_poses:
        result['right_leg'] = leg_ik_solver.solve_leg_ik(
            target_poses['right_foot'], 
            current_configuration['pelvis']
        )
    
    return result
```

## Bipedal Walking Algorithms

### Fundamentals of Bipedal Locomotion

Bipedal walking involves complex balance and coordination that mimics human gait. The walking cycle consists of several phases:

```
Bipedal Walking Cycle:
├── Double Support Phase (DSP) - Both feet on ground
│   ├── Initial Double Support (IDS) - Leading leg contacts ground
│   └── Terminal Double Support (TDS) - Trailing leg lifts off
├── Single Support Phase (SSP) - One foot on ground
│   ├── Loading Response - Weight transfer begins
│   ├── Midstance - Fully supported on stance leg
│   ├── Terminal Stance - Preparation for swing
│   └── Pre-swing - Toe-off preparation
└── Swing Phase - Foot swinging through air
    ├── Initial Swing - Toe-off execution
    ├── Midswing - Limb advancement
    └── Terminal Swing - Preparation for ground contact
```

### Zero Moment Point (ZMP) Theory

The Zero Moment Point (ZMP) is a critical concept in bipedal robotics, representing the point where the net moment of the ground reaction forces is zero.

```python
import matplotlib.pyplot as plt

class ZMPLocomotion:
    """
    Implements ZMP-based walking for humanoid robots
    """
    def __init__(self, robot_height=0.8, foot_length=0.25, foot_width=0.15):
        self.robot_height = robot_height  # Height of center of mass (m)
        self.foot_length = foot_length    # Length of foot (m)
        self.foot_width = foot_width      # Width of foot (m)
        
        # ZMP stability margins (m)
        self.zmp_margin_front = 0.05
        self.zmp_margin_back = 0.05
        self.zmp_margin_side = 0.03
        
        # Walking parameters
        self.step_length = 0.30  # (m)
        self.step_width = 0.20  # Lateral distance between feet (m)
        self.step_height = 0.05  # Clearance height (m)
        self.walk_period = 1.0   # Duration of one full step (s)
        
        # COP (Center of Pressure) calculation
        self.pressure_sensors = 4  # Number of pressure sensors per foot
        
    def calculate_zmp(self, ground_reaction_force, ground_reaction_moment):
        """
        Calculate ZMP (Zero Moment Point) from ground reaction forces and moments
        ground_reaction_force: [Fx, Fy, Fz] in world coordinates
        ground_reaction_moment: [Mx, My, Mz] in world coordinates
        """
        Fx, Fy, Fz = ground_reaction_force
        Mx, My, Mz = ground_reaction_moment
        
        if abs(Fz) < 1e-6:  # Prevent division by zero
            return [0, 0]
        
        # ZMP is the point where moment around x and y axes is zero
        zmp_x = -My / Fz  # Moment around y-axis
        zmp_y = Mx / Fz   # Moment around x-axis
        
        return [zmp_x, zmp_y]
    
    def is_stable(self, zmp_position, foot_center, foot_orientation):
        """
        Check if the ZMP position indicates stable walking
        zmp_position: [x, y] ZMP coordinates in foot frame
        foot_center: [x, y, z] center of foot in world coordinates
        foot_orientation: rotation matrix from foot to world frame
        """
        # Transform ZMP to foot frame
        world_to_foot = np.linalg.inv(foot_orientation)
        zmp_local = world_to_foot[:2, :2] @ (np.array(zmp_position) - foot_center[:2])
        
        # Check stability margins
        max_x = self.foot_length / 2 - self.zmp_margin_front
        min_x = -self.foot_length / 2 + self.zmp_margin_back
        max_y = self.foot_width / 2 - self.zmp_margin_side  
        min_y = -self.foot_width / 2 + self.zmp_margin_side
        
        is_x_stable = min_x <= zmp_local[0] <= max_x
        is_y_stable = min_y <= zmp_local[1] <= max_y
        
        return is_x_stable and is_y_stable
    
    def generate_footsteps(self, start_pos, goal_pos, step_count=None):
        """
        Generate a sequence of footsteps from start to goal position
        start_pos: [x, y, theta] starting position and orientation
        goal_pos: [x, y, theta] goal position and orientation
        step_count: number of steps (if None, calculated based on distance)
        """
        start_x, start_y, start_theta = start_pos
        goal_x, goal_y, goal_theta = goal_pos
        
        # Calculate required steps based on distance (if not provided)
        if step_count is None:
            distance = np.sqrt((goal_x - start_x)**2 + (goal_y - start_y)**2)
            step_count = int(np.ceil(distance / self.step_length))
        
        # Generate step positions
        footsteps = []
        
        for i in range(step_count + 1):  # +1 to include final position
            t = i / step_count if step_count > 0 else 0
            
            # Linear interpolation of position
            x = start_x + t * (goal_x - start_x)
            y = start_y + t * (goal_y - start_y)
            theta = start_theta + t * (goal_theta - start_theta)
            
            # Alternate between left and right feet
            side = 'left' if i % 2 == 0 else 'right'
            
            # Add lateral offset for alternating feet
            if side == 'right':
                y_offset = self.step_width / 2
            else:
                y_offset = -self.step_width / 2
                
            footsteps.append({
                'position': [x, y + y_offset, 0],  # Add lateral offset
                'orientation': theta,
                'side': side,
                'step_number': i
            })
        
        return footsteps
    
    def generate_zmp_trajectory(self, footsteps):
        """
        Generate ZMP trajectory based on footsteps
        footsteps: list of footstep dictionaries
        """
        zmp_trajectory = []
        
        # For each segment of the walk (between footsteps)
        for i in range(len(footsteps) - 1):
            current_foot = footsteps[i]
            next_foot = footsteps[i + 1]
            
            # Generate ZMP path from current foot center to next foot center
            current_center = current_foot['position']
            next_center = next_foot['position']
            
            # Simple linear interpolation of ZMP between footsteps
            num_waypoints = int(self.walk_period * 100)  # 100 Hz sampling
            
            for j in range(num_waypoints):
                t = j / num_waypoints
                
                # ZMP should follow a path that ensures stability
                # In basic implementation: interpolate between foot centers
                zmp_x = (1 - t) * current_center[0] + t * next_center[0]
                zmp_y = (1 - t) * (current_center[1] if i % 2 == 0 else current_center[1]) + \
                        t * (next_center[1] if (i + 1) % 2 == 0 else next_center[1])
                
                # Add some smoothing to make ZMP trajectory more natural
                # This implements a simple pattern generator
                zmp_smoothed_x, zmp_smoothed_y = self._smooth_zmp_transition(
                    zmp_x, zmp_y, current_foot, next_foot, t
                )
                
                zmp_trajectory.append({
                    'time': i * self.walk_period + j * (self.walk_period / num_waypoints),
                    'zmp': [zmp_smoothed_x, zmp_smoothed_y],
                    'support_foot': current_foot['side'] if i % 2 == 0 else next_foot['side'],
                    'phase': 'transition' if t < 0.5 else 'approach'
                })
        
        return zmp_trajectory
    
    def _smooth_zmp_transition(self, zmp_x, zmp_y, current_foot, next_foot, t):
        """
        Apply smoothing to ZMP transition for more natural walking
        """
        # Implement a simple smoothing function that keeps ZMP within foot boundaries
        # during double support phases and allows smooth transitions
        smoothed_x, smoothed_y = zmp_x, zmp_y
        
        # Add slight curvature to make ZMP path more human-like
        # This is a simplified approximation
        if t < 0.5:
            curve_factor = 0.02 * np.sin(np.pi * t)
        else:
            curve_factor = 0.02 * np.sin(np.pi * (1 - t))
        
        smoothed_x += curve_factor * (next_foot['position'][0] - current_foot['position'][0])
        smoothed_y += curve_factor * (next_foot['position'][1] - current_foot['position'][1])
        
        return smoothed_x, smoothed_y

class WalkingPatternGenerator:
    """
    Generates walking patterns using various approaches
    """
    def __init__(self, zmp_locomotion):
        self.zmp_locomotion = zmp_locomotion
        
    def generate_com_trajectory(self, zmp_trajectory):
        """
        Generate Center of Mass trajectory from ZMP trajectory
        Uses inverted pendulum model: CoM moves to maintain ZMP within support polygon
        """
        com_trajectory = []
        
        for zmp_point in zmp_trajectory:
            zmp_x, zmp_y = zmp_point['zmp']
            
            # Simple inverted pendulum model
            # CoM.x = ZMP.x + (CoM.height / omega^2) * CoM.acc.x
            # For steady-state walking: CoM follows ZMP with phase shift
            
            # Calculate CoM position based on ZMP and robot height
            com_x = zmp_x + self._calculate_com_offset()  # Add small offset for stability
            com_y = zmp_y + self._calculate_com_lateral_offset()
            com_z = self.zmp_locomotion.robot_height  # Keep CoM at constant height
            
            com_trajectory.append({
                'time': zmp_point['time'],
                'com_position': [com_x, com_y, com_z],
                'support_foot': zmp_point['support_foot']
            })
        
        return com_trajectory
    
    def _calculate_com_offset(self):
        """
        Calculate forward-backward CoM offset for walking stability
        """
        # Small forward offset to maintain forward momentum
        return 0.01  # 1 cm forward offset
    
    def _calculate_com_lateral_offset(self):
        """
        Calculate lateral CoM offset based on support foot
        """
        # CoM should be slightly shifted toward support foot
        return 0.0  # Simplified - would depend on support foot position
    
    def generate_swing_trajectory(self, start_foot, end_foot, time_duration):
        """
        Generate swing foot trajectory for stepping motion
        """
        # Use 5th order polynomial for smooth trajectory
        # This ensures smooth start and stop with 0 velocity and acceleration
        t_array = np.linspace(0, time_duration, int(time_duration * 100))  # 100 Hz
        
        swing_trajectory = []
        
        # Polynomial coefficients for 5th order smooth trajectory
        # q(t) = a₀ + a₁*t + a₂*t² + a₃*t³ + a₄*t⁴ + a₅*t⁵
        # with constraints: q(0)=start, q(T)=end, q'(0)=q'(T)=q''(0)=q''(T)=0
        
        start_pos = np.array(start_foot['position'])
        end_pos = np.array(end_foot['position'])
        
        # Calculate coefficients for x, y, z separately
        for dim in range(3):
            coeffs = self._calculate_5th_order_coeffs(
                start_pos[dim], end_pos[dim], 
                0, 0,  # zero velocity at start/end
                0, 0,  # zero acceleration at start/end
                time_duration
            )
            
            for i, t in enumerate(t_array):
                if dim == 0:  # x position
                    if len(swing_trajectory) <= i:
                        swing_trajectory.append({'time': t, 'position': [0, 0, 0]})
                    swing_trajectory[i]['position'][0] = np.polyval(coeffs, t)
                elif dim == 1:  # y position
                    swing_trajectory[i]['position'][1] = np.polyval(coeffs, t)
                else:  # z position (add step height)
                    base_z = np.polyval(coeffs, t)
                    # Add arc for step clearance
                    if t < time_duration / 2:
                        # Rising arc
                        z_offset = self.zmp_locomotion.step_height * np.sin(np.pi * t / time_duration)**2
                    else:
                        # Falling arc
                        z_offset = self.zmp_locomotion.step_height * np.sin(np.pi * (1 - t/time_duration))**2
                    swing_trajectory[i]['position'][2] = base_z + z_offset
        
        return swing_trajectory
    
    def _calculate_5th_order_coeffs(self, q0, qf, qd0, qdf, qdd0, qddf, T):
        """
        Calculate 5th order polynomial coefficients with boundary conditions
        """
        # Boundary conditions:
        # q(0) = q0, q(T) = qf
        # q'(0) = qd0, q'(T) = qdf  
        # q''(0) = qdd0, q''(T) = qddf
        
        A = np.array([
            [1, 0, 0, 0, 0, 0],
            [1, T, T**2, T**3, T**4, T**5],
            [0, 1, 0, 0, 0, 0],
            [0, 1, 2*T, 3*T**2, 4*T**3, 5*T**4],
            [0, 0, 2, 0, 0, 0],
            [0, 0, 2, 6*T, 12*T**2, 20*T**3]
        ])
        
        b = np.array([q0, qf, qd0, qdf, qdd0, qddf])
        
        coeffs = np.linalg.solve(A, b)
        # Return in order [a5, a4, a3, a2, a1, a0] for np.polyval
        return coeffs[::-1]

def simulate_walking_cycle(footsteps):
    """
    Simulate a complete walking cycle based on generated footsteps
    """
    zmp_locomotion = ZMPLocomotion()
    pattern_gen = WalkingPatternGenerator(zmp_locomotion)
    
    # Generate ZMP trajectory
    zmp_traj = zmp_locomotion.generate_zmp_trajectory(footsteps)
    
    # Generate CoM trajectory
    com_traj = pattern_gen.generate_com_trajectory(zmp_traj)
    
    # For swing foot trajectories
    swing_trajectories = []
    for i in range(len(footsteps) - 1):
        swing_traj = pattern_gen.generate_swing_trajectory(
            footsteps[i], footsteps[i+1], 
            time_duration=zmp_locomotion.walk_period/2
        )
        swing_trajectories.append(swing_traj)
    
    return {
        'zmp_trajectory': zmp_traj,
        'com_trajectory': com_traj,
        'swing_trajectories': swing_trajectories,
        'footsteps': footsteps
    }

def visualize_walking_trajectory(walk_data):
    """
    Visualize the walking trajectory (simplified visualization)
    """
    # Extract data
    zmp_data = [(point['time'], point['zmp'][0], point['zmp'][1]) for point in walk_data['zmp_trajectory']]
    com_data = [(point['time'], point['com_position'][0], point['com_position'][1]) for point in walk_data['com_trajectory']]
    
    # Plot ZMP and CoM trajectories
    times_zmp, zmp_x, zmp_y = zip(*zmp_data)
    times_com, com_x, com_y = zip(*com_data)
    
    plt.figure(figsize=(12, 8))
    
    # Plot 1: X trajectory over time
    plt.subplot(2, 2, 1)
    plt.plot(times_zmp, zmp_x, label='ZMP X', linewidth=2)
    plt.plot(times_com, com_x, label='CoM X', linestyle='--', linewidth=2)
    plt.xlabel('Time (s)')
    plt.ylabel('X Position (m)')
    plt.title('X Trajectory Over Time')
    plt.legend()
    plt.grid(True)
    
    # Plot 2: Y trajectory over time
    plt.subplot(2, 2, 2)
    plt.plot(times_zmp, zmp_y, label='ZMP Y', linewidth=2)
    plt.plot(times_com, com_y, label='CoM Y', linestyle='--', linewidth=2)
    plt.xlabel('Time (s)')
    plt.ylabel('Y Position (m)')
    plt.title('Y Trajectory Over Time')
    plt.legend()
    plt.grid(True)
    
    # Plot 3: XY trajectory (top-down view)
    plt.subplot(2, 2, 3)
    plt.plot(zmp_x, zmp_y, label='ZMP Path', linewidth=2)
    plt.plot(com_x, com_y, label='CoM Path', linestyle='--', linewidth=2)
    
    # Mark footsteps
    footsteps = walk_data['footsteps']
    left_foot_x = [fs['position'][0] for i, fs in enumerate(footsteps) if i % 2 == 0]
    left_foot_y = [fs['position'][1] for i, fs in enumerate(footsteps) if i % 2 == 0]
    right_foot_x = [fs['position'][0] for i, fs in enumerate(footsteps) if i % 2 == 1]
    right_foot_y = [fs['position'][1] for i, fs in enumerate(footsteps) if i % 2 == 1]
    
    plt.scatter(left_foot_x, left_foot_y, color='red', s=100, label='Left Footsteps', zorder=5)
    plt.scatter(right_foot_x, right_foot_y, color='blue', s=100, label='Right Footsteps', zorder=5)
    
    plt.xlabel('X Position (m)')
    plt.ylabel('Y Position (m)')
    plt.title('XY Trajectory (Top-Down View)')
    plt.legend()
    plt.axis('equal')
    plt.grid(True)
    
    # Plot 4: Stability analysis
    plt.subplot(2, 2, 4)
    # Plot ZMP vs CoM distance over time as a measure of stability
    stability = [np.sqrt((zx-cx)**2 + (zy-cy)**2) for zx, zy, cx, cy in zip(zmp_x, zmp_y, com_x, com_y)]
    plt.plot(times_zmp, stability, linewidth=2)
    plt.xlabel('Time (s)')
    plt.ylabel('ZMP-CoM Distance (m)')
    plt.title('Stability Measure (ZMP-CoM Distance)')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
```

## Balance Control Systems

Maintaining balance is crucial for humanoid robots, especially during dynamic movements like walking. Balance control systems use feedback from various sensors to adjust the robot's posture and movements in real-time.

### Sensor-Based Balance Control

```python
class BalanceController:
    """
    Implements balance control for humanoid robots
    """
    def __init__(self, robot_mass=50.0, com_height=0.8):
        self.robot_mass = robot_mass
        self.com_height = com_height  # Height of center of mass
        self.gravity = 9.81
        
        # Balance control parameters
        self.com_kp = 50.0  # CoM position gain
        self.com_kd = 10.0  # CoM velocity gain
        self.foot_pressure_threshold = 10.0  # N, minimum to consider contact
        
        # Gyroscope and accelerometer gains for postural control
        self.gyro_kp = 5.0
        self.acc_kp = 2.0
        
        # Initialize state variables
        self.current_com = np.zeros(3)
        self.current_com_vel = np.zeros(3)
        self.current_orientation = np.eye(3)
        self.current_angular_vel = np.zeros(3)
        self.support_polygon = self._calculate_initial_support_polygon()
        
    def update_state(self, com_position, com_velocity, orientation, angular_velocity):
        """
        Update the current state of the robot
        """
        self.current_com = com_position
        self.current_com_vel = com_velocity
        self.current_orientation = orientation
        self.current_angular_vel = angular_velocity
    
    def _calculate_initial_support_polygon(self):
        """
        Calculate initial support polygon based on foot positions
        """
        # Assume feet are initially positioned in a standard stance
        left_foot = np.array([-0.05, 0.1, 0.0])  # x, y, z in meters
        right_foot = np.array([-0.05, -0.1, 0.0])
        
        # Support polygon vertices (simplified as rectangle)
        vertices = np.array([
            [left_foot[0], left_foot[1] - 0.05],  # Left foot back-left
            [left_foot[0], left_foot[1] + 0.05],  # Left foot back-right  
            [right_foot[0], right_foot[1] + 0.05], # Right foot back-right
            [right_foot[0], right_foot[1] - 0.05]  # Right foot back-left
        ])
        
        return vertices
    
    def calculate_balance_correction(self, zmp_reference, zmp_actual):
        """
        Calculate balance correction based on ZMP error
        """
        # Calculate ZMP error
        zmp_error = np.array(zmp_reference[:2]) - np.array(zmp_actual[:2])
        
        # Calculate corrective forces using PD control
        correction_force = self.com_kp * zmp_error - self.com_kd * self.current_com_vel[:2]
        
        # Limit correction force to prevent excessive reactions
        max_force = self.robot_mass * 0.5  # Limit to half body weight
        force_magnitude = np.linalg.norm(correction_force)
        if force_magnitude > max_force:
            correction_force = (correction_force / force_magnitude) * max_force
        
        return correction_force
    
    def adjust_com_position(self, target_com_offset):
        """
        Adjust CoM position to maintain balance
        """
        # Calculate required joint adjustments to move CoM
        # This would involve inverse kinematics to achieve desired CoM
        required_joint_changes = self._calculate_joint_adjustments(target_com_offset)
        
        return required_joint_changes
    
    def _calculate_joint_adjustments(self, target_com_offset):
        """
        Calculate required joint changes to achieve CoM offset
        """
        # This is a simplified approach - in practice would use Jacobian-based methods
        # Calculate CoM Jacobian and inverse to get joint velocities
        com_jacobian = self._calculate_com_jacobian()
        
        # Calculate required joint velocities to move CoM
        joint_velocities = np.linalg.pinv(com_jacobian) @ target_com_offset
        
        return joint_velocities
    
    def _calculate_com_jacobian(self):
        """
        Calculate Jacobian for CoM movement (simplified for illustration)
        """
        # In practice, this would be calculated based on the specific robot kinematics
        # and would include contributions from all joints to CoM movement
        # For this example, we'll return a simplified 6xN matrix (linear + angular)
        n_joints = 28  # Typical for a full humanoid
        com_jacobian = np.zeros((6, n_joints))  # [linear_x, linear_y, linear_z, ang_x, ang_y, ang_z]
        
        # Simplified: assume each leg joint contributes to x,y CoM movement
        # Left leg joints (6 joints) affect CoM
        com_jacobian[0, 0:6] = [0.1, 0.1, 0.05, 0.05, 0.02, 0.02]  # x contribution
        com_jacobian[1, 0:6] = [0.02, 0.05, 0.1, 0.1, 0.05, 0.02]  # y contribution
        
        # Right leg joints (6 joints) affect CoM  
        com_jacobian[0, 6:12] = [0.1, 0.1, 0.05, 0.05, 0.02, 0.02]
        com_jacobian[1, 6:12] = [-0.02, -0.05, -0.1, -0.1, -0.05, -0.02]
        
        # Similar pattern for arms, torso, etc.
        # (In practice, would be calculated from kinematic chain derivatives)
        
        return com_jacobian
    
    def ankle_strategy_control(self, zmp_error):
        """
        Implement ankle strategy for small balance corrections
        """
        # Ankle strategy: use ankle joints to correct small imbalances
        # This is the fastest and most energy-efficient strategy for small errors
        
        if np.linalg.norm(zmp_error) < 0.05:  # Small error threshold
            # Calculate required ankle moments
            ankle_moments = self._calculate_ankle_moments(zmp_error)
            
            # Convert to joint torques
            ankle_torques = self._ankle_moments_to_torques(ankle_moments)
            
            return ankle_torques, 'ankle_strategy'
        else:
            # For larger errors, use hip or stepping strategy
            return np.zeros(4), 'switch_strategy'  # 4 ankle joints: 2 legs * 2 DOF (pitch, roll)
    
    def _calculate_ankle_moments(self, zmp_error):
        """
        Calculate required ankle moments to correct ZMP error
        """
        # Moment needed = force * lever arm
        # For small angles: moment ≈ weight * zmp_error
        
        correction_moments = np.zeros(2)  # [moment_x, moment_y]
        
        # Calculate required moments
        correction_moments[0] = -self.robot_mass * self.gravity * zmp_error[1]  # Pitch moment
        correction_moments[1] = self.robot_mass * self.gravity * zmp_error[0]   # Roll moment
        
        return correction_moments
    
    def _ankle_moments_to_torques(self, moments):
        """
        Convert ankle moments to required joint torques
        """
        # Simplified: assume direct mapping from moments to joint torques
        # In practice, would account for foot geometry and joint mechanical advantage
        
        ankle_torques = np.zeros(4)  # 4 ankle joints
        
        # Map moments to respective ankle joints
        ankle_torques[0] = moments[0]  # Left ankle pitch
        ankle_torques[1] = moments[1]  # Left ankle roll
        ankle_torques[2] = moments[0]  # Right ankle pitch  
        ankle_torques[3] = -moments[1]  # Right ankle roll (opposite sign due to opposite orientation)
        
        return ankle_torques

class PosturalController:
    """
    Maintains upright posture using sensory feedback
    """
    def __init__(self):
        self.orientation_kp = 10.0
        self.orientation_kd = 2.0
        self.target_orientation = np.array([0, 0, 0])  # Target: upright (roll=0, pitch=0, yaw=0)
        
        # Sensory fusion weights
        self.imu_weight = 0.8
        self.proprioception_weight = 0.2
        
    def correct_posture(self, current_orientation, target_orientation=None):
        """
        Correct robot posture based on orientation error
        """
        if target_orientation is not None:
            self.target_orientation = target_orientation
            
        # Calculate orientation error
        orientation_error = self.target_orientation - current_orientation
        
        # Apply feedback control to calculate corrective torques
        corrective_torques = self.orientation_kp * orientation_error - self.orientation_kd * np.zeros(3)  # Assuming zero angular velocity initially
        
        return corrective_torques

class SteppingController:
    """
    Determines when and where to take recovery steps
    """
    def __init__(self, balance_controller):
        self.balance_controller = balance_controller
        self.stability_threshold = 0.1  # meters, ZMP outside this triggers stepping
        self.step_timeout = 0.5  # seconds, time before forced step
        
        self.last_step_time = 0
        self.recovery_step_needed = False
    
    def evaluate_need_for_step(self, zmp_actual, support_polygon):
        """
        Evaluate if a recovery step is needed based on stability margins
        """
        import time
        current_time = time.time()
        
        # Check if ZMP is outside support polygon
        zmp_inside = self._point_in_polygon(zmp_actual[:2], support_polygon)
        
        if not zmp_inside:
            self.recovery_step_needed = True
            return True
        elif (current_time - self.last_step_time) > self.step_timeout:
            # Force a step if stability is maintained but too much time has passed
            return True
        
        return False
    
    def _point_in_polygon(self, point, polygon_vertices):
        """
        Determine if a 2D point is inside a polygon using ray casting algorithm
        """
        x, y = point
        n = len(polygon_vertices)
        inside = False
        
        p1x, p1y = polygon_vertices[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon_vertices[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        
        return inside
    
    def compute_recovery_step_location(self, current_zmp, current_com, support_state):
        """
        Compute optimal location for recovery stepping
        """
        # Calculate where to place foot to bring ZMP back to safe zone
        # This is a simplified approach - more sophisticated methods exist
        
        # Determine if left or right step is needed based on lateral ZMP position
        if current_zmp[1] > 0:  # ZMP is on the right, step left
            step_side = 'left'
            step_y_offset = -self.balance_controller.com_kp * 0.1  # Move foot left
        else:  # ZMP is on the left, step right
            step_side = 'right'
            step_y_offset = self.balance_controller.com_kp * 0.1
            
        # Calculate step location
        step_x = current_com[0] + 0.3  # Step slightly forward of CoM
        step_y = current_com[1] + step_y_offset  # Lateral offset
        
        return {'position': [step_x, step_y, 0], 'side': step_side}

def integrated_balance_control_system():
    """
    Example of how all balance components work together
    """
    # Initialize controllers
    balance_ctrl = BalanceController()
    postural_ctrl = PosturalController()
    stepping_ctrl = SteppingController(balance_ctrl)
    
    # Simulated robot state (this would come from sensors in practice)
    com_pos = np.array([0.0, 0.0, 0.8])
    com_vel = np.array([0.01, -0.02, 0.0])
    orientation = np.array([0.05, -0.03, 0.1])  # roll, pitch, yaw
    angular_vel = np.array([0.1, -0.05, 0.02])
    
    # Update balance controller state
    balance_ctrl.update_state(com_pos, com_vel, orientation, angular_vel)
    
    # Calculate ZMP (simplified)
    zmp = [com_pos[0] - (com_pos[2] / 9.81) * 0.5, com_pos[1] - (com_pos[2] / 9.81) * 0.3]  # Simplified calculation
    
    # Calculate balance corrections
    balance_correction = balance_ctrl.calculate_balance_correction([0, 0], zmp)  # Target ZMP at origin
    
    # Check if stepping is needed
    support_poly = balance_ctrl.support_polygon
    step_needed = stepping_ctrl.evaluate_need_for_step(zmp, support_poly)
    
    if step_needed:
        recovery_step = stepping_ctrl.compute_recovery_step_location(zmp, com_pos, 'double_support')
        print(f"Recovery step needed at: {recovery_step}")
    else:
        # Apply postural corrections
        posture_corrections = postural_ctrl.correct_posture(orientation)
        print(f"Applying postural corrections: {posture_corrections}")
        
        # Apply ankle strategy balance correction  
        ankle_torques, strategy = balance_ctrl.ankle_strategy_control(
            np.array([0, 0]) - np.array(zmp)
        )
        print(f"Ankle strategy torques: {ankle_torques}, Strategy: {strategy}")
    
    return {
        'balance_correction': balance_correction,
        'step_needed': step_needed,
        'posture_corrections': posture_corrections if not step_needed else None,
        'ankle_torques': ankle_torques if not step_needed else None
    }
```

## Humanoid Robot Simulation in Gazebo & Unity

### URDF for Humanoid Robot Modeling

```xml
<!-- Example URDF for a simplified humanoid robot -->
<?xml version="1.0" ?>
<robot name="simplified_humanoid">

  <!-- Material definitions -->
  <material name="black">
    <color rgba="0 0 0 1"/>
  </material>
  <material name="blue">
    <color rgba="0 0 0.8 1"/>
  </material> 
  <material name="green">
    <color rgba="0 0.8 0 1"/>
  </material>
  <material name="grey">
    <color rgba="0.5 0.5 0.5 1"/>
  </material>
  <material name="orange">
    <color rgba="1 0.423529411765 0.0392156862745 1"/>
  </material>
  <material name="brown">
    <color rgba="0.870588235294 0.811764705882 0.764705882353 1"/>
  </material>
  <material name="red">
    <color rgba="0.8 0 0 1"/>
  </material>
  <material name="white">
    <color rgba="1 1 1 1"/>
  </material>

  <!-- Base link - represents the robot's main body/torso -->
  <link name="base_link">
    <inertial>
      <origin xyz="0 0 0.2" rpy="0 0 0"/>
      <mass value="10.0"/>
      <inertia ixx="0.5" ixy="0" ixz="0" iyy="0.5" iyz="0" izz="0.5"/>
    </inertial>

    <visual>
      <origin xyz="0 0 0.2" rpy="0 0 0"/>
      <geometry>
        <box size="0.3 0.2 0.4"/>
      </geometry>
      <material name="grey"/>
    </visual>

    <collision>
      <origin xyz="0 0 0.2" rpy="0 0 0"/>
      <geometry>
        <box size="0.3 0.2 0.4"/>
      </geometry>
    </collision>
  </link>

  <!-- Head -->
  <link name="head">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="2.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>

    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <sphere radius="0.1"/>
      </geometry>
      <material name="white"/>
    </visual>

    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <sphere radius="0.1"/>
      </geometry>
    </collision>
  </link>

  <joint name="neck_joint" type="revolute">
    <parent link="base_link"/>
    <child link="head"/>
    <origin xyz="0 0 0.4" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>  <!-- Y-axis for pitch -->
    <limit lower="-0.5" upper="0.5" effort="100" velocity="1"/>
  </joint>

  <!-- Left Arm -->
  <link name="left_arm_upper">
    <inertial>
      <origin xyz="0 -0.1 0" rpy="0 0 0"/>
      <mass value="1.5"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.01"/>
    </inertial>

    <visual>
      <origin xyz="0 -0.1 0" rpy="1.57 0 0"/>
      <geometry>
        <cylinder length="0.2" radius="0.05"/>
      </geometry>
      <material name="blue"/>
    </visual>

    <collision>
      <origin xyz="0 -0.1 0" rpy="1.57 0 0"/>
      <geometry>
        <cylinder length="0.2" radius="0.05"/>
      </geometry>
    </collision>
  </link>

  <joint name="left_shoulder_pitch" type="revolute">
    <parent link="base_link"/>
    <child link="left_arm_upper"/>
    <origin xyz="0.1 -0.15 0.2" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>  <!-- X-axis for pitch -->
    <limit lower="-1.57" upper="1.57" effort="50" velocity="2"/>
  </joint>

  <link name="left_arm_lower">
    <inertial>
      <origin xyz="0 -0.1 0" rpy="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.005"/>
    </inertial>

    <visual>
      <origin xyz="0 -0.1 0" rpy="1.57 0 0"/>
      <geometry>
        <cylinder length="0.2" radius="0.04"/>
      </geometry>
      <material name="blue"/>
    </visual>

    <collision>
      <origin xyz="0 -0.1 0" rpy="1.57 0 0"/>
      <geometry>
        <cylinder length="0.2" radius="0.04"/>
      </geometry>
    </collision>
  </link>

  <joint name="left_elbow_pitch" type="revolute">
    <parent link="left_arm_upper"/>
    <child link="left_arm_lower"/>
    <origin xyz="0 -0.2 0" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>  <!-- X-axis for pitch -->
    <limit lower="0" upper="2.5" effort="30" velocity="2"/>
  </joint>

  <!-- Right Arm (mirror of left) -->
  <link name="right_arm_upper">
    <inertial>
      <origin xyz="0 0.1 0" rpy="0 0 0"/>
      <mass value="1.5"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.01"/>
    </inertial>

    <visual>
      <origin xyz="0 0.1 0" rpy="-1.57 0 0"/>
      <geometry>
        <cylinder length="0.2" radius="0.05"/>
      </geometry>
      <material name="green"/>
    </visual>

    <collision>
      <origin xyz="0 0.1 0" rpy="-1.57 0 0"/>
      <geometry>
        <cylinder length="0.2" radius="0.05"/>
      </geometry>
    </collision>
  </link>

  <joint name="right_shoulder_pitch" type="revolute">
    <parent link="base_link"/>
    <child link="right_arm_upper"/>
    <origin xyz="0.1 0.15 0.2" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="-1.57" upper="1.57" effort="50" velocity="2"/>
  </joint>

  <link name="right_arm_lower">
    <inertial>
      <origin xyz="0 0.1 0" rpy="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.005"/>
    </inertial>

    <visual>
      <origin xyz="0 0.1 0" rpy="-1.57 0 0"/>
      <geometry>
        <cylinder length="0.2" radius="0.04"/>
      </geometry>
      <material name="green"/>
    </visual>

    <collision>
      <origin xyz="0 0.1 0" rpy="-1.57 0 0"/>
      <geometry>
        <cylinder length="0.2" radius="0.04"/>
      </geometry>
    </collision>
  </link>

  <joint name="right_elbow_pitch" type="revolute">
    <parent link="right_arm_upper"/>
    <child link="right_arm_lower"/>
    <origin xyz="0 0.2 0" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="0" upper="2.5" effort="30" velocity="2"/>
  </joint>

  <!-- Left Leg -->
  <link name="left_leg_upper">
    <inertial>
      <origin xyz="0 0 -0.25" rpy="0 0 0"/>
      <mass value="3.0"/>
      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.02"/>
    </inertial>

    <visual>
      <origin xyz="0 0 -0.25" rpy="0 0 0"/>
      <geometry>
        <cylinder length="0.5" radius="0.06"/>
      </geometry>
      <material name="red"/>
    </visual>

    <collision>
      <origin xyz="0 0 -0.25" rpy="0 0 0"/>
      <geometry>
        <cylinder length="0.5" radius="0.06"/>
      </geometry>
    </collision>
  </link>

  <joint name="left_hip_pitch" type="revolute">
    <parent link="base_link"/>
    <child link="left_leg_upper"/>
    <origin xyz="-0.05 -0.08 0" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="-1.57" upper="0.5" effort="100" velocity="1"/>
  </joint>

  <link name="left_leg_lower">
    <inertial>
      <origin xyz="0 0 -0.25" rpy="0 0 0"/>
      <mass value="2.5"/>
      <inertia ixx="0.08" ixy="0" ixz="0" iyy="0.08" iyz="0" izz="0.015"/>
    </inertial>

    <visual>
      <origin xyz="0 0 -0.25" rpy="0 0 0"/>
      <geometry>
        <cylinder length="0.5" radius="0.05"/>
      </geometry>
      <material name="red"/>
    </visual>

    <collision>
      <origin xyz="0 0 -0.25" rpy="0 0 0"/>
      <geometry>
        <cylinder length="0.5" radius="0.05"/>
      </geometry>
    </collision>
  </link>

  <joint name="left_knee_pitch" type="revolute">
    <parent link="left_leg_upper"/>
    <child link="left_leg_lower"/>
    <origin xyz="0 0 -0.5" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="0" upper="2.5" effort="100" velocity="1"/>
  </joint>

  <link name="left_foot">
    <inertial>
      <origin xyz="0.05 0 -0.02" rpy="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.01"/>
    </inertial>

    <visual>
      <origin xyz="0.05 0 -0.02" rpy="0 0 0"/>
      <geometry>
        <box size="0.25 0.1 0.04"/>
      </geometry>
      <material name="black"/>
    </visual>

    <collision>
      <origin xyz="0.05 0 -0.02" rpy="0 0 0"/>
      <geometry>
        <box size="0.25 0.1 0.04"/>
      </geometry>
    </collision>
  </link>

  <joint name="left_ankle_pitch" type="revolute">
    <parent link="left_leg_lower"/>
    <child link="left_foot"/>
    <origin xyz="0 0 -0.5" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="-0.5" upper="0.5" effort="50" velocity="1"/>
  </joint>

  <!-- Right Leg (mirror of left) -->
  <link name="right_leg_upper">
    <inertial>
      <origin xyz="0 0 -0.25" rpy="0 0 0"/>
      <mass value="3.0"/>
      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.02"/>
    </inertial>

    <visual>
      <origin xyz="0 0 -0.25" rpy="0 0 0"/>
      <geometry>
        <cylinder length="0.5" radius="0.06"/>
      </geometry>
      <material name="brown"/>
    </visual>

    <collision>
      <origin xyz="0 0 -0.25" rpy="0 0 0"/>
      <geometry>
        <cylinder length="0.5" radius="0.06"/>
      </geometry>
    </collision>
  </link>

  <joint name="right_hip_pitch" type="revolute">
    <parent link="base_link"/>
    <child link="right_leg_upper"/>
    <origin xyz="-0.05 0.08 0" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="-1.57" upper="0.5" effort="100" velocity="1"/>
  </joint>

  <link name="right_leg_lower">
    <inertial>
      <origin xyz="0 0 -0.25" rpy="0 0 0"/>
      <mass value="2.5"/>
      <inertia ixx="0.08" ixy="0" ixz="0" iyy="0.08" iyz="0" izz="0.015"/>
    </inertial>

    <visual>
      <origin xyz="0 0 -0.25" rpy="0 0 0"/>
      <geometry>
        <cylinder length="0.5" radius="0.05"/>
      </geometry>
      <material name="brown"/>
    </visual>

    <collision>
      <origin xyz="0 0 -0.25" rpy="0 0 0"/>
      <geometry>
        <cylinder length="0.5" radius="0.05"/>
      </geometry>
    </collision>
  </link>

  <joint name="right_knee_pitch" type="revolute">
    <parent link="right_leg_upper"/>
    <child link="right_leg_lower"/>
    <origin xyz="0 0 -0.5" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="0" upper="2.5" effort="100" velocity="1"/>
  </joint>

  <link name="right_foot">
    <inertial>
      <origin xyz="0.05 0 -0.02" rpy="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.01"/>
    </inertial>

    <visual>
      <origin xyz="0.05 0 -0.02" rpy="0 0 0"/>
      <geometry>
        <box size="0.25 0.1 0.04"/>
      </geometry>
      <material name="black"/>
    </visual>

    <collision>
      <origin xyz="0.05 0 -0.02" rpy="0 0 0"/>
      <geometry>
        <box size="0.25 0.1 0.04"/>
      </geometry>
    </collision>
  </link>

  <joint name="right_ankle_pitch" type="revolute">
    <parent link="right_leg_lower"/>
    <child link="right_foot"/>
    <origin xyz="0 0 -0.5" rpy="0 0 0"/>
    <axis xyz="1 0 0"/>
    <limit lower="-0.5" upper="0.5" effort="50" velocity="1"/>
  </joint>

  <!-- Gazebo-specific tags -->
  <gazebo reference="base_link">
    <material>Gazebo/Grey</material>
  </gazebo>

  <gazebo reference="head">
    <material>Gazebo/White</material>
  </gazebo>

  <!-- Add gazebo plugins for control -->
  <gazebo>
    <plugin name="gazebo_ros_control" filename="libgazebo_ros_control.so">
      <robotNamespace>/humanoid</robotNamespace>
    </plugin>
  </gazebo>

</robot>
```

### Gazebo Simulation Configuration

```xml
<!-- Example Gazebo world file for humanoid robot -->
<sdf version="1.6">
  <world name="humanoid_world">
    <!-- Environment -->
    <light name="sun" type="directional">
      <cast_shadows>1</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <attenuation>
        <range>1000</range>
        <constant>0.9</constant>
        <linear>0.01</linear>
        <quadratic>0.001</quadratic>
      </attenuation>
      <direction>-0.3 -0.3 -1</direction>
    </light>

    <!-- Ground plane -->
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry>
            <plane>
              <normal>0 0 1</normal>
            </plane>
          </geometry>
        </collision>
        <visual name="visual">
          <geometry>
            <plane>
              <normal>0 0 1</normal>
              <size>100 100</size>
            </plane>
          </geometry>
          <material>
            <ambient>0.7 0.7 0.7 1</ambient>
            <diffuse>0.7 0.7 0.7 1</diffuse>
            <specular>0.3 0.3 0.3 1</specular>
          </material>
        </visual>
      </link>
    </model>

    <!-- Add the humanoid robot (assuming URDF is loaded separately) -->
    <!-- This would typically be spawned via ROS launch file -->
  </world>
</sdf>
```

## Hands-On Lab: Creating a Simple Humanoid Robot

In this lab, we'll create a simple humanoid robot model, implement basic kinematics, and simulate walking behavior.

### Lab Exercise 5.1: Building a Basic Humanoid Model

```python
import xml.etree.ElementTree as ET

def create_simple_humanoid_urdf():
    """
    Programmatically create a simplified humanoid URDF
    """
    # Root robot element
    robot = ET.Element("robot", name="simple_humanoid")
    
    # Create materials
    materials = [
        {"name": "red", "rgba": "0.8 0 0 1"},
        {"name": "blue", "rgba": "0 0 0.8 1"},
        {"name": "green", "rgba": "0 0.8 0 1"},
        {"name": "grey", "rgba": "0.5 0.5 0.5 1"},
        {"name": "white", "rgba": "1 1 1 1"},
        {"name": "black", "rgba": "0 0 0 1"}
    ]
    
    for mat in materials:
        material_elem = ET.SubElement(robot, "material", name=mat["name"])
        color_elem = ET.SubElement(material_elem, "color", rgba=mat["rgba"])
    
    # Base link (torso)
    base_link = ET.SubElement(robot, "link", name="base_link")
    
    # Inertial properties for base
    inertial = ET.SubElement(base_link, "inertial")
    origin_inertial = ET.SubElement(inertial, "origin", xyz="0 0 0.2", rpy="0 0 0")
    mass = ET.SubElement(inertial, "mass", value="15.0")
    inertia = ET.SubElement(inertial, "inertia", 
                           ixx="0.8", ixy="0", ixz="0", 
                           iyy="0.8", iyz="0", izz="1.2")
    
    # Visual for base
    visual = ET.SubElement(base_link, "visual")
    origin_visual = ET.SubElement(visual, "origin", xyz="0 0 0.2", rpy="0 0 0")
    geometry_visual = ET.SubElement(visual, "geometry")
    box_visual = ET.SubElement(geometry_visual, "box", size="0.3 0.25 0.4")
    material_visual = ET.SubElement(visual, "material", name="grey")
    
    # Collision for base
    collision = ET.SubElement(base_link, "collision")
    origin_collision = ET.SubElement(collision, "origin", xyz="0 0 0.2", rpy="0 0 0")
    geometry_collision = ET.SubElement(collision, "geometry")
    box_collision = ET.SubElement(geometry_collision, "box", size="0.3 0.25 0.4")
    
    # Head
    head_link = ET.SubElement(robot, "link", name="head")
    head_inertial = ET.SubElement(head_link, "inertial")
    ET.SubElement(head_inertial, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(head_inertial, "mass", value="2.0")
    ET.SubElement(head_inertial, "inertia", ixx="0.01", ixy="0", ixz="0", 
                  iyy="0.01", iyz="0", izz="0.01")
    
    head_visual = ET.SubElement(head_link, "visual")
    ET.SubElement(head_visual, "origin", xyz="0 0 0", rpy="0 0 0")
    head_geom_vis = ET.SubElement(head_visual, "geometry")
    ET.SubElement(head_geom_vis, "sphere", radius="0.1")
    ET.SubElement(head_visual, "material", name="white")
    
    head_collision = ET.SubElement(head_link, "collision")
    ET.SubElement(head_collision, "origin", xyz="0 0 0", rpy="0 0 0")
    head_geom_col = ET.SubElement(head_collision, "geometry")
    ET.SubElement(head_geom_col, "sphere", radius="0.1")
    
    # Neck joint
    neck_joint = ET.SubElement(robot, "joint", name="neck_joint", type="revolute")
    ET.SubElement(neck_joint, "parent", link="base_link")
    ET.SubElement(neck_joint, "child", link="head")
    ET.SubElement(neck_joint, "origin", xyz="0 0 0.4", rpy="0 0 0")
    ET.SubElement(neck_joint, "axis", xyz="0 1 0")
    limit = ET.SubElement(neck_joint, "limit", lower="-0.5", upper="0.5", 
                         effort="10", velocity="1")
    
    # Left leg (chain: base -> hip -> knee -> ankle -> foot)
    create_leg_chain(robot, "left", base_link, -0.05, -0.1)
    
    # Right leg (chain: base -> hip -> knee -> ankle -> foot)
    create_leg_chain(robot, "right", base_link, -0.05, 0.1)
    
    # Convert to string and return
    rough_string = ET.tostring(robot, encoding='unicode')
    reparsed = ET.fromstring(rough_string)
    pretty_xml = ET.tostring(reparsed, encoding='unicode')
    
    return pretty_xml

def create_leg_chain(robot, side, base_link, x_offset, y_offset):
    """
    Create a leg chain (hip -> knee -> ankle -> foot)
    """
    # Hip joint and upper leg
    hip_name = f"{side}_hip"
    hip_link_name = f"{side}_leg_upper"
    
    # Upper leg link
    upper_leg = ET.SubElement(robot, "link", name=hip_link_name)
    inertial = ET.SubElement(upper_leg, "inertial")
    ET.SubElement(inertial, "origin", xyz="0 0 -0.25", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value="3.0")
    ET.SubElement(inertial, "inertia", ixx="0.1", ixy="0", ixz="0", 
                  iyy="0.1", iyz="0", izz="0.02")
    
    visual = ET.SubElement(upper_leg, "visual")
    ET.SubElement(visual, "origin", xyz="0 0 -0.25", rpy="0 0 0")
    geom = ET.SubElement(visual, "geometry")
    ET.SubElement(geom, "cylinder", radius="0.06", length="0.5")
    ET.SubElement(visual, "material", name="red" if side == "left" else "green")
    
    collision = ET.SubElement(upper_leg, "collision")
    ET.SubElement(collision, "origin", xyz="0 0 -0.25", rpy="0 0 0")
    geom = ET.SubElement(collision, "geometry")
    ET.SubElement(geom, "cylinder", radius="0.06", length="0.5")
    
    # Hip joint
    hip_joint = ET.SubElement(robot, "joint", name=f"{hip_name}_joint", type="revolute")
    ET.SubElement(hip_joint, "parent", link="base_link")
    ET.SubElement(hip_joint, "child", link=hip_link_name)
    ET.SubElement(hip_joint, "origin", xyz=f"{x_offset} {y_offset} 0", rpy="0 0 0")
    ET.SubElement(hip_joint, "axis", xyz="1 0 0")
    ET.SubElement(hip_joint, "limit", lower="-1.57", upper="0.5", effort="100", velocity="1")
    
    # Lower leg
    lower_name = f"{side}_leg_lower"
    lower_leg = ET.SubElement(robot, "link", name=lower_name)
    inertial = ET.SubElement(lower_leg, "inertial")
    ET.SubElement(inertial, "origin", xyz="0 0 -0.25", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value="2.5")
    ET.SubElement(inertial, "inertia", ixx="0.08", ixy="0", ixz="0", 
                  iyy="0.08", iyz="0", izz="0.015")
    
    visual = ET.SubElement(lower_leg, "visual")
    ET.SubElement(visual, "origin", xyz="0 0 -0.25", rpy="0 0 0")
    geom = ET.SubElement(visual, "geometry")
    ET.SubElement(geom, "cylinder", radius="0.05", length="0.5")
    ET.SubElement(visual, "material", name="red" if side == "left" else "green")
    
    collision = ET.SubElement(lower_leg, "collision")
    ET.SubElement(collision, "origin", xyz="0 0 -0.25", rpy="0 0 0")
    geom = ET.SubElement(collision, "geometry")
    ET.SubElement(geom, "cylinder", radius="0.05", length="0.5")
    
    # Knee joint
    knee_joint = ET.SubElement(robot, "joint", name=f"{side}_knee_joint", type="revolute")
    ET.SubElement(knee_joint, "parent", link=hip_link_name)
    ET.SubElement(knee_joint, "child", link=lower_name)
    ET.SubElement(knee_joint, "origin", xyz="0 0 -0.5", rpy="0 0 0")
    ET.SubElement(knee_joint, "axis", xyz="1 0 0")
    ET.SubElement(knee_joint, "limit", lower="0", upper="2.5", effort="100", velocity="1")
    
    # Foot
    foot_name = f"{side}_foot"
    foot = ET.SubElement(robot, "link", name=foot_name)
    inertial = ET.SubElement(foot, "inertial")
    ET.SubElement(inertial, "origin", xyz="0.05 0 -0.02", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value="1.0")
    ET.SubElement(inertial, "inertia", ixx="0.01", ixy="0", ixz="0", 
                  iyy="0.02", iyz="0", izz="0.01")
    
    visual = ET.SubElement(foot, "visual")
    ET.SubElement(visual, "origin", xyz="0.05 0 -0.02", rpy="0 0 0")
    geom = ET.SubElement(visual, "geometry")
    ET.SubElement(geom, "box", size="0.25 0.1 0.04")
    ET.SubElement(visual, "material", name="black")
    
    collision = ET.SubElement(foot, "collision")
    ET.SubElement(collision, "origin", xyz="0.05 0 -0.02", rpy="0 0 0")
    geom = ET.SubElement(collision, "geometry")
    ET.SubElement(geom, "box", size="0.25 0.1 0.04")
    
    # Ankle joint
    ankle_joint = ET.SubElement(robot, "joint", name=f"{side}_ankle_joint", type="revolute")
    ET.SubElement(ankle_joint, "parent", link=lower_name)
    ET.SubElement(ankle_joint, "child", link=foot_name)
    ET.SubElement(ankle_joint, "origin", xyz="0 0 -0.5", rpy="0 0 0")
    ET.SubElement(ankle_joint, "axis", xyz="1 0 0")
    ET.SubElement(ankle_joint, "limit", lower="-0.5", upper="0.5", effort="50", velocity="1")

def save_urdf_to_file(urdf_xml, filename):
    """Save URDF XML to file"""
    with open(filename, 'w') as f:
        f.write('<?xml version="1.0"?>\n')
        f.write(urdf_xml)

# Generate and save the simple humanoid URDF
simple_humanoid_urdf = create_simple_humanoid_urdf()
save_urdf_to_file(simple_humanoid_urdf, "simple_humanoid.urdf")
print("Simple humanoid URDF saved to 'simple_humanoid.urdf'")
```

### Lab Exercise 5.2: Implementing Basic Walking Controller

```python
class SimpleWalkingController:
    """
    Simple walking controller for the humanoid robot
    """
    def __init__(self, robot_model):
        self.robot = robot_model
        self.step_length = 0.3  # m
        self.step_height = 0.05  # m
        self.step_duration = 1.0  # s
        self.phase = 0.0  # Current phase in the walking cycle [0, 1]
        self.swing_leg = 'left'  # Which leg is currently swinging
        self.support_leg = 'right'  # Which leg is supporting
        
        # Walking parameters
        self.stride_frequency = 0.5  # Hz
        self.foot_separation = 0.2  # Lateral distance between feet (m)
        self.com_height = 0.8  # Desired CoM height (m)
        
        # Store initial foot positions
        self.initial_left_foot_pos = [0, self.foot_separation/2, 0]
        self.initial_right_foot_pos = [0, -self.foot_separation/2, 0] 
        
    def update_walking_phase(self, dt):
        """
        Update the walking phase based on time delta
        """
        self.phase += self.stride_frequency * dt
        if self.phase >= 1.0:
            self.phase = 0.0
            # Switch support legs
            self.swing_leg, self.support_leg = self.support_leg, self.swing_leg
            
    def calculate_foot_trajectory(self, start_pos, end_pos, phase):
        """
        Calculate foot trajectory for a single step
        """
        # Use cycloid trajectory for smooth motion
        # Phase goes from 0 to 1 during the step
        
        dx = end_pos[0] - start_pos[0]
        dy = end_pos[1] - start_pos[1] 
        dz = end_pos[2] - start_pos[2]
        
        # Horizontal movement (cycloid)
        x = start_pos[0] + dx * (phase - np.sin(2*np.pi*phase)/(2*np.pi))
        y = start_pos[1] + dy * phase  # Linear lateral movement
        
        # Vertical movement (cycloid with peak at middle)
        z = start_pos[2]
        if phase < 0.5:
            # Going up
            z += self.step_height * (1 - np.cos(2*np.pi*phase))/2
        else:
            # Coming down
            z += self.step_height * (1 - np.cos(2*np.pi*(1-phase)))/2
            
        return [x, y, z]
    
    def get_desired_joint_angles(self, time):
        """
        Get desired joint angles for current time in the walking cycle
        """
        # Calculate target foot positions based on walking phase
        if self.swing_leg == 'left':
            # Left foot is swinging, right is supporting
            left_foot_target = self.calculate_foot_trajectory(
                self.initial_left_foot_pos,
                [self.initial_left_foot_pos[0] + self.step_length, 
                 self.initial_left_foot_pos[1], 
                 self.initial_left_foot_pos[2]],
                self.phase
            )
            
            right_foot_target = self.initial_right_foot_pos  # Support foot stays put
        else:
            # Right foot is swinging, left is supporting
            right_foot_target = self.calculate_foot_trajectory(
                self.initial_right_foot_pos,
                [self.initial_right_foot_pos[0] + self.step_length, 
                 self.initial_right_foot_pos[1], 
                 self.initial_right_foot_pos[2]],
                self.phase
            )
            
            left_foot_target = self.initial_left_foot_pos  # Support foot stays put
        
        # Calculate desired joint angles using inverse kinematics
        left_leg_joints = self.inverse_kinematics_leg(left_foot_target)
        right_leg_joints = self.inverse_kinematics_leg(right_foot_target)
        
        # Combine all joint angles
        all_joints = {}
        
        # Legs
        for i, joint_name in enumerate(['hip', 'knee', 'ankle']):
            all_joints[f'left_{joint_name}_joint'] = left_leg_joints[i]
            all_joints[f'right_{joint_name}_joint'] = right_leg_joints[i]
        
        # Arms (simple reciprocating motion for balance)
        arm_amp = 0.3
        arm_phase_offset = np.pi if self.swing_leg == 'left' else 0
        
        all_joints['left_shoulder_pitch'] = arm_amp * np.sin(2*np.pi*self.phase + arm_phase_offset)
        all_joints['right_shoulder_pitch'] = arm_amp * np.sin(2*np.pi*self.phase + arm_phase_offset + np.pi)
        
        return all_joints
    
    def inverse_kinematics_leg(self, foot_position):
        """
        Simple 3DOF leg inverse kinematics (hip-pitch, knee-pitch, ankle-pitch)
        """
        # Simplified 2D inverse kinematics for sagittal plane
        # foot_position = [x, y, z] relative to hip
        
        # Leg geometry (simplified)
        thigh_length = 0.4  # Distance from hip to knee
        shin_length = 0.45  # Distance from knee to ankle
        
        # Calculate hip position relative to foot
        # We'll use a fixed body position and calculate everything relative to that
        # In a real system, you'd need to account for the robot's current pose
        
        # Simplified approach: assume hip is at [0, lateral_offset, hip_height]
        hip_to_foot_x = foot_position[0]  # Forward/backward
        hip_to_foot_z = self.com_height - foot_position[2]  # Up/down (hip is at com_height)
        
        # Calculate distance from hip to foot
        hip_foot_distance = np.sqrt(hip_to_foot_x**2 + hip_to_foot_z**2)
        
        # Check if the position is reachable
        max_reach = thigh_length + shin_length
        if hip_foot_distance > max_reach:
            # Position not reachable, extend as much as possible
            hip_angle = np.arctan2(hip_to_foot_z, hip_to_foot_x)
            knee_angle = 0
            ankle_angle = -hip_angle
        else:
            # Use law of cosines to solve for knee angle
            cos_knee = (thigh_length**2 + shin_length**2 - hip_foot_distance**2) / (2 * thigh_length * shin_length)
            cos_knee = np.clip(cos_knee, -1, 1)  # Clamp to valid range
            knee_angle = np.pi - np.arccos(cos_knee)  # Internal knee angle; actual joint angle is pi - internal
            
            # Now solve for hip and ankle angles
            # Angle between thigh and hip-foot line
            cos_thigh_angle = (thigh_length**2 + hip_foot_distance**2 - shin_length**2) / (2 * thigh_length * hip_foot_distance)
            cos_thigh_angle = np.clip(cos_thigh_angle, -1, 1)
            thigh_angle = np.arccos(cos_thigh_angle)
            
            # Angle of hip-foot line with vertical
            hip_foot_line_angle = np.arctan2(hip_to_foot_x, hip_to_foot_z)
            
            hip_angle = hip_foot_line_angle + thigh_angle
            ankle_angle = -(hip_foot_line_angle - (np.pi - knee_angle - thigh_angle))
        
        return [hip_angle, knee_angle, ankle_angle]
    
    def run_walking_simulation(self, duration=10.0, dt=0.01):
        """
        Run a walking simulation for the specified duration
        """
        import time
        
        times = []
        joint_angles_log = []
        
        for t in np.arange(0, duration, dt):
            # Update walking phase
            self.update_walking_phase(dt)
            
            # Get desired joint angles
            desired_joints = self.get_desired_joint_angles(t)
            
            # Log for visualization (in practice, send to robot controller)
            times.append(t)
            joint_angles_log.append(desired_joints)
            
            # Print status periodically
            if int(t / dt) % 100 == 0:
                print(f"Time: {t:.2f}s, Phase: {self.phase:.3f}, Swing leg: {self.swing_leg}")
        
        return times, joint_angles_log

def run_walking_lab():
    """
    Run the walking simulation lab
    """
    print("Setting up walking controller...")
    
    # Create a dummy robot model (in practice, this would interface with the actual robot)
    class DummyRobot:
        def __init__(self):
            pass
    
    robot_model = DummyRobot()
    walker = SimpleWalkingController(robot_model)
    
    print("Running walking simulation for 5 seconds...")
    times, joint_angles_log = walker.run_walking_simulation(duration=5.0, dt=0.02)
    
    print(f"Simulation complete. Generated {len(times)} time steps.")
    
    if joint_angles_log:
        print("Sample joint angles from first time step:")
        angles = joint_angles_log[0]
        for joint, angle in list(angles.items())[:5]:  # Show first 5 joints
            print(f"  {joint}: {angle:.3f} rad ({np.degrees(angle):.1f}°)")
    
    print("\nWalking controller lab complete!")

# Run the lab
run_walking_lab()
```

## Summary

This module provided a comprehensive exploration of humanoid robot development and kinematics, covering:

1. **Humanoid Robot Design**: Principles and considerations for creating human-like robots
2. **Forward Kinematics**: Calculating end-effector positions from joint angles
3. **Inverse Kinematics**: Determining joint angles for desired end-effector positions
4. **Bipedal Walking**: Algorithms and control systems for stable locomotion  
5. **Balance Control**: Methods for maintaining stability during dynamic movements
6. **Simulation**: Creating and testing humanoid robots in virtual environments

Students now understand the fundamentals of humanoid robot kinematics and control, preparing them for advanced work in humanoid robotics applications.