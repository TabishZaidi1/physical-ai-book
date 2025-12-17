# Humanoid Robot Kinematics: Forward and Inverse Kinematics

## Overview
This section focuses on the mathematical foundations of humanoid robot kinematics, covering both forward kinematics (FK) and inverse kinematics (IK). Students will learn how to calculate end-effector positions from joint angles (FK) and determine joint configurations from desired end-effector poses (IK).

## Learning Objectives
By the end of this section, students will be able to:
- Apply Denavit-Hartenberg (DH) parameters to model humanoid robot kinematic chains
- Calculate forward kinematics for humanoid robot limbs
- Implement analytical and numerical inverse kinematics methods
- Analyze singularities and workspace limitations
- Design control algorithms for kinematic chains

## Table of Contents
1. [Denavit-Hartenberg Parameters for Humanoid Robots](#denavit-hartenberg-parameters-for-humanoid-robots)
2. [Forward Kinematics in Humanoid Robots](#forward-kinematics-in-humanoid-robots)
3. [Analytical Inverse Kinematics Solutions](#analytical-inverse-kinematics-solutions)
4. [Numerical Inverse Kinematics Methods](#numerical-inverse-kinematics-methods)
5. [Jacobian-Based Methods](#jacobian-based-methods)
6. [Singularities and Workspace Analysis](#singularities-and-workspace-analysis)
7. [Hands-On: Implementing FK and IK for Humanoid Arms](#hands-on-implementing-fk-and-ik-for-humanoid-arms)

## Denavit-Hartenberg Parameters for Humanoid Robots

### Introduction to DH Convention

The Denavit-Hartenberg (DH) convention provides a systematic method to define coordinate systems on the links of a kinematic chain. For humanoid robots, this is essential for modeling both arms and legs consistently.

The DH parameters are defined as follows for each joint i:
- aᵢ: Link length (distance along xᵢ from zᵢ₋₁ to zᵢ)
- αᵢ: Link twist (angle between zᵢ₋₁ and zᵢ around xᵢ)
- dᵢ: Link offset (distance along zᵢ₋₁ from xᵢ₋₁ to xᵢ)
- θᵢ: Joint angle (angle between xᵢ₋₁ and xᵢ around zᵢ₋₁)

### DH Parameter Tables for Humanoid Limbs

#### Example: 7-DOF Humanoid Arm

```python
import numpy as np
import math

class DHParameterTable:
    """
    Class to store and manipulate DH parameter tables for humanoid robots
    """
    def __init__(self, name):
        self.name = name
        self.parameters = []  # List of [a, alpha, d, theta] for each joint
        self.joint_types = []  # 'R' for revolute, 'P' for prismatic
        self.joint_limits = []  # [(min, max), ...] for each joint
    
    def add_joint(self, a, alpha, d, theta, joint_type='R', limits=(-np.pi, np.pi)):
        """
        Add a joint to the DH parameter table
        """
        self.parameters.append([a, alpha, d, theta])
        self.joint_types.append(joint_type)
        self.joint_limits.append(limits)
    
    def get_transform_matrix(self, joint_idx, theta_override=None):
        """
        Calculate the transformation matrix for a specific joint
        """
        a, alpha, d, theta = self.parameters[joint_idx]
        
        if theta_override is not None and self.joint_types[joint_idx] == 'R':
            theta = theta_override
        
        # DH transformation matrix
        ct = math.cos(theta)
        st = math.sin(theta)
        ca = math.cos(alpha)
        sa = math.sin(alpha)
        
        T = np.array([
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0, sa, ca, d],
            [0, 0, 0, 1]
        ])
        
        return T
    
    def get_full_chain_transform(self, joint_angles):
        """
        Calculate the full transformation from base to end-effector
        """
        if len(joint_angles) != len(self.parameters):
            raise ValueError(f"Number of joint angles ({len(joint_angles)}) must match number of joints ({len(self.parameters)})")
        
        T_total = np.eye(4)  # Identity matrix
        
        for i, angle in enumerate(joint_angles):
            T_i = self.get_transform_matrix(i, angle)
            T_total = T_total @ T_i
        
        return T_total

def create_humanoid_arm_dh_table(side='left'):
    """
    Create DH parameter table for a 7-DOF humanoid arm
    Side: 'left' or 'right' - minor differences may exist
    """
    arm_dh = DHParameterTable(f"{side}_arm")
    
    # Joint 1: Shoulder Yaw (rotation about Z)
    arm_dh.add_joint(
        a=0.0,           # Link length
        alpha=-math.pi/2, # Link twist
        d=0.0,           # Link offset
        theta=0.0,       # Joint angle
        joint_type='R',
        limits=(-2.0, 2.0)  # Radians
    )
    
    # Joint 2: Shoulder Pitch (rotation about Y moved by first joint)
    arm_dh.add_joint(
        a=0.0,
        alpha=math.pi/2,
        d=0.0,
        theta=0.0,
        joint_type='R',
        limits=(-2.35, 1.57)  # -135 to 90 degrees
    )
    
    # Joint 3: Shoulder Roll (rotation about X)
    arm_dh.add_joint(
        a=0.15,  # Upper arm length
        alpha=0.0,
        d=0.0,
        theta=0.0,
        joint_type='R',
        limits=(-0.5, 3.0)  # Limited by mechanical constraints
    )
    
    # Joint 4: Elbow Pitch
    arm_dh.add_joint(
        a=0.0,
        alpha=-math.pi/2,
        d=0.0,
        theta=0.0,
        joint_type='R',
        limits=(-2.0, 0.0)  # Elbow bends forward
    )
    
    # Joint 5: Elbow Roll
    arm_dh.add_joint(
        a=0.35,  # Forearm length
        alpha=math.pi/2,
        d=0.0,
        theta=0.0,
        joint_type='R',
        limits=(-2.0, 2.0)
    )
    
    # Joint 6: Wrist Pitch
    arm_dh.add_joint(
        a=0.0,
        alpha=-math.pi/2,
        d=0.0,
        theta=0.0,
        joint_type='R',
        limits=(-2.0, 2.0)
    )
    
    # Joint 7: Wrist Roll
    arm_dh.add_joint(
        a=0.07,  # Hand offset
        alpha=0.0,
        d=0.0,
        theta=0.0,
        joint_type='R',
        limits=(-3.0, 3.0)  # Full rotation allowed
    )
    
    return arm_dh

def create_humanoid_leg_dh_table(side='left'):
    """
    Create DH parameter table for a humanoid leg
    6-DOF leg: hip (3DOF) + knee (1DOF) + ankle (2DOF)
    """
    leg_dh = DHParameterTable(f"{side}_leg")
    
    # Joint 1: Hip Yaw
    leg_dh.add_joint(
        a=0.0,
        alpha=0.0,
        d=0.0,
        theta=0.0,
        joint_type='R',
        limits=(-0.5, 0.5)
    )
    
    # Joint 2: Hip Roll
    leg_dh.add_joint(
        a=0.0,
        alpha=-math.pi/2,
        d=0.0,
        theta=0.0,
        joint_type='R',
        limits=(-0.4, 0.7)
    )
    
    # Joint 3: Hip Pitch
    leg_dh.add_joint(
        a=0.0,
        alpha=math.pi/2,
        d=-0.08,  # Offset for thigh length consideration
        theta=0.0,
        joint_type='R',
        limits=(-1.7, 0.5)
    )
    
    # Joint 4: Knee Pitch
    leg_dh.add_joint(
        a=0.0,
        alpha=-math.pi/2,
        d=-0.40,  # Thigh length
        theta=0.0,
        joint_type='R',
        limits=(0.0, 2.35)  # Knee extends forward
    )
    
    # Joint 5: Ankle Pitch
    leg_dh.add_joint(
        a=0.0,
        alpha=math.pi/2,
        d=-0.40,  # Shin length
        theta=0.0,
        joint_type='R',
        limits=(-0.6, 0.6)
    )
    
    # Joint 6: Ankle Roll
    leg_dh.add_joint(
        a=0.0,
        alpha=0.0,
        d=0.05,  # Foot offset from ankle
        theta=0.0,
        joint_type='R',
        limits=(-0.4, 0.4)
    )
    
    return leg_dh

def print_dh_table(dh_table):
    """
    Print the DH parameter table in a readable format
    """
    print(f"\nDH Parameter Table for {dh_table.name}:")
    print("Joint |   a (m)  |  α (rad)  |   d (m)  |  θ (rad)  | Type | Limits (rad)")
    print("-" * 70)
    
    for i, (params, j_type, limits) in enumerate(zip(dh_table.parameters, dh_table.joint_types, dh_table.joint_limits)):
        a, alpha, d, theta = params
        print(f"  {i+1}   | {a:8.3f} | {alpha:8.3f} | {d:8.3f} | {theta:8.3f} |  {j_type}   | [{limits[0]:6.3f}, {limits[1]:6.3f}]")

# Example usage
left_arm_dh = create_humanoid_arm_dh_table('left')
right_arm_dh = create_humanoid_arm_dh_table('right')
left_leg_dh = create_humanoid_leg_dh_table('left')
right_leg_dh = create_humanoid_leg_dh_table('right')

print_dh_table(left_arm_dh)
```

### DH Parameter Validation

When creating DH tables for humanoid robots, it's important to validate that the parameters are physically meaningful:

```python
def validate_dh_parameters(dh_table):
    """
    Validate DH parameters for a humanoid robot
    """
    issues = []
    
    for i, params in enumerate(dh_table.parameters):
        a, alpha, d, theta = params
        
        # Check for physical plausibility
        if abs(a) > 2.0:  # Unlikely to have links longer than 2 meters
            issues.append(f"Joint {i+1}: Unusually long link length (a={a:.3f}m)")
        
        if abs(d) > 1.5:  # Unlikely to have large offsets
            issues.append(f"Joint {i+1}: Unusually large link offset (d={d:.3f}m)")
        
        if abs(alpha) > 2*math.pi:  # Should be within reasonable range
            issues.append(f"Joint {i+1}: Unusual link twist (α={alpha:.3f} rad)")
    
    return issues

# Validate our DH tables
arm_issues = validate_dh_parameters(left_arm_dh)
leg_issues = validate_dh_parameters(left_leg_dh)

if arm_issues:
    print("\nIssues found in arm DH parameters:")
    for issue in arm_issues:
        print(f"  - {issue}")
else:
    print("\n✓ Arm DH parameters validated successfully")

if leg_issues:
    print("\nIssues found in leg DH parameters:")
    for issue in leg_issues:
        print(f"  - {issue}")
else:
    print("\n✓ Leg DH parameters validated successfully")
```

## Forward Kinematics in Humanoid Robots

### Mathematical Foundations

Forward kinematics (FK) involves calculating the position and orientation of the end-effector from known joint angles. The key equation is:

```
T_end_effector = T_0_to_1 * T_1_to_2 * ... * T_n-1_to_n
```

Where each T_i_to_i+1 is calculated using the DH parameters for joint i+1.

### Implementation for Humanoid Arms

```python
class ForwardKinematics:
    """
    Forward kinematics calculator for humanoid robots
    """
    def __init__(self, dh_table):
        self.dh_table = dh_table
        self.num_joints = len(dh_table.parameters)
    
    def calculate_fk(self, joint_angles):
        """
        Calculate forward kinematics for the entire chain
        Returns the full transformation matrix from base to end-effector
        """
        if len(joint_angles) != self.num_joints:
            raise ValueError(f"Expected {self.num_joints} joint angles, got {len(joint_angles)}")
        
        # Validate joint limits
        for i, (angle, limits) in enumerate(zip(joint_angles, self.dh_table.joint_limits)):
            if not (limits[0] <= angle <= limits[1]):
                print(f"Warning: Joint {i+1} angle {angle:.3f} outside limits [{limits[0]:.3f}, {limits[1]:.3f}]")
        
        # Calculate cumulative transformation
        T_total = np.eye(4)
        
        for i, angle in enumerate(joint_angles):
            T_i = self.dh_table.get_transform_matrix(i, angle)
            T_total = T_total @ T_i
        
        return T_total
    
    def get_link_poses(self, joint_angles):
        """
        Calculate poses for all intermediate links
        Useful for collision checking and visualization
        """
        if len(joint_angles) != self.num_joints:
            raise ValueError(f"Expected {self.num_joints} joint angles, got {len(joint_angles)}")
        
        poses = [np.eye(4)]  # Base frame is identity
        T_accumulated = np.eye(4)
        
        for i, angle in enumerate(joint_angles):
            T_i = self.dh_table.get_transform_matrix(i, angle)
            T_accumulated = T_accumulated @ T_i
            poses.append(T_accumulated.copy())
        
        return poses
    
    def extract_position_and_orientation(self, transform_matrix):
        """
        Extract position and orientation from a transformation matrix
        """
        position = transform_matrix[:3, 3]
        
        # Extract rotation matrix
        R = transform_matrix[:3, :3]
        
        # Calculate Euler angles (ZYX convention - commonly used in robotics)
        sy = math.sqrt(R[0,0]**2 + R[1,0]**2)
        singular = sy < 1e-6
        
        if not singular:
            x = math.atan2(R[2,1], R[2,2])
            y = math.atan2(-R[2,0], sy)
            z = math.atan2(R[1,0], R[0,0])
        else:
            x = math.atan2(-R[1,2], R[1,1])
            y = math.atan2(-R[2,0], sy)
            z = 0
        
        orientation = np.array([x, y, z])
        
        return position, orientation

def test_arm_fk():
    """
    Test forward kinematics for humanoid arm
    """
    # Create FK calculator for left arm
    fk_calculator = ForwardKinematics(left_arm_dh)
    
    # Test with neutral position (all joints at 0)
    neutral_angles = [0.0] * 7
    T_neutral = fk_calculator.calculate_fk(neutral_angles)
    
    pos_neutral, orient_neutral = fk_calculator.extract_position_and_orientation(T_neutral)
    
    print("Neutral position (all joints at 0):")
    print(f"  Position: [{pos_neutral[0]:.3f}, {pos_neutral[1]:.3f}, {pos_neutral[2]:.3f}] m")
    print(f"  Orientation (ZYX): [{orient_neutral[0]:.3f}, {orient_neutral[1]:.3f}, {orient_neutral[2]:.3f}] rad")
    
    # Test with bent elbow position
    bent_angles = [0.0, 0.0, 0.0, -math.pi/2, 0.0, 0.0, 0.0]  # Elbow bent 90 degrees
    T_bent = fk_calculator.calculate_fk(bent_angles)
    
    pos_bent, orient_bent = fk_calculator.extract_position_and_orientation(T_bent)
    
    print("\nBent elbow position:")
    print(f"  Position: [{pos_bent[0]:.3f}, {pos_bent[1]:.3f}, {pos_bent[2]:.3f}] m")
    print(f"  Orientation (ZYX): [{orient_bent[0]:.3f}, {orient_bent[1]:.3f}, {orient_bent[2]:.3f}] rad")
    
    # Get intermediate link poses
    link_poses = fk_calculator.get_link_poses(bent_angles)
    
    print(f"\nIntermediate link positions (for elbow position):")
    print(f"  Joint 4 (elbow): [{link_poses[4][0,3]:.3f}, {link_poses[4][1,3]:.3f}, {link_poses[4][2,3]:.3f}] m")

test_arm_fk()
```

### Visualization of Forward Kinematics

```python
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def visualize_arm_configuration(joint_angles, dh_table, title="Humanoid Arm Configuration"):
    """
    Visualize the arm configuration in 3D
    """
    fk_calc = ForwardKinematics(dh_table)
    link_poses = fk_calc.get_link_poses(joint_angles)
    
    # Extract positions for each joint
    joint_positions = []
    for pose in link_poses:
        joint_positions.append(pose[:3, 3])
    
    positions = np.array(joint_positions)
    
    # Create 3D plot
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot the arm links
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 
            'o-', linewidth=3, markersize=8, label='Arm Links')
    
    # Plot each joint
    for i, pos in enumerate(positions):
        ax.scatter(pos[0], pos[1], pos[2], s=100, label=f'J{i}')
        ax.text(pos[0], pos[1], pos[2], f'  J{i}', fontsize=10)
    
    # Label the end-effector
    end_pos = positions[-1]
    ax.scatter(end_pos[0], end_pos[1], end_pos[2], s=200, c='red', label='End-Effector')
    ax.text(end_pos[0], end_pos[1], end_pos[2], '  EE', fontsize=12, color='red')
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(title)
    ax.legend()
    
    # Set equal aspect ratio
    max_range = np.array([positions[:,0].max()-positions[:,0].min(), 
                          positions[:,1].max()-positions[:,1].min(),
                          positions[:,2].max()-positions[:,2].min()]).max() / 2.0
    
    mid_x = (positions[:,0].max()+positions[:,0].min()) * 0.5
    mid_y = (positions[:,1].max()+positions[:,1].min()) * 0.5
    mid_z = (positions[:,2].max()+positions[:,2].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plt.grid(True)
    plt.show()

def compare_arm_positions():
    """
    Compare different arm positions using visualization
    """
    test_angles_1 = [0.1, 0.2, 0.3, -0.4, 0.5, -0.2, 0.1]
    test_angles_2 = [-0.3, 0.8, -0.2, -1.0, 0.4, 0.3, -0.5]
    
    print("Visualizing arm configuration 1...")
    visualize_arm_configuration(test_angles_1, left_arm_dh, "Arm Configuration 1")
    
    print("Visualizing arm configuration 2...")
    visualize_arm_configuration(test_angles_2, left_arm_dh, "Arm Configuration 2")

# Uncomment to run visualization
# compare_arm_positions()
```

## Analytical Inverse Kinematics Solutions

### Overview of Analytical IK

Analytical inverse kinematics provides closed-form solutions for specific robot configurations. While general solutions don't exist for all kinematic chains, certain arm configurations (like 6-DOF or 7-DOF with specific kinematic arrangements) do have analytical solutions.

### Geometric Approach for Humanoid Arms

Most humanoid arms have a specific geometric arrangement that allows for analytical solutions:

```python
class AnalyticalInverseKinematics:
    """
    Analytical inverse kinematics solver for anthropomorphic arms
    Assumes shoulder (3DOF) + elbow (1DOF) + wrist (2DOF) configuration
    """
    def __init__(self, dh_table):
        self.dh_table = dh_table
    
    def solve_analytical_7dof_arm(self, target_pose, initial_guess=[0.0]*7, elbow_sign=1):
        """
        Analytical solution for 7-DOF arm with anthropomorphic configuration.
        
        The approach:
        1. Determine elbow position from target and shoulder position
        2. Solve for first 3 joints (shoulder) to position elbow
        3. Solve for elbow joint angle
        4. Solve for wrist joints to achieve target orientation
        5. Use 7th DOF to optimize configuration
        """
        # Extract target position and orientation
        target_pos = target_pose[:3, 3]
        target_rot = target_pose[:3, :3]
        
        # Get DH parameters
        dh_params = self.dh_table.parameters
        a2 = dh_params[2][0]  # Upper arm length
        a3 = dh_params[4][0]  # Forearm length
        
        # Calculate desired wrist position (for 6-DOF equivalent)
        # Wrist position = target_pos - offset_along_tool_z * tool_orientation[:,2]
        # For now, assume tool frame is same as target frame
        wrist_pos = target_pos.copy()
        
        # For anthropomorphic arm, we can position the wrist at a known location
        # relative to the end-effector pose to ensure solvability
        
        # However, for a true 7-DOF solution, we need to specify an elbow position
        # This is often done by specifying a preference for the elbow location
        
        # For demonstration, we'll use a simplified approach:
        # Assume we want to reach with a particular elbow configuration
        # Calculate elbow position based on reaching direction
        shoulder_pos = np.array([0, 0, 0])  # Base position
        
        # Vector from shoulder to target
        target_vec = target_pos - shoulder_pos
        
        # Calculate elbow position based on geometric constraints
        # We'll use the fact that elbow, shoulder, and wrist should form a triangle
        target_distance = np.linalg.norm(target_vec)
        
        # Check if target is reachable
        arm_length = a2 + a3  # Upper arm + forearm
        if target_distance > arm_length:
            print(f"Target is unreachable! Arm length: {arm_length:.3f}, distance: {target_distance:.3f}")
            # Return approximate solution or closest we can get
            direction = target_vec / target_distance
            target_pos = shoulder_pos + direction * arm_length * 0.95  # 95% of max reach
            target_distance = 0.95 * arm_length
        
        # Calculate elbow position using geometric construction
        # For a given target position, there are multiple solutions
        # We'll select a preferred configuration
        
        # Simplified approach: calculate elbow position that forms an isosceles triangle
        # with shoulder and wrist, positioned in a preferred direction
        if target_distance < abs(a2 - a3):
            # Target is too close, cannot reach with normal arm configuration
            print("Target is too close! Cannot form proper triangle.")
            return None
        
        # Calculate the angle at shoulder in the triangle formed by shoulder-elbow-wrist
        cos_shoulder_elbow_angle = (a2**2 + a3**2 - target_distance**2) / (2 * a2 * a3)
        cos_shoulder_elbow_angle = np.clip(cos_shoulder_elbow_angle, -1, 1)  # Clamp to valid range
        shoulder_elbow_angle = np.arccos(cos_shoulder_elbow_angle)
        
        # The internal angle at the elbow = π - shoulder_elbow_angle
        elbow_internal_angle = np.pi - shoulder_elbow_angle
        
        # Calculate elbow position relative to shoulder to target direction
        # This is a simplification - in practice, more sophisticated methods are used
        target_unit = target_vec / target_distance if target_distance > 0 else np.array([1, 0, 0])
        
        # For a more realistic solution, we'd incorporate the elbow sign parameter
        # and possibly additional constraints
        
        # For now, calculate a basic geometric solution
        # Project elbow position in a plane
        # We'll use a simple approach: position elbow in a plane perpendicular to
        # the vector from shoulder to target, but offset to one side
        
        # Create two perpendicular vectors to the target direction
        if abs(target_unit[2]) < 0.9:  # Not pointing mostly vertically
            helper_vec = np.array([0, 0, 1])  # Z-axis
        else:
            helper_vec = np.array([1, 0, 0])  # X-axis
        
        perp1 = np.cross(target_unit, helper_vec)
        perp1 = perp1 / np.linalg.norm(perp1)
        perp2 = np.cross(target_unit, perp1)
        perp2 = perp2 / np.linalg.norm(perp2)
        
        # Calculate elbow position in the plane perpendicular to target direction
        # For simplicity, we'll position elbow at a 45-degree angle in the plane
        elbow_angle = np.pi / 4  # 45 degrees
        elbow_radius = a2 * 0.7  # 70% of upper arm length for elbow positioning
        
        elbow_offset = elbow_radius * (np.cos(elbow_angle) * perp1 + np.sin(elbow_angle) * perp2)
        elbow_pos = shoulder_pos + a2 * target_unit * 0.5 + elbow_offset  # Rough positioning
        
        # Now solve for shoulder joints to position elbow at elbow_pos
        shoulder_solution = self._solve_shoulder_joints(shoulder_pos, elbow_pos)
        
        if shoulder_solution is None:
            print("Could not find shoulder joint solution")
            return None
        
        # With elbow positioned, find elbow joint angle
        # Use law of cosines in the arm triangle
        shoulder_to_elbow = elbow_pos - shoulder_pos
        elbow_to_wrist = target_pos - elbow_pos  # Simplified - wrist at target
        
        # Calculate elbow angle
        l1 = np.linalg.norm(shoulder_to_elbow)  # Measured upper arm length with positioning error
        l2 = np.linalg.norm(elbow_to_wrist)    # Measured forearm length with positioning error
        l3 = target_distance                   # Distance from shoulder to target
        
        # Use law of cosines: c² = a² + b² - 2ab*cos(C)
        # To find angle at elbow: cos(elbow_angle) = (l1² + l2² - l3²) / (2*l1*l2)
        cos_elbow = (l1**2 + l2**2 - l3**2) / (2 * l1 * l2)
        cos_elbow = np.clip(cos_elbow, -1, 1)
        elbow_angle = np.arccos(cos_elbow)
        
        # The joint angle for the elbow is π - elbow_internal_angle
        elbow_joint_angle = np.pi - elbow_angle
        
        # Remaining joints for wrist orientation
        # With 7 DOF, we have extra freedom to optimize something
        # For now, we'll distribute the orientation requirements
        
        # Calculate required wrist orientation
        # This is complex - for now, we'll use a simplified approach
        wrist_joints = [0.0, 0.0, 0.0]  # Placeholder
        
        # Combine all joint angles
        solution = [
            shoulder_solution[0],  # Shoulder yaw
            shoulder_solution[1],  # Shoulder pitch  
            shoulder_solution[2],  # Shoulder roll
            elbow_joint_angle,     # Elbow pitch
        ] + wrist_joints
        
        # Extend to 7 DOF (for now, just add zeros or use the 7th DOF for redundancy resolution)
        if len(solution) < 7:
            solution.extend([0.0] * (7 - len(solution)))
        
        return solution
    
    def _solve_shoulder_joints(self, shoulder_pos, elbow_pos):
        """
        Solve for the first 3 shoulder joints to position elbow at given location
        """
        # Vector from shoulder to elbow
        elbow_vec = elbow_pos - shoulder_pos
        
        # Calculate joint angles using inverse geometry
        # Shoulder yaw (rotation about z-axis)
        shoulder_yaw = np.arctan2(elbow_vec[1], elbow_vec[0])
        
        # Project to YZ plane for pitch calculation
        r_proj = np.sqrt(elbow_vec[0]**2 + elbow_vec[1]**2)
        
        if r_proj < 1e-6:  # Elbow is essentially on z-axis
            shoulder_pitch = np.arctan2(elbow_vec[2], 0.1)  # Avoid division by zero
        else:
            shoulder_pitch = np.arctan2(elbow_vec[2], r_proj)
        
        # Shoulder roll calculation
        # This is simplification - in practice, roll may need to achieve a specific orientation
        shoulder_roll = 0.0  # Will adjust based on wrist orientation requirements
        
        return [shoulder_yaw, shoulder_pitch, shoulder_roll]
    
    def solve_analytical_6dof_arm(self, target_pose):
        """
        Analytical solution for 6-DOF arm (more common and well-established)
        Solves for PUMA-like geometry or similar anthropomorphic arrangement
        """
        # Extract position and rotation
        px, py, pz = target_pose[:3, 3]
        
        # Extract rotation matrix
        R = target_pose[:3, :3]
        
        # For a 6-DOF arm with intersecting wrist joints (spherical wrist),
        # we can decouple position and orientation kinematics
        
        # Step 1: Calculate wrist center position (where last 3 joint axes intersect)
        # This requires knowing the wrist offset (a6 from DH parameters)
        # For a simple example, assume wrist offset length is 0.07m
        d6 = self.dh_table.parameters[5][2]  # d parameter of last joint
        wrist_offset = np.array([0, 0, d6])  # In wrist frame
        
        # Rotate wrist offset to world frame using target orientation
        rotated_offset = R @ wrist_offset
        wx = px - rotated_offset[0]
        wy = py - rotated_offset[1]
        wz = pz - rotated_offset[2]
        
        # Step 2: Solve first 3 joints for wrist center position (position kinematics)
        solution = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # Initialize solution
        
        # Joint 1 (shoulder yaw)
        theta1 = math.atan2(wy, wx)
        
        # Joint 3 (elbow pitch) - law of cosines
        # a2, a3 are link lengths (shoulder-to-elbow, elbow-to-wrist)
        a2 = self.dh_table.parameters[2][0]
        a3 = self.dh_table.parameters[4][0]
        
        # Calculate distance from shoulder to wrist center
        r = math.sqrt(wx**2 + wy**2)
        D = (r**2 + (wz)**2 - a2**2 - a3**2) / (2*a2*a3)
        
        # Check if reachable
        if abs(D) > 1.0:
            print(f"Target not reachable: D = {D}")
            if D > 1.0:
                D = 0.99  # Bring to reachable range
            else:
                D = -0.99
        
        theta3 = math.atan2(math.sqrt(1 - D**2), D)  # Two solutions possible
        
        # Joint 2 (shoulder pitch)
        psi = math.atan2(wz, r)
        phi = math.atan2(a3 * math.sin(theta3), a2 + a3 * math.cos(theta3))
        theta2 = psi - phi
        
        # Step 3: Solve last 3 joints for end-effector orientation (orientation kinematics)
        # Create transformation matrix for first 3 joints
        T01 = self.dh_table.get_transform_matrix(0, theta1)
        T12 = self.dh_table.get_transform_matrix(1, theta2) 
        T23 = self.dh_table.get_transform_matrix(2, theta3)
        T03 = T01 @ T12 @ T23
        
        # Calculate rotation matrix from frame 3 to 6
        R03 = T03[:3, :3]
        R36 = R03.T @ R
        
        # Extract last 3 joint angles
        if abs(R36[2, 0]) < 0.99999:
            # Non-singular case
            theta5 = math.atan2(math.sqrt(R36[0, 2]**2 + R36[1, 2]**2), R36[2, 2])
            theta4 = math.atan2(R36[1, 2], R36[0, 2])
            theta6 = math.atan2(R36[2, 1], -R36[2, 0])
        else:
            # Singular case
            theta5 = math.atan2(0, R36[2, 2])
            theta4 = 0
            theta6 = math.atan2(-R36[1, 0], R11 := R36[0, 0])  # Use walrus operator for temporary assignment
            # Actually, we need to handle the singularity properly
            if R36[2, 0] > 0:
                theta4 = 0
                theta6 = math.atan2(-R36[0, 1], R36[1, 1])
            else:
                theta4 = math.pi
                theta6 = math.atan2(R36[0, 1], -R36[1, 1])
        
        solution = [theta1, theta2, theta3, theta4, theta5, theta6]
        
        return solution

def test_analytical_ik():
    """
    Test analytical inverse kinematics solutions
    """
    print("Testing analytical IK for 6-DOF arm approximation...")
    
    # Create a 6-axis version of our arm for testing
    dh_6dof = DHParameterTable("arm_6dof")
    # Use first 6 joints of our 7-DOF arm
    for i in range(6):
        dh_6dof.add_joint(*left_arm_dh.parameters[i], joint_type=left_arm_dh.joint_types[i])
    
    analytical_ik = AnalyticalInverseKinematics(dh_6dof)
    
    # Define some targets
    # First, get a valid position using FK
    original_angles = [0.1, -0.5, 0.3, -0.8, 0.4, -0.2]
    fk_calc = ForwardKinematics(dh_6dof)
    target_pose = fk_calc.calculate_fk(original_angles)
    
    print(f"Original angles: {[f'{a:.3f}' for a in original_angles]}")
    pos, orient = fk_calc.extract_position_and_orientation(target_pose)
    print(f"Target position: [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]")
    print(f"Target orientation: [{orient[0]:.3f}, {orient[1]:.3f}, {orient[2]:.3f}]")
    
    # Solve IK
    ik_solution = analytical_ik.solve_analytical_6dof_arm(target_pose)
    
    if ik_solution:
        print(f"IK solution: {[f'{a:.3f}' for a in ik_solution]}")
        
        # Verify with FK
        fk_verify = fk_calc.calculate_fk(ik_solution)
        pos_verify, orient_verify = fk_calc.extract_position_and_orientation(fk_verify)
        
        print(f"Verification position: [{pos_verify[0]:.3f}, {pos_verify[1]:.3f}, {pos_verify[2]:.3f}]")
        print(f"Verification orientation: [{orient_verify[0]:.3f}, {orient_verify[1]:.3f}, {orient_verify[2]:.3f}]")
        
        # Calculate errors
        pos_error = np.linalg.norm(pos - pos_verify)
        orient_error = np.linalg.norm(orient - orient_verify)
        
        print(f"Position error: {pos_error:.6f} m")
        print(f"Orientation error: {orient_error:.6f} rad")
    else:
        print("No solution found")

test_analytical_ik()
```

## Numerical Inverse Kinematics Methods

### Jacobian-Based Inverse Kinematics

When analytical solutions are not feasible, numerical methods provide robust alternatives:

```python
class NumericalInverseKinematics:
    """
    Numerical inverse kinematics using Jacobian-based methods
    """
    def __init__(self, dh_table, step_size=0.01, tolerance=1e-4, max_iterations=1000):
        self.dh_table = dh_table
        self.step_size = step_size
        self.tolerance = tolerance
        self.max_iterations = max_iterations
    
    def jacobian_transpose_method(self, target_pose, initial_angles, weights=None):
        """
        Solve IK using Jacobian transpose method
        """
        current_angles = np.array(initial_angles, dtype=float)
        fk_calc = ForwardKinematics(self.dh_table)
        
        for iteration in range(self.max_iterations):
            # Calculate current end-effector pose
            current_pose = fk_calc.calculate_fk(current_angles)
            current_pos, current_orient = fk_calc.extract_position_and_orientation(current_pose)
            
            # Extract target position and orientation
            target_pos = target_pose[:3, 3]
            target_orient = self.rotation_matrix_to_euler(target_pose[:3, :3])
            
            # Calculate errors
            pos_error = target_pos - current_pos
            orient_error = target_orient - current_orient
            
            # Combined error [dx, dy, dz, rx, ry, rz]
            error = np.concatenate([pos_error, orient_error])
            
            # Check convergence
            error_norm = np.linalg.norm(error)
            if error_norm < self.tolerance:
                print(f"Converged after {iteration} iterations with error {error_norm:.6f}")
                return current_angles
            
            # Calculate Jacobian
            J = self.calculate_geometric_jacobian(current_angles)
            
            # Apply joint limits weighting if provided
            if weights is not None:
                weighted_J = J * weights
            else:
                weighted_J = J
            
            # Update joint angles using Jacobian transpose
            delta_thetas = self.step_size * weighted_J.T @ error
            current_angles += delta_thetas
            
            # Apply joint limits
            for i, (angle, limits) in enumerate(zip(current_angles, self.dh_table.joint_limits)):
                current_angles[i] = np.clip(angle, limits[0], limits[1])
        
        print(f"Did not converge after {self.max_iterations} iterations. Error: {error_norm:.6f}")
        return current_angles
    
    def jacobian_pseudoinverse_method(self, target_pose, initial_angles, alpha=0.1):
        """
        Solve IK using Jacobian pseudoinverse method
        Better for redundant robots and handles singularities better
        """
        current_angles = np.array(initial_angles, dtype=float)
        fk_calc = ForwardKinematics(self.dh_table)
        
        for iteration in range(self.max_iterations):
            # Calculate current end-effector pose
            current_pose = fk_calc.calculate_fk(current_angles)
            current_pos, current_orient = fk_calc.extract_position_and_orientation(current_pose)
            
            # Extract target position and orientation
            target_pos = target_pose[:3, 3]
            target_orient = self.rotation_matrix_to_euler(target_pose[:3, :3])
            
            # Calculate errors
            pos_error = target_pos - current_pos
            orient_error = target_orient - current_orient
            error = np.concatenate([pos_error, orient_error])
            
            # Check convergence
            error_norm = np.linalg.norm(error)
            if error_norm < self.tolerance:
                print(f"Pseudoinverse converged after {iteration} iterations with error {error_norm:.6f}")
                return current_angles
            
            # Calculate Jacobian
            J = self.calculate_geometric_jacobian(current_angles)
            
            # Damped least squares (Levenberg-Marquardt) to handle singularities
            I = np.eye(J.shape[1])
            JJT = J @ J.T
            lambda_sq = alpha**2
            damped_inverse = J.T @ np.linalg.inv(JJT + lambda_sq * I)
            
            # Update joint angles
            delta_thetas = damped_inverse @ error
            current_angles += self.step_size * delta_thetas
            
            # Apply joint limits
            for i, (angle, limits) in enumerate(zip(current_angles, self.dh_table.joint_limits)):
                current_angles[i] = np.clip(angle, limits[0], limits[1])
        
        print(f"Pseudoinverse did not converge after {self.max_iterations} iterations. Error: {error_norm:.6f}")
        return current_angles
    
    def calculate_geometric_jacobian(self, joint_angles):
        """
        Calculate geometric Jacobian matrix
        J = [Jv; Jw] where Jv relates joint velocities to linear velocity
        and Jw relates joint velocities to angular velocity
        """
        n = len(joint_angles)
        J = np.zeros((6, n))  # 6DOF task space, n joint space
        
        fk_calc = ForwardKinematics(self.dh_table)
        link_poses = fk_calc.get_link_poses(joint_angles)
        
        # End-effector position and orientation
        end_effector_pose = link_poses[-1]
        end_pos = end_effector_pose[:3, 3]
        
        # Calculate Jacobian columns for each joint
        for i in range(n):
            # Get transformation from base to joint i
            joint_pose = link_poses[i]
            joint_pos = joint_pose[:3, 3]
            
            # Calculate z-axis of joint i in base frame
            z_i = joint_pose[:3, 2]  # Third column is z-axis
            
            # Calculate position vector from joint i to end-effector
            r_ie = end_pos - joint_pos
            
            # Linear velocity component: Jv_i = z_i × r_ie
            J[:3, i] = np.cross(z_i, r_ie)
            
            # Angular velocity component: Jw_i = z_i
            J[3:, i] = z_i
        
        return J
    
    def rotation_matrix_to_euler(self, R):
        """
        Convert rotation matrix to Euler angles (ZYX convention)
        """
        # Check for gimbal lock
        sy = math.sqrt(R[0,0]**2 + R[1,0]**2)
        singular = sy < 1e-6
        
        if not singular:
            x = math.atan2(R[2,1], R[2,2])
            y = math.atan2(-R[2,0], sy)
            z = math.atan2(R[1,0], R[0,0])
        else:
            x = math.atan2(-R[1,2], R[1,1])
            y = math.atan2(-R[2,0], sy)
            z = 0
        
        return np.array([x, y, z])

def test_numerical_ik():
    """
    Test numerical inverse kinematics methods
    """
    print("Testing numerical IK methods...")
    
    # Create target pose using FK with known angles
    fk_calc = ForwardKinematics(left_arm_dh)
    original_angles = [0.2, -0.3, 0.4, -0.7, 0.3, -0.2, 0.1]
    target_pose = fk_calc.calculate_fk(original_angles)
    
    print(f"Target pose generated from angles: {[f'{a:.3f}' for a in original_angles]}")
    pos, orient = fk_calc.extract_position_and_orientation(target_pose)
    print(f"Target position: [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]")
    
    # Test Jacobian transpose method
    numerical_ik = NumericalInverseKinematics(left_arm_dh)
    
    # Start from different initial angles
    initial_guess = [0.0] * 7
    
    print("\nTesting Jacobian Transpose Method:")
    sol1 = numerical_ik.jacobian_transpose_method(target_pose, initial_guess.copy())
    print(f"Solution: {[f'{a:.3f}' for a in sol1]}")
    
    # Verify solution
    fk_result1 = fk_calc.calculate_fk(sol1)
    pos1, orient1 = fk_calc.extract_position_and_orientation(fk_result1)
    err1_pos = np.linalg.norm(pos - pos1)
    print(f"Position error: {err1_pos:.6f} m")
    
    print("\nTesting Jacobian Pseudoinverse Method:")
    sol2 = numerical_ik.jacobian_pseudoinverse_method(target_pose, initial_guess.copy())
    print(f"Solution: {[f'{a:.3f}' for a in sol2]}")
    
    # Verify solution
    fk_result2 = fk_calc.calculate_fk(sol2)
    pos2, orient2 = fk_calc.extract_position_and_orientation(fk_result2)
    err2_pos = np.linalg.norm(pos - pos2)
    print(f"Position error: {err2_pos:.6f} m")

test_numerical_ik()
```

### Cyclic Coordinate Descent (CCD)

Another popular numerical method is Cyclic Coordinate Descent:

```python
class CCDSolver:
    """
    Cyclic Coordinate Descent (CCD) inverse kinematics solver
    Particularly good for long kinematic chains like tentacles or humanoid arms
    """
    def __init__(self, dh_table, tolerance=1e-4, max_iterations=200):
        self.dh_table = dh_table
        self.tolerance = tolerance
        self.max_iterations = max_iterations
    
    def solve_ccd(self, target_position, initial_angles, end_effector_link=-1):
        """
        Solve IK using Cyclic Coordinate Descent
        target_position: desired end-effector position (3D vector)
        initial_angles: initial joint configuration
        end_effector_link: index of end-effector link (default -1 means last link)
        """
        joint_angles = np.array(initial_angles, dtype=float)
        fk_calc = ForwardKinematics(self.dh_table)
        
        for iteration in range(self.max_iterations):
            # Calculate current end-effector position
            link_poses = fk_calc.get_link_poses(joint_angles)
            current_pos = link_poses[end_effector_link][:3, 3]
            
            # Calculate error
            error = target_position - current_pos
            error_norm = np.linalg.norm(error)
            
            if error_norm < self.tolerance:
                print(f"CCD converged after {iteration} iterations. Error: {error_norm:.6f}")
                return joint_angles
            
            # Iterate through joints from tip to base (excluding base joint)
            # For each joint, rotate the end-effector towards the target
            for i in range(len(joint_angles) - 1, -1, -1):
                # Calculate current position of current joint 
                joint_pos = link_poses[i][:3, 3]
                
                # Calculate vectors from joint to current end-effector and target
                vec_to_current = current_pos - joint_pos
                vec_to_target = target_position - joint_pos
                
                # Normalize vectors
                vec_to_current_norm = np.linalg.norm(vec_to_current)
                vec_to_target_norm = np.linalg.norm(vec_to_target)
                
                if vec_to_current_norm < 1e-6 or vec_to_target_norm < 1e-6:
                    # Skip if too close to avoid division by zero
                    continue
                
                vec_to_current /= vec_to_current_norm
                vec_to_target /= vec_to_target_norm
                
                # Calculate rotation axis (cross product of two vectors)
                rotation_axis = np.cross(vec_to_current, vec_to_target)
                rotation_axis_norm = np.linalg.norm(rotation_axis)
                
                if rotation_axis_norm < 1e-6:
                    # Vectors are parallel, no rotation needed about this joint
                    continue
                
                rotation_axis /= rotation_axis_norm
                
                # Calculate angle between vectors
                cos_angle = np.clip(np.dot(vec_to_current, vec_to_target), -1, 1)
                angle = np.arccos(cos_angle)
                
                # Calculate joint's z-axis in world coordinates
                joint_pose = link_poses[i]
                joint_z_axis = joint_pose[:3, 2]  # Third column is z-axis
                
                # Project rotation axis onto joint's axis of rotation
                # For revolute joints, this is usually the z-axis
                joint_axis = joint_z_axis
                
                # Calculate how much the joint's axis contributes to the needed rotation
                # For a revolute joint rotating about its z-axis, find the component
                # of the desired rotation axis around this joint's axis
                proj_onto_joint = np.dot(rotation_axis, joint_axis)
                
                # Limit the rotation amount to avoid violent movements
                step_size = min(angle, 0.1)  # Max 0.1 radians per iteration per joint
                
                # Add the calculated rotation to the joint
                joint_angles[i] += step_size * proj_onto_joint * np.sign(np.dot(rotation_axis, joint_axis))
                
                # Apply joint limits
                joint_angles[i] = np.clip(
                    joint_angles[i], 
                    self.dh_table.joint_limits[i][0], 
                    self.dh_table.joint_limits[i][1]
                )
                
                # Update link poses to reflect the new joint angle
                # We need to recalculate from current joint onwards
                link_poses = fk_calc.get_link_poses(joint_angles)
                current_pos = link_poses[end_effector_link][:3, 3]
    
        print(f"CCD did not converge after {self.max_iterations} iterations. Error: {error_norm:.6f}")
        return joint_angles

def test_ccd_solver():
    """
    Test the CCD inverse kinematics solver
    """
    print("Testing CCD (Cyclic Coordinate Descent) solver...")
    
    # Create target position using FK with known angles
    fk_calc = ForwardKinematics(left_arm_dh)
    original_angles = [0.1, -0.4, 0.2, -0.9, 0.3, -0.1, 0.05]
    target_pose = fk_calc.calculate_fk(original_angles)
    target_pos = target_pose[:3, 3]
    
    print(f"Target position: [{target_pos[0]:.3f}, {target_pos[1]:.3f}, {target_pos[2]:.3f}]")
    
    # Test CCD solver
    ccd_solver = CCDSolver(left_arm_dh)
    initial_angles = [0.0] * 7
    
    solution = ccd_solver.solve_ccd(target_pos, initial_angles)
    print(f"CCD Solution: {[f'{a:.3f}' for a in solution]}")
    
    # Verify solution
    final_pose = fk_calc.calculate_fk(solution)
    final_pos = final_pose[:3, 3]
    verification_error = np.linalg.norm(target_pos - final_pos)
    print(f"Verification error: {verification_error:.6f} m")

test_ccd_solver()
```

## Jacobian-Based Methods

### Advanced Jacobian Techniques

The Jacobian matrix is fundamental to many robot control and trajectory generation methods:

```python
class AdvancedJacobianMethods:
    """
    Advanced techniques using Jacobian matrices
    """
    def __init__(self, dh_table):
        self.dh_table = dh_table
    
    def calculate_damped_least_squares(self, joint_angles, damping_factor=0.01):
        """
        Calculate damped least squares inverse of Jacobian
        Helps with singularities
        """
        J = self.calculate_jacobian(joint_angles)
        
        # J# = J^T * (J * J^T + λ² * I)^(-1)
        JT = J.T
        JJT = J @ JT
        I = np.eye(JJT.shape[0])
        
        damped_inverse = JT @ np.linalg.inv(JJT + damping_factor**2 * I)
        
        return damped_inverse
    
    def calculate_manipulability(self, joint_angles):
        """
        Calculate manipulability measure at given configuration
        Good measure of how well-conditioned the kinematic configuration is
        """
        J = self.calculate_jacobian(joint_angles)
        
        # Manipulability ellipsoid is defined by J * J^T
        # Manipulability measure: w = sqrt(det(J * J^T))
        # For non-square Jacobians, use: w = sqrt(det(J^T * J)) if J is m×n with m ≥ n
        # Or: w = sqrt(det(J * J^T)) if J is m×n with m ≤ n
        # For redundant robots, J is typically m×n with m < n
        # Use: w = sqrt(det(J * J^T))
        
        if J.shape[0] <= J.shape[1]:  # More joints than task space DOF
            JJT = J @ J.T
        else:  # More task space DOF than joints
            JJT = J.T @ J
            
        det_value = np.linalg.det(JJT)
        
        if det_value < 0:
            # This indicates a problem with the Jacobian
            # Return 0 indicating very poor manipulability
            return 0.0
        
        manipulability = np.sqrt(det_value)
        return manipulability
    
    def calculate_condition_number(self, joint_angles):
        """
        Calculate condition number of Jacobian
        Indicates how close to singular the configuration is
        """
        J = self.calculate_jacobian(joint_angles)
        
        # Condition number is ratio of max to min singular values
        s = np.linalg.svd(J, compute_uv=False)
        if len(s) == 0:
            return float('inf')
        
        # Avoid division by zero
        if s[-1] < 1e-10:
            return float('inf')
        
        condition_number = s[0] / s[-1]
        return condition_number
    
    def calculate_null_space_projection(self, joint_angles):
        """
        Calculate null space projection matrix
        Project joint velocities to maintain current end-effector motion
        while optimizing secondary objectives
        """
        J = self.calculate_jacobian(joint_angles)
        
        # P = I - J# * J where J# is the pseudoinverse of J
        # This projects any vector into the null space of J
        I = np.eye(J.shape[1])  # Identity in joint space
        
        # Calculate pseudoinverse using SVD for stability
        U, s, Vt = np.linalg.svd(J, full_matrices=False)
        # Create diagonal matrix for inverse
        s_inv = np.zeros_like(s)
        s_inv[s > 1e-10] = 1.0 / s[s > 1e-10]  # Threshold to avoid division by tiny numbers
        J_pinv = Vt.T @ np.diag(s_inv) @ U.T
        
        # Null space projection
        null_proj = I - J_pinv @ J
        
        return null_proj
    
    def calculate_jacobian(self, joint_angles):
        """
        Calculate geometric Jacobian matrix
        """
        n = len(joint_angles)
        J = np.zeros((6, n))  # 6 DOF in task space
        
        fk_calc = ForwardKinematics(self.dh_table)
        link_poses = fk_calc.get_link_poses(joint_angles)
        
        # End-effector position
        end_pos = link_poses[-1][:3, 3]
        
        # Calculate each column of the Jacobian
        for i in range(n):
            # Joint position and axis
            joint_pos = link_poses[i][:3, 3]
            joint_axis = link_poses[i][:3, 2]  # z-axis of joint frame
            
            # Vector from joint to end-effector
            r = end_pos - joint_pos
            
            # Linear velocity component: Jv_i = z_i × r
            J[:3, i] = np.cross(joint_axis, r)
            
            # Angular velocity component: Jw_i = z_i
            J[3:, i] = joint_axis
        
        return J
    
    def redundancy_resolution(self, joint_angles, task_velocity, secondary_task_gradient=None, weight=0.1):
        """
        Resolve redundancy using null-space motion
        task_velocity: desired end-effector velocity
        secondary_task_gradient: gradient of secondary objective function
        """
        J = self.calculate_jacobian(joint_angles)
        
        # Calculate minimum norm solution
        U, s, Vt = np.linalg.svd(J, full_matrices=False)
        s_inv = np.zeros_like(s)
        s_inv[s > 1e-10] = 1.0 / s[s > 1e-10]
        J_pinv = Vt.T @ np.diag(s_inv) @ U.T
        
        # Minimum norm joint velocity
        qdot_min_norm = J_pinv @ task_velocity
        
        if secondary_task_gradient is not None:
            # Add null space motion to optimize secondary objective
            # J_dot_q = v_task => q_dot = J# * v_task + (I - J# * J) * z
            # where z is chosen to optimize secondary objective
            
            # Calculate null space projection
            null_proj = self.calculate_null_space_projection(joint_angles)
            
            # Choose z to move in direction of negative gradient of secondary objective
            z = -weight * secondary_task_gradient
            
            # Final joint velocity
            qdot = qdot_min_norm + null_proj @ z
        else:
            qdot = qdot_min_norm
        
        return qdot
    
    def calculate_task_priority(self, joint_angles, primary_task_jacobian, primary_task_velocity,
                               secondary_task_jacobian, secondary_task_velocity):
        """
        Implement task priority for redundant robots
        Primary task takes precedence, secondary task is achieved in null-space
        """
        J1 = primary_task_jacobian  # Primary task Jacobian
        J2 = secondary_task_jacobian  # Secondary task Jacobian
        v1 = primary_task_velocity   # Primary task velocity
        v2 = secondary_task_velocity # Secondary task velocity
        
        # Calculate null space of primary task
        U1, s1, Vt1 = np.linalg.svd(J1, full_matrices=False)
        s1_inv = np.zeros_like(s1)
        s1_inv[s1 > 1e-10] = 1.0 / s1[s1 > 1e-10]
        J1_pinv = Vt1.T @ np.diag(s1_inv) @ U1.T
        
        # Null space projection
        I = np.eye(J1.shape[1])
        N1 = I - J1_pinv @ J1  # Null space of primary task
        
        # Calculate joint velocities for primary task
        qdot1 = J1_pinv @ v1
        
        # Calculate secondary task velocity achievable in null space
        J2_N = J2 @ N1  # Secondary task Jacobian projected to null space of primary
        U2_N, s2_N, Vt2_N = np.linalg.svd(J2_N, full_matrices=False)
        s2_N_inv = np.zeros_like(s2_N)
        s2_N_inv[s2_N > 1e-10] = 1.0 / s2_N[s2_N > 1e-10]
        J2_N_pinv = Vt2_N.T @ np.diag(s2_N_inv) @ U2_N.T
        
        # Calculate secondary joint velocities in null space
        qdot2 = J2_N_pinv @ (v2 - J2 @ qdot1)
        
        # Total joint velocities
        qdot_total = qdot1 + qdot2
        
        return qdot_total

def test_advanced_jacobian_methods():
    """
    Test advanced Jacobian-based methods
    """
    print("Testing advanced Jacobian methods...")
    
    # Initialize
    jacobian_methods = AdvancedJacobianMethods(left_arm_dh)
    test_angles = [0.1, -0.5, 0.2, -0.8, 0.3, -0.15, 0.08]
    
    # Calculate Jacobian
    J = jacobian_methods.calculate_jacobian(test_angles)
    print(f"Jacobian shape: {J.shape}")
    
    # Calculate manipulability
    manip = jacobian_methods.calculate_manipulability(test_angles)
    print(f"Manipulability measure: {manip:.6f}")
    
    # Calculate condition number
    cond_num = jacobian_methods.calculate_condition_number(test_angles)
    print(f"Condition number: {cond_num:.3f}")
    
    # Calculate null space projection
    null_proj = jacobian_methods.calculate_null_space_projection(test_angles)
    print(f"Null space projection shape: {null_proj.shape}")
    
    # Test redundancy resolution (for 7-DOF arm with 6-DOF end-effector)
    task_vel = np.array([0.1, 0.05, 0.0, 0.1, 0.0, 0.0])  # [vx, vy, vz, wx, wy, wz]
    secondary_gradient = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])  # Prefer elbow-up configuration
    
    joint_vel = jacobian_methods.redundancy_resolution(
        test_angles, task_vel, secondary_gradient, weight=0.1
    )
    print(f"Joint velocities: {[f'{v:.4f}' for v in joint_vel]}")

test_advanced_jacobian_methods()
```

## Singularities and Workspace Analysis

### Singularity Detection and Handling

Singularities occur when the Jacobian loses rank, making the robot lose one or more degrees of freedom in Cartesian space:

```python
class SingularityAnalysis:
    """
    Analyze and handle singularities in humanoid robot kinematics
    """
    def __init__(self, dh_table):
        self.dh_table = dh_table
    
    def detect_singularities(self, joint_angles, threshold=1e-3):
        """
        Detect if the current configuration is close to a singularity
        """
        J = self.calculate_jacobian(joint_angles)
        U, s, Vt = np.linalg.svd(J)
        
        # The smallest singular value indicates closeness to singularity
        smallest_sv = min(s)
        is_near_singular = smallest_sv < threshold
        
        # Return detailed information
        return {
            'is_near_singular': is_near_singular,
            'smallest_singular_value': smallest_sv,
            'condition_number': s[0] / smallest_sv if smallest_sv > 1e-12 else float('inf'),
            'rank': np.sum(s > 1e-6),
            'all_singular_values': s
        }
    
    def classify_singularity_type(self, joint_angles):
        """
        Classify the type of singularity based on the kinematic structure
        """
        info = self.detect_singularities(joint_angles)
        
        if not info['is_near_singular']:
            return 'regular'
        
        # For a 6-DOF robot, common singularities are:
        # 1. Wrist singularity: when wrist joints align
        # 2. Shoulder singularity: when shoulder and wrist align
        # 3. Elbow singularity: when elbow is fully extended or folded
        
        # For a 7-DOF robot, these are more complex
        # Let's determine based on joint values
        
        angles = np.array(joint_angles)
        
        # Check for common robot singularities
        
        # Elbow singularity (elbow fully extended or folded)
        # This occurs when the elbow joint angle approaches 0 or π
        if abs(angles[3]) < 0.05 or abs(abs(angles[3]) - np.pi) < 0.05:
            return 'elbow_singularity'
        
        # Wrist singularities (last 2 joints align)
        if abs(angles[5]) < 0.05 or abs(abs(angles[5]) - np.pi) < 0.05:
            return 'wrist_singularity'
        
        # This is a simplified classification
        # In practice, singularity analysis is more complex
        return 'general_singularity'
    
    def singularity_robust_control(self, joint_angles, desired_task_vel):
        """
        Implement singularity-robust control using damped least squares
        """
        J = self.calculate_jacobian(joint_angles)
        
        # Check if near singularity
        svd_info = self.detect_singularities(joint_angles)
        
        if svd_info['smallest_singular_value'] < 1e-2:  # Near singularity
            # Use DLS (Damped Least Squares) method
            damping_factor = 0.1  # Adjust based on proximity to singularity
            JT = J.T
            JJT = J @ JT
            I = np.eye(JJT.shape[0])
            
            # DLS inverse: J# = J^T * (J * J^T + λ² * I)^(-1)
            J_dls = JT @ np.linalg.inv(JJT + damping_factor**2 * I)
            joint_vel = J_dls @ desired_task_vel
        else:
            # Use standard pseudoinverse for regular configurations
            U, s, Vt = np.linalg.svd(J, full_matrices=False)
            s_inv = np.zeros_like(s)
            s_inv[s > 1e-6] = 1.0 / s[s > 1e-6]
            J_pseudo = Vt.T @ np.diag(s_inv) @ U.T
            joint_vel = J_pseudo @ desired_task_vel
        
        return joint_vel
    
    def calculate_workspace_boundary(self, resolution=0.1):
        """
        Calculate workspace boundary by sampling joint space
        """
        # This is a simplified approach - in practice, workspace analysis is more complex
        # and may involve continuation methods or other techniques
        
        # For a 7-DOF arm, the reachable workspace is complex
        # We'll sample the joint space and record reachable positions
        
        import itertools
        
        # Define joint limits to sample
        joint_limits = self.dh_table.joint_limits
        sampled_points = []
        
        # For efficiency, sample a subset of the joint space
        max_samples_per_joint = 5  # Limit for computational feasibility
        
        # Create discretized joint values
        joint_values = []
        for limit in joint_limits:
            values = np.linspace(limit[0], limit[1], 
                               min(max_samples_per_joint, int((limit[1]-limit[0])/resolution) + 1))
            joint_values.append(values)
        
        # Sample joint space (this is computationally expensive, so be conservative)
        fk_calc = ForwardKinematics(self.dh_table)
        
        # For this demo, sample only the first 3 joints to show reachable regions
        # In real applications, more sophisticated methods are used
        sample_count = 0
        max_samples = 100  # Limit samples for efficiency
        
        for joint_combo in itertools.product(*[jv[:3] for jv in joint_values]):  # Use only first 3 for demo
            if sample_count >= max_samples:
                break
                
            # Calculate FK
            pose = fk_calc.calculate_fk(list(joint_combo) + [0.0] * (len(joint_values) - 3))
            pos = pose[:3, 3]
            
            sampled_points.append(pos.copy())
            sample_count += 1
        
        return np.array(sampled_points)
    
    def calculate_dexterity_measure(self, joint_angles):
        """
        Calculate dexterity measure (another way to assess conditioning)
        """
        J = self.calculate_jacobian(joint_angles)
        
        # Dexterity can be measured as the ratio of smallest to largest singular values
        U, s, Vt = np.linalg.svd(J)
        
        if len(s) == 0:
            return 0.0
            
        # For square Jacobians, this is 1/condition_number
        # For rectangular matrices, we use the appropriate singular values
        if J.shape[0] >= J.shape[1]:  # More rows than columns (determined system)
            dexterity = s[-1] / s[0] if s[0] > 1e-12 else 0.0  # Min_s / Max_s
        else:  # Underdetermined system
            dexterity = s[-1] / s[0] if s[0] > 1e-12 else 0.0
        
        return dexterity
    
    def calculate_jacobian(self, joint_angles):
        """
        Calculate geometric Jacobian matrix
        """
        n = len(joint_angles)
        J = np.zeros((6, n))  # 6 DOF task space
        
        fk_calc = ForwardKinematics(self.dh_table)
        link_poses = fk_calc.get_link_poses(joint_angles)
        
        # End-effector position
        end_pos = link_poses[-1][:3, 3]
        
        for i in range(n):
            # Joint position and z-axis in base frame
            joint_pos = link_poses[i][:3, 3]
            joint_z_axis = link_poses[i][:3, 2]  # z-axis of joint frame
            
            # Vector from joint to end-effector
            r = end_pos - joint_pos
            
            # Linear velocity component: Jv_i = z_i × r
            J[:3, i] = np.cross(joint_z_axis, r)
            
            # Angular velocity component: Jw_i = z_i
            J[3:, i] = joint_z_axis
        
        return J
    
    def path_planning_near_singularity(self, path, max_vel=0.1):
        """
        Plan a path that carefully moves near singularities
        """
        # This would implement careful velocity and acceleration limits near singularities
        # For now, we'll just highlight points near singularities
        
        safe_path = []
        singularity_warnings = []
        
        for i, angles in enumerate(path):
            info = self.detect_singularities(angles)
            if info['is_near_singular']:
                singularity_warnings.append(i)
                # Modify velocity profile to move carefully
                # In practice, this would reduce velocity as function of singularity proximity
                print(f"Warning: Joint configuration at index {i} is near singularity")
        
        return path, singularity_warnings

def test_singularity_analysis():
    """
    Test singularity detection and analysis
    """
    print("Testing singularity analysis...")
    
    sing_analysis = SingularityAnalysis(left_arm_dh)
    
    # Test regular configuration
    regular_angles = [0.1, -0.4, 0.2, -0.5, 0.3, -0.1, 0.05]
    reg_info = sing_analysis.detect_singularities(regular_angles)
    print(f"Regular configuration:")
    print(f"  Is singular: {reg_info['is_near_singular']}")
    print(f"  Smallest SV: {reg_info['smallest_singular_value']:.6f}")
    print(f"  Condition #: {reg_info['condition_number']:.2f}")
    print(f"  Dexterity: {sing_analysis.calculate_dexterity_measure(regular_angles):.6f}")
    
    # Test near-singular configuration (elbow fully extended)
    singular_angles = [0.1, -0.4, 0.2, 1e-6, 0.3, -0.1, 0.05]  # Near 0 elbow angle
    sing_info = sing_analysis.detect_singularities(singular_angles)
    sing_type = sing_analysis.classify_singularity_type(singular_angles)
    
    print(f"\nNear-singular configuration:")
    print(f"  Is singular: {sing_info['is_near_singular']}")
    print(f"  Smallest SV: {sing_info['smallest_singular_value']:.6f}")
    print(f"  Condition #: {sing_info['condition_number']:.2f}")
    print(f"  Singularity type: {sing_type}")
    
    # Test singularity-robust control
    desired_vel = np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0])
    joint_vel_regular = sing_analysis.singularity_robust_control(regular_angles, desired_vel)
    joint_vel_singular = sing_analysis.singularity_robust_control(singular_angles, desired_vel)
    
    print(f"\nJoint velocities for regular config: {[f'{v:.4f}' for v in joint_vel_regular]}")
    print(f"Joint velocities for singular config: {[f'{v:.4f}' for v in joint_vel_singular]}")

test_singularity_analysis()
```

## Hands-On: Implementing FK and IK for Humanoid Arms

### Practical Implementation Exercise

```python
class HumanoidArmController:
    """
    Complete controller for a humanoid arm implementing both FK and IK
    """
    def __init__(self, dh_table, side='left'):
        self.dh_table = dh_table
        self.side = side
        self.current_angles = np.zeros(len(dh_table.parameters))
        self.fk_calculator = ForwardKinematics(dh_table)
        self.ik_numeric = NumericalInverseKinematics(dh_table)
        self.ik_analytic = AnalyticalInverseKinematics(dh_table)
    
    def set_joint_angles(self, angles):
        """
        Set current joint angles
        """
        if len(angles) != len(self.dh_table.parameters):
            raise ValueError(f"Expected {len(self.dh_table.parameters)} angles, got {len(angles)}")
        
        for i, (angle, limits) in enumerate(zip(angles, self.dh_table.joint_limits)):
            if not (limits[0] <= angle <= limits[1]):
                print(f"Warning: Joint {i+1} angle {angle:.3f} outside limits [{limits[0]:.3f}, {limits[1]:.3f}]")
        
        self.current_angles = np.array(angles)
    
    def get_end_effector_pose(self):
        """
        Get current end-effector pose using forward kinematics
        """
        pose = self.fk_calculator.calculate_fk(self.current_angles)
        return pose
    
    def solve_ik_position(self, target_position, method='jacobian'):
        """
        Solve IK for position only (orientation will be whatever IK yields)
        """
        # Create target pose based on current orientation
        current_pose = self.fk_calculator.calculate_fk(self.current_angles)
        current_rotation = current_pose[:3, :3]
        
        # Create new pose with target position but current orientation
        target_pose = np.eye(4)
        target_pose[:3, :3] = current_rotation
        target_pose[:3, 3] = target_position
        
        return self.solve_ik_pose(target_pose, method)
    
    def solve_ik_pose(self, target_pose, method='jacobian'):
        """
        Solve full pose IK (position and orientation)
        """
        if method == 'jacobian':
            # Use numerical method
            solution = self.ik_numeric.jacobian_pseudoinverse_method(
                target_pose, 
                self.current_angles
            )
        elif method == 'transpose':
            # Use Jacobian transpose method
            solution = self.ik_numeric.jacobian_transpose_method(
                target_pose,
                self.current_angles
            )
        elif method == 'analytical' and len(self.dh_table.parameters) == 6:
            # Use analytical method for 6-DOF arms
            ik_analytic_6dof = AnalyticalInverseKinematics(self.dh_table)
            solution = ik_analytic_6dof.solve_analytical_6dof_arm(target_pose)
        else:
            # Default to numerical
            solution = self.ik_numeric.jacobian_pseudoinverse_method(
                target_pose, 
                self.current_angles
            )
        
        return solution
    
    def move_to_target(self, target_position, orientation=None):
        """
        Move end-effector to target position
        """
        # Create target pose with desired orientation (or maintain current)
        current_pose = self.get_end_effector_pose()
        
        target_pose = np.eye(4)
        target_pose[:3, :3] = current_pose[:3, :3] if orientation is None else orientation
        target_pose[:3, 3] = target_position
        
        # Solve IK
        solution = self.solve_ik_pose(target_pose)
        
        # Set the new configuration
        self.set_joint_angles(solution)
        
        return solution
    
    def execute_trajectory(self, waypoints, time_per_waypoint=1.0, method='jacobian'):
        """
        Execute trajectory through specified waypoints
        """
        trajectories = []
        
        for target_pos in waypoints:
            # Solve IK for each waypoint
            solution = self.solve_ik_position(target_pos, method)
            trajectories.append(solution)
            
            # Update current angles for next iteration
            self.set_joint_angles(solution)
            
            # Simulate time delay
            import time
            time.sleep(0.01)  # Small delay to simulate
        
        return trajectories
    
    def check_reachability(self, target_position):
        """
        Check if target position is reachable
        """
        # Calculate maximum reach
        dh_params = self.dh_table.parameters
        total_length = sum(abs(param[0]) for param in dh_params)  # Sum of link lengths
        
        # Calculate distance from base to target
        current_pose = self.get_end_effector_pose()
        base_position = np.array([current_pose[0,3], current_pose[1,3], current_pose[2,3]])  # This is simplified
        distance = np.linalg.norm(target_position - base_position)
        
        return distance <= total_length * 0.95  # Conservative estimate

def test_arm_controller():
    """
    Test the complete humanoid arm controller
    """
    print("Testing Humanoid Arm Controller...")
    
    # Create controller for left arm
    arm_controller = HumanoidArmController(left_arm_dh, side='left')
    
    # Set an initial configuration
    initial_angles = [0.1, -0.5, 0.3, -0.8, 0.4, -0.2, 0.1]
    arm_controller.set_joint_angles(initial_angles)
    
    print("Initial configuration:")
    print(f"  Joint angles: {[f'{a:.3f}' for a in initial_angles]}")
    
    # Get current end-effector pose
    current_pose = arm_controller.get_end_effector_pose()
    pos, orient = arm_controller.fk_calculator.extract_position_and_orientation(current_pose)
    print(f"  End-effector position: [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]")
    
    # Test moving to a new position
    target_pos = np.array([0.3, 0.2, 0.8])  # New target position
    print(f"\nMoving to target position: [{target_pos[0]:.3f}, {target_pos[1]:.3f}, {target_pos[2]:.3f}]")
    
    # Check reachability
    is_reachable = arm_controller.check_reachability(target_pos)
    print(f"  Is reachable: {is_reachable}")
    
    if is_reachable:
        # Solve IK
        new_config = arm_controller.move_to_target(target_pos)
        print(f"  New joint configuration: {[f'{a:.3f}' for a in new_config]}")
        
        # Verify with FK
        final_pose = arm_controller.get_end_effector_pose()
        final_pos, final_orient = arm_controller.fk_calculator.extract_position_and_orientation(final_pose)
        error = np.linalg.norm(target_pos - final_pos)
        print(f"  Final position: [{final_pos[0]:.3f}, {final_pos[1]:.3f}, {final_pos[2]:.3f}]")
        print(f"  Position error: {error:.6f} m")
    
    # Test trajectory execution
    print(f"\nTesting trajectory execution...")
    waypoints = [
        np.array([0.2, 0.1, 0.7]),
        np.array([0.25, 0.15, 0.75]),
        np.array([0.3, 0.2, 0.8])
    ]
    
    trajectory = arm_controller.execute_trajectory(waypoints, time_per_waypoint=0.5)
    print(f"  Executed trajectory with {len(trajectory)} waypoints")
    print(f"  Final configuration: {[f'{a:.3f}' for a in trajectory[-1]]}")

test_arm_controller()
```

## Summary

This comprehensive section covered the fundamental concepts of humanoid robot kinematics:

1. **DH Parameters**: Systematic method for modeling kinematic chains
2. **Forward Kinematics**: Calculating end-effector pose from joint angles
3. **Inverse Kinematics**: Determining joint angles for desired end-effector pose
4. **Jacobian Methods**: Advanced techniques for velocity and optimization problems
5. **Singularity Analysis**: Identifying and handling problematic configurations
6. **Practical Implementation**: Complete controller integrating all concepts

Key takeaways for students:
- DH parameters provide a systematic way to model robot kinematics
- Analytical IK provides exact solutions but only for specific configurations
- Numerical IK methods are more general but require iterative computation
- Jacobian matrices are fundamental for many robot control applications
- Singularities require special handling in both analysis and control
- Practical systems combine multiple methods for robust performance