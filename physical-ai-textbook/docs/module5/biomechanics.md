# Biomechanics and Human Movement Analysis for Humanoid Robotics

## Overview
This section explores the biomechanics of human movement and how these principles can be applied to humanoid robotics. Understanding biological movement patterns is crucial for creating robots that move naturally and efficiently, and for optimizing human-robot interaction.

## Learning Objectives
By the end of this section, students will be able to:
- Understand the biomechanical principles underlying human locomotion
- Analyze human movement patterns using kinematic and kinetic data
- Apply biomechanical principles to humanoid robot design
- Evaluate robot movement quality compared to human patterns
- Implement bio-inspired control strategies for improved movement

## Table of Contents
1. [Human Movement Biomechanics](#human-movement-biomechanics)
2. [Gait Analysis and Walking Mechanics](#gait-analysis-and-walking-mechanics)
3. [Upper Extremity Biomechanics](#upper-extremity-biomechanics)
4. [Balance and Posture Control](#balance-and-posture-control)
5. [Energy Efficiency in Human Movement](#energy-efficiency-in-human-movement)
6. [Bio-Inspired Control Strategies](#bio-inspired-control-strategies)
7. [Motion Capture and Analysis Techniques](#motion-capture-and-analysis-techniques)
8. [Hands-On Lab: Comparing Human and Robot Movement](#hands-on-lab-comparing-human-and-robot-movement)

## Human Movement Biomechanics

### Fundamentals of Human Biomechanics

Human biomechanics studies the mechanical principles governing human movement. These principles are essential for designing humanoid robots that can move naturally and efficiently.

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
import math

class HumanBiomechanics:
    """
    Analysis of human movement biomechanics
    """
    def __init__(self):
        # Human body segment parameters (Dempster model)
        self.body_segments = {
            'head': {'length_ratio': 0.152, 'mass_ratio': 0.073, 'COM_ratio': 0.50, 'MOI_ratio': 0.029},
            'trunk': {'length_ratio': 0.524, 'mass_ratio': 0.435, 'COM_ratio': 0.50, 'MOI_ratio': 0.163},
            'upper_arm': {'length_ratio': 0.186, 'mass_ratio': 0.028, 'COM_ratio': 0.436, 'MOI_ratio': 0.028},
            'forearm': {'length_ratio': 0.146, 'mass_ratio': 0.016, 'COM_ratio': 0.430, 'MOI_ratio': 0.016},
            'hand': {'length_ratio': 0.108, 'mass_ratio': 0.006, 'COM_ratio': 0.506, 'MOI_ratio': 0.006},
            'thigh': {'length_ratio': 0.245, 'mass_ratio': 0.142, 'COM_ratio': 0.433, 'MOI_ratio': 0.0465},
            'shank': {'length_ratio': 0.245, 'mass_ratio': 0.0465, 'COM_ratio': 0.433, 'MOI_ratio': 0.0457},
            'foot': {'length_ratio': 0.104, 'mass_ratio': 0.0137, 'COM_ratio': 0.442, 'MOI_ratio': 0.0092}
        }
        
        # Muscle properties
        self.muscle_properties = {
            'max_stress': 300000,  # N/m^2 (300 kPa)
            'optimal_length_factor': 1.0,
            'maximum_contraction_velocity': 10.0  # muscle lengths per second
        }
    
    def calculate_segment_parameters(self, total_height, total_mass):
        """
        Calculate absolute segment parameters based on body proportions
        """
        segments = {}
        for name, prop in self.body_segments.items():
            segment_length = total_height * prop['length_ratio']
            segment_mass = total_mass * prop['mass_ratio']
            COM_dist = segment_length * prop['COM_ratio']
            
            # Moment of inertia using parallel axis theorem if needed
            # MOI about COM = mass * (MOI_ratio * length)^2
            moi_com = segment_mass * (prop['MOI_ratio'] * segment_length)**2
            
            segments[name] = {
                'length': segment_length,
                'mass': segment_mass,
                'COM_from_proximal': COM_dist,
                'MOI_about_COM': moi_com
            }
        
        return segments
    
    def calculate_joint_moments(self, body_segments, joint_angles, joint_velocities):
        """
        Calculate joint moments using inverse dynamics
        """
        # Simplified inverse dynamics
        # This would typically involve recursive Newton-Euler algorithm
        joint_moments = {}
        
        # Example calculation for a simple planar double pendulum model
        # of the arm
        for i, (joint, angles) in enumerate(joint_angles.items()):
            # This is a simplified calculation
            # In reality, this would require full inverse dynamics
            if joint == 'shoulder':
                # Should include Coriolis and centripetal effects
                moment = 0.5 * body_segments['upper_arm']['mass'] * \
                         body_segments['upper_arm']['length']**2 * joint_velocities[joint]
            elif joint == 'elbow':
                moment = 0.3 * body_segments['forearm']['mass'] * \
                         body_segments['forearm']['length']**2 * joint_velocities[joint]
            else:
                moment = 0  # Placeholder
            
            joint_moments[joint] = moment
        
        return joint_moments
    
    def calculate_energy_expenditure(self, movement_trajectory, body_mass):
        """
        Estimate energy expenditure based on movement kinematics
        """
        # Metabolic energy expenditure calculation
        # Based on work done and metabolic efficiency
        
        # Extract kinematic data from trajectory
        positions = movement_trajectory['positions']  # Array of position arrays over time
        velocities = np.diff(positions, axis=0) / np.diff(movement_trajectory['timestamps']).reshape(-1, 1)
        
        # Calculate kinetic energy changes
        KE = 0.5 * body_mass * np.sum(velocities**2, axis=1)
        
        # Calculate potential energy changes (if applicable)
        PE = body_mass * 9.81 * (positions[:, 2] - np.min(positions[:, 2]))  # Assuming z is vertical
        
        # Total mechanical energy
        mech_energy = KE + PE
        
        # Account for metabolic efficiency (typically ~25% for human muscles)
        metabolic_efficiency = 0.25
        metabolic_energy = np.sum(mech_energy) / metabolic_efficiency
        
        return {
            'kinetic_energy': KE,
            'potential_energy': PE,
            'mechanical_energy': mech_energy,
            'metabolic_energy': metabolic_energy,
            'average_power': np.mean(np.diff(mech_energy) / np.diff(movement_trajectory['timestamps']))
        }

def demonstrate_human_biomechanics():
    """Demonstrate human biomechanics calculations"""
    biomech = HumanBiomechanics()
    
    # Typical human parameters
    height = 1.75  # meters
    mass = 70.0   # kg
    
    segments = biomech.calculate_segment_parameters(height, mass)
    
    print("Human Body Segment Parameters:")
    print("-" * 40)
    for name, params in segments.items():
        print(f"{name:10s}: mass={params['mass']:.2f}kg, length={params['length']:.2f}m")
    
    # Example energy calculation
    # Simulate a simple movement (raising arm from side to overhead)
    time_vector = np.linspace(0, 2, 100)  # 2 seconds, 100 samples
    arm_positions = np.column_stack([
        0.5 * np.ones(100),  # Fixed x-position
        0.3 + 0.2 * np.sin(np.pi * time_vector),  # Moving y-position
        1.2 + 0.5 * np.sin(np.pi * time_vector)   # Moving z-position (vertical)
    ])
    
    trajectory = {
        'positions': arm_positions,
        'timestamps': time_vector
    }
    
    energy_data = biomech.calculate_energy_expenditure(trajectory, mass/10)  # Simplified
    
    print(f"\nEnergy Expenditure for Movement:")
    print(f"  Metabolic Energy: {energy_data['metabolic_energy']:.2f} Joules")
    print(f"  Average Power: {energy_data['average_power']:.2f} Watts")

demonstrate_human_biomechanics()
```

### Joint Kinematics and Kinetics

Understanding joint kinematics (motion) and kinetics (forces) is fundamental to replicating human movement:

```python
class JointAnalysis:
    """
    Analysis of joint kinematics and kinetics
    """
    def __init__(self):
        # Joint limits for major human joints (in radians)
        self.joint_limits = {
            'shoulder': {
                'flexion_extension': (-2.5, 2.5),      # ~-140° to 140°
                'abduction_adduction': (-0.5, 2.5),    # ~-30° to 140°
                'internal_external_rotation': (-1.57, 1.57)  # ~-90° to 90°
            },
            'elbow': {
                'flexion_extension': (-0.1, 2.3),      # ~-5° to 130°
                'pronation_supination': (-1.57, 1.57)  # ~-90° to 90°
            },
            'hip': {
                'flexion_extension': (-0.7, 2.2),      # ~-40° to 125°
                'abduction_adduction': (-0.4, 0.6),    # ~-20° to 35°
                'internal_external_rotation': (-1.0, 1.0)  # ~-60° to 60°
            },
            'knee': {
                'flexion_extension': (-0.1, 2.3),      # ~-5° to 130°
                'internal_external_rotation': (-0.3, 0.3)  # ~-15° to 15° (only when flexed)
            },
            'ankle': {
                'dorsi_plantar_flexion': (-0.52, 1.05),  # ~-30° to 60°
                'inversion_eversion': (-0.35, 0.35)      # ~-20° to 20°
            }
        }
    
    def calculate_joint_angles_from_poses(self, marker_positions, segment_labels):
        """
        Calculate joint angles from marker position data
        marker_positions: dictionary with marker names as keys and positions as values
        segment_labels: defines which markers belong to which segments
        """
        joint_angles = {}
        
        # Example: Calculate knee angle from hip, knee, and ankle markers
        if all(seg in marker_positions for seg in ['hip', 'knee', 'ankle']):
            hip_pos = np.array(marker_positions['hip'])
            knee_pos = np.array(marker_positions['knee'])
            ankle_pos = np.array(marker_positions['ankle'])
            
            # Vectors from knee to hip and knee to ankle
            vec_hip = hip_pos - knee_pos
            vec_ankle = ankle_pos - knee_pos
            
            # Calculate angle between vectors
            cos_angle = np.dot(vec_hip, vec_ankle) / (np.linalg.norm(vec_hip) * np.linalg.norm(vec_ankle))
            knee_angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
            
            joint_angles['knee_flexion'] = knee_angle
        
        # Similar calculations for other joints
        # This would typically use more sophisticated algorithms
        # involving multiple markers per segment and coordinate system definition
        
        return joint_angles
    
    def calculate_joint_moments_inverse_dynamics(self, kinematic_data, segment_data):
        """
        Calculate joint moments using inverse dynamics
        kinematic_data: positions, velocities, accelerations of segments
        segment_data: masses, inertias, COM locations
        """
        # This is a simplified version of the recursive Newton-Euler inverse dynamics algorithm
        
        joint_moments = {}
        
        # For each joint, calculate the moments required to produce the observed motion
        for joint_name, data in kinematic_data.items():
            pos = data['position']
            vel = data['velocity']
            acc = data['acceleration']
            
            # Calculate forces and moments based on segment masses and inertias
            # F = m * a
            # M = I * alpha (for rotational motion)
            
            segment_mass = segment_data[joint_name]['mass']
            segment_MOI = segment_data[joint_name]['MOI_about_COM']
            
            linear_force = segment_mass * acc
            angular_accel = np.diff(vel) / np.diff(data['time']) if len(vel) > 1 else np.zeros(3)
            if len(angular_accel) == 0:
                angular_accel = np.zeros(3)
            angular_moment = segment_MOI * angular_accel
            
            joint_moments[joint_name] = {
                'linear_force': linear_force,
                'angular_moment': angular_moment,
                'net_moment': angular_moment  # Simplified
            }
        
        return joint_moments
    
    def analyze_joint_angles(self, angles, joint_name):
        """
        Analyze joint angle patterns and assess quality
        """
        if joint_name not in self.joint_limits:
            return {'error': f'Joint {joint_name} not recognized'}
        
        limits = self.joint_limits[joint_name]
        
        analysis = {
            'joint_name': joint_name,
            'angle_range': (np.min(angles), np.max(angles)),
            'mean_angle': np.mean(angles),
            'std_angle': np.std(angles),
            'valid_range': True,
            'limit_violations': []
        }
        
        # Check if any angles exceed limits
        for axis, (min_limit, max_limit) in limits.items():
            axis_angles = [angle for angle in angles]  # In this simple example, assumes single axis
            for i, angle in enumerate(axis_angles):
                if angle < min_limit or angle > max_limit:
                    analysis['valid_range'] = False
                    analysis['limit_violations'].append({
                        'index': i,
                        'angle': angle,
                        'limit': (min_limit, max_limit),
                        'exceeded': 'lower' if angle < min_limit else 'upper'
                    })
        
        # Calculate smoothness (using velocity and acceleration)
        angular_velocity = np.gradient(angles)
        angular_acceleration = np.gradient(angular_velocity)
        
        analysis['smoothness'] = {
            'avg_velocity': np.mean(np.abs(angular_velocity)),
            'avg_acceleration': np.mean(np.abs(angular_acceleration)),
            'max_velocity': np.max(np.abs(angular_velocity)),
            'max_acceleration': np.max(np.abs(angular_acceleration))
        }
        
        return analysis

class MovementQualityAssessment:
    """
    Assessment of movement quality based on biomechanical principles
    """
    def __init__(self):
        # Movement quality criteria
        self.quality_metrics = {
            'smoothness': {
                'weight': 0.3,
                'thresholds': {'excellent': 0.1, 'good': 0.3, 'fair': 0.5, 'poor': 1.0}
            },
            'symmetry': {
                'weight': 0.25,
                'thresholds': {'excellent': 0.05, 'good': 0.1, 'fair': 0.2, 'poor': 0.3}
            },
            'range_of_motion': {
                'weight': 0.2,
                'thresholds': {'excellent': 0.9, 'good': 0.8, 'fair': 0.6, 'poor': 0.4}  # Fraction of max ROM
            },
            'stability': {
                'weight': 0.15,
                'thresholds': {'excellent': 0.02, 'good': 0.05, 'fair': 0.1, 'poor': 0.2}  # Position variance
            },
            'efficiency': {
                'weight': 0.1,
                'thresholds': {'excellent': 0.9, 'good': 0.8, 'fair': 0.6, 'poor': 0.4}  # Mechanical efficiency
            }
        }
    
    def assess_movement_quality(self, movement_data, reference_data=None):
        """
        Assess quality of movement based on multiple biomechanical criteria
        movement_data: Dictionary containing movement kinematics
        reference_data: Optional reference movement for comparison
        """
        quality_scores = {}
        
        # Smoothness assessment
        quality_scores['smoothness'] = self._assess_smoothness(
            movement_data['positions'], 
            movement_data.get('velocities'), 
            movement_data.get('accelerations')
        )
        
        # Symmetry assessment (if bilateral data available)
        if 'left_positions' in movement_data and 'right_positions' in movement_data:
            quality_scores['symmetry'] = self._assess_symmetry(
                movement_data['left_positions'], 
                movement_data['right_positions']
            )
        else:
            # Use reference data if available
            if reference_data:
                quality_scores['symmetry'] = self._compare_to_reference(
                    movement_data['positions'], 
                    reference_data['positions']
                )
        
        # Range of motion assessment
        quality_scores['range_of_motion'] = self._assess_rom(
            movement_data['joint_angles']
        )
        
        # Stability assessment
        quality_scores['stability'] = self._assess_stability(
            movement_data['positions']
        )
        
        # Efficiency assessment (simplified)
        quality_scores['efficiency'] = self._assess_efficiency(
            movement_data['energy_data']
        )
        
        # Calculate overall quality score
        overall_score = 0
        total_weight = 0
        
        for metric_name, score in quality_scores.items():
            if metric_name in self.quality_metrics:
                weight = self.quality_metrics[metric_name]['weight']
                overall_score += score['normalized_score'] * weight
                total_weight += weight
        
        quality_scores['overall'] = {
            'score': overall_score / total_weight if total_weight > 0 else 0,
            'rank': self._rank_score(overall_score / total_weight if total_weight > 0 else 0),
            'interpretation': self._interpret_overall_score(overall_score / total_weight if total_weight > 0 else 0)
        }
        
        return quality_scores
    
    def _assess_smoothness(self, positions, velocities=None, accelerations=None):
        """
        Assess smoothness based on kinematic derivatives
        """
        if velocities is None:
            velocities = np.gradient(positions, axis=0)
        
        if accelerations is None:
            accelerations = np.gradient(velocities, axis=0)
        
        # Calculate jerk (derivative of acceleration)
        jerk = np.gradient(accelerations, axis=0)
        
        # Smoothness metrics
        avg_jerk = np.mean(np.abs(jerk))
        max_jerk = np.max(np.abs(jerk))
        
        # Normalize by task-specific factors
        # For now, use simple normalization
        normalized_smoothness = 1.0 / (1.0 + avg_jerk)  # Higher jerk = lower smoothness
        
        return {
            'avg_jerk': avg_jerk,
            'max_jerk': max_jerk,
            'normalized_score': normalized_smoothness,
            'rank': self._rank_score(normalized_smoothness),
            'interpretation': f"Smoothness score: {normalized_smoothness:.3f}"
        }
    
    def _assess_symmetry(self, left_positions, right_positions):
        """
        Assess symmetry between left and right sides
        """
        if len(left_positions) != len(right_positions):
            return {'error': 'Unequal movement durations for left and right'}
        
        # Calculate symmetry index
        diff = np.abs(left_positions - right_positions)
        avg_mag = (np.linalg.norm(left_positions, axis=1) + np.linalg.norm(right_positions, axis=1)) / 2
        
        # Avoid division by zero
        sym_index = np.mean(diff / (avg_mag.reshape(-1, 1) + 1e-8))
        
        # Invert for higher score = more symmetric
        normalized_symmetry = 1.0 / (1.0 + sym_index)
        
        return {
            'symmetry_index': sym_index,
            'normalized_score': normalized_symmetry,
            'rank': self._rank_score(normalized_symmetry),
            'interpretation': f"Symmetry score: {normalized_symmetry:.3f}"
        }
    
    def _assess_rom(self, joint_angles):
        """
        Assess range of motion compared to physiological limits
        """
        total_rom_score = 0
        num_joints_assessed = 0
        
        joint_analyzer = JointAnalysis()
        
        for joint_name, angles in joint_angles.items():
            if joint_name in joint_analyzer.joint_limits:
                limits = joint_analyzer.joint_limits[joint_name]
                
                # Calculate achieved ROM vs. theoretical maximum
                achieved_range = np.max(angles) - np.min(angles)
                
                # For now, use a simplified assessment
                # In practice, would compare to normative data
                expected_max_rom = 2.0  # Radians, example
                rom_ratio = min(achieved_range / expected_max_rom, 1.0)
                
                total_rom_score += rom_ratio
                num_joints_assessed += 1
        
        avg_rom_score = total_rom_score / num_joints_assessed if num_joints_assessed > 0 else 0
        
        return {
            'rom_ratio': avg_rom_score,
            'normalized_score': avg_rom_score,
            'rank': self._rank_score(avg_rom_score),
            'interpretation': f"ROM score: {avg_rom_score:.3f}"
        }
    
    def _assess_stability(self, positions):
        """
        Assess positional stability over time
        """
        # Calculate variability around mean position
        mean_pos = np.mean(positions, axis=0)
        deviation = positions - mean_pos
        avg_deviation = np.mean(np.linalg.norm(deviation, axis=1))
        
        # Lower deviation = higher stability
        normalized_stability = 1.0 / (1.0 + avg_deviation)
        
        return {
            'avg_deviation': avg_deviation,
            'normalized_score': normalized_stability,
            'rank': self._rank_score(normalized_stability),
            'interpretation': f"Stability score: {normalized_stability:.3f}"
        }
    
    def _assess_efficiency(self, energy_data):
        """
        Assess movement efficiency based on energy expenditure
        """
        # Simplified efficiency based on energy used vs. work performed
        if 'mechanical_energy' in energy_data and 'metabolic_energy' in energy_data:
            mechanical_energy = np.sum(energy_data['mechanical_energy'])
            metabolic_energy = energy_data['metabolic_energy']
            
            efficiency = mechanical_energy / metabolic_energy if metabolic_energy > 0 else 0
            
            # Normalize to 0-1 scale
            normalized_efficiency = min(efficiency / 0.25, 1.0)  # Assuming 25% is excellent efficiency
        else:
            # Use kinematic efficiency proxy
            # Amount of movement achieved per unit time
            efficiency = 0.5  # Placeholder
        
        return {
            'efficiency': efficiency,
            'normalized_score': efficiency,
            'rank': self._rank_score(efficiency),
            'interpretation': f"Efficiency score: {efficiency:.3f}"
        }
    
    def _rank_score(self, score):
        """
        Rank score on qualitative scale
        """
        if score >= 0.8:
            return 'excellent'
        elif score >= 0.6:
            return 'good'
        elif score >= 0.4:
            return 'fair'
        else:
            return 'poor'
    
    def _interpret_overall_score(self, score):
        """
        Provide interpretation of overall quality score
        """
        if score >= 0.8:
            return "Excellent movement quality. Movement is smooth, coordinated, and efficient."
        elif score >= 0.6:
            return "Good movement quality. Minor improvements possible in some aspects."
        elif score >= 0.4:
            return "Fair movement quality. Several aspects need improvement."
        else:
            return "Poor movement quality. Significant improvements needed across multiple domains."

def test_movement_quality_assessment():
    """
    Test the movement quality assessment system
    """
    print("Testing Movement Quality Assessment...")
    
    # Create sample movement data
    time = np.linspace(0, 2, 100)  # 2 seconds of movement
    good_movement = np.column_stack([
        0.5 * np.ones(100),  # X position
        0.3 + 0.2 * np.sin(np.pi * time),  # Y position
        1.2 + 0.2 * np.cos(np.pi * time)   # Z position
    ])
    
    poor_movement = np.column_stack([
        0.5 * np.ones(100),
        0.3 + 0.2 * np.sin(np.pi * time) + 0.05 * np.random.randn(100),  # Added noise
        1.2 + 0.2 * np.cos(np.pi * time) + 0.05 * np.random.randn(100)   # Added noise
    ])
    
    # Calculate derivatives for good movement
    good_velocities = np.gradient(good_movement, axis=0) / (time[1] - time[0])
    good_accelerations = np.gradient(good_velocities, axis=0) / (time[1] - time[0])
    
    # Calculate derivatives for poor movement
    poor_velocities = np.gradient(poor_movement, axis=0) / (time[1] - time[0])
    poor_accelerations = np.gradient(poor_velocities, axis=0) / (time[1] - time[0])
    
    # Create movement data dictionaries
    good_movement_data = {
        'positions': good_movement,
        'velocities': good_velocities,
        'accelerations': good_accelerations,
        'joint_angles': {'elbow': 0.5 * np.sin(np.pi * time)},  # Example
        'energy_data': {
            'mechanical_energy': 0.5 * 1.0 * np.sum(good_velocities**2, axis=1),  # m=1kg for simplicity
            'metabolic_energy': 2.0  # Placeholder
        }
    }
    
    poor_movement_data = {
        'positions': poor_movement,
        'velocities': poor_velocities,
        'accelerations': poor_accelerations,
        'joint_angles': {'elbow': 0.5 * np.sin(np.pi * time) + 0.1 * np.random.randn(100)},  # Noisy
        'energy_data': {
            'mechanical_energy': 0.5 * 1.0 * np.sum(poor_velocities**2, axis=1),
            'metabolic_energy': 2.5  # Higher energy for less efficient movement
        }
    }
    
    # Assess both movements
    quality_assessor = MovementQualityAssessment()
    
    print("\nGood Movement Assessment:")
    good_quality = quality_assessor.assess_movement_quality(good_movement_data)
    print(f"Overall Score: {good_quality['overall']['score']:.3f} ({good_quality['overall']['rank']})")
    
    print("\nPoor Movement Assessment:")
    poor_quality = quality_assessor.assess_movement_quality(poor_movement_data)
    print(f"Overall Score: {poor_quality['overall']['score']:.3f} ({poor_quality['overall']['rank']})")

test_movement_quality_assessment()
```

## Gait Analysis and Walking Mechanics

### Fundamentals of Human Gait

Human gait is characterized by specific phases, kinematic patterns, and kinetic demands that humanoid robots should emulate for natural movement:

```python
class GaitAnalysis:
    """
    Comprehensive gait analysis for human walking mechanics
    """
    def __init__(self):
        # Normal human gait parameters (for 1.7m tall adult)
        self.normal_gait_params = {
            'stride_length': 1.4,  # meters (~0.8 * height)
            'step_length': 0.7,   # meters (~half stride length)
            'step_width': 0.1,    # meters (between heel marks)
            'cadence': 115,       # steps per minute
            'walking_speed': 1.4, # m/s
            'single_support_time': 0.6,  # fraction of gait cycle
            'double_support_time': 0.2,  # fraction of gait cycle
            'swing_phase': 0.4,   # fraction of gait cycle
            'stance_phase': 0.6   # fraction of gait cycle
        }
        
        # Joint angle ranges during gait cycle (in degrees)
        self.normal_joint_angles = {
            'hip': {
                'max_flexion': 30,
                'max_extension': 10,
                'loading_response': 25,  # Flexion at heel-strike
            },
            'knee': {
                'max_flexion': 65,
                'max_extension': 0,
                'flexion_at_initial_contact': 20,
                'flexion_at_loading_response': 30
            },
            'ankle': {
                'max_dorsiflexion': 20,
                'max_plantarflexion': 20,
                'position_at_initial_contact': -10  # Plantarflexed
            }
        }
    
    def analyze_gait_cycle(self, marker_data, force_plate_data=None):
        """
        Analyze complete gait cycle from marker and force plate data
        marker_data: Time-series of marker positions
        force_plate_data: Time-series of GRF data (optional)
        """
        # Identify gait events (heel-strikes, toe-offs)
        gait_events = self._identify_gait_events(marker_data)
        
        # Calculate spatiotemporal parameters
        spatiotemporal_params = self._calculate_spatiotemporal_params(marker_data, gait_events)
        
        # Calculate kinematic parameters
        kinematic_params = self._calculate_kinematic_parameters(marker_data, gait_events)
        
        # Calculate kinetic parameters (if force data available)
        kinetic_params = self._calculate_kinetic_parameters(force_plate_data, gait_events) if force_plate_data else {}
        
        # Calculate muscle activity patterns (estimated)
        muscle_patterns = self._estimate_muscle_activation(marker_data, gait_events)
        
        return {
            'events': gait_events,
            'spatiotemporal': spatiotemporal_params,
            'kinematic': kinematic_params,
            'kinetic': kinetic_params,
            'muscle_activation': muscle_patterns
        }
    
    def _identify_gait_events(self, marker_data):
        """
        Identify key gait events: initial contact, loading response,
        midstance, terminal stance, pre-swing, initial swing, midswing, terminal swing
        """
        events = {}
        
        # For this example, assume we have heel marker data
        # In practice, would use more sophisticated event detection
        if 'right_heel' in marker_data and 'left_heel' in marker_data:
            # Simplified approach: detect when vertical velocity changes sign
            # indicating contact with ground
            right_heel = marker_data['right_heel']
            left_heel = marker_data['left_heel']
            
            # Calculate vertical velocity (approximate)
            dt = 1/100  # assuming 100 Hz data
            right_heel_vel = np.gradient(right_heel[:, 2], dt)
            left_heel_vel = np.gradient(left_heel[:, 2], dt)
            
            # Find approximate contact times (when going from negative to positive velocity)
            # This is highly simplified - in practice, use force plate data or more sophisticated methods
            right_contacts = self._find_contact_times(right_heel_vel)
            left_contacts = self._find_contact_times(left_heel_vel)
            
            events['right_contacts'] = right_contacts
            events['left_contacts'] = left_contacts
        
        return events
    
    def _find_contact_times(self, velocity_signal, threshold=0.01):
        """
        Find approximate contact times based on velocity changes
        This is a simplified approach - real analysis uses force plates
        """
        # Find points where velocity crosses zero (negative to positive)
        contacts = []
        for i in range(1, len(velocity_signal)):
            if velocity_signal[i-1] < -threshold and velocity_signal[i] > -threshold:
                contacts.append(i)
        
        return contacts
    
    def _calculate_spatiotemporal_params(self, marker_data, gait_events):
        """
        Calculate spatiotemporal parameters of gait
        """
        params = {}
        
        # Stride length and step length
        if 'right_contacts' in gait_events and len(gait_events['right_contacts']) > 1:
            # Calculate based on distance traveled between heel strikes
            contact_times = gait_events['right_contacts']
            
            if len(contact_times) > 1:
                # Calculate stride length (from one heel strike to next on same foot)
                start_indices = contact_times[:-1]
                end_indices = contact_times[1:]
                
                stride_lengths = []
                for start, end in zip(start_indices, end_indices):
                    if start < len(marker_data.get('COM', [])) and end < len(marker_data.get('COM', [])):
                        start_pos = marker_data['COM'][start]
                        end_pos = marker_data['COM'][end]
                        stride_len = np.sqrt((end_pos[0] - start_pos[0])**2 + (end_pos[1] - start_pos[1])**2)
                        stride_lengths.append(stride_len)
                
                if stride_lengths:
                    params['stride_length'] = np.mean(stride_lengths)
                    
                    # Calculate cadence (steps per minute)
                    gait_cycle_time = np.mean(np.diff(gait_events['right_contacts'])) / 100  # Assuming 100 Hz
                    params['cadence'] = 60 / gait_cycle_time  # steps per minute
                    
                    # Calculate walking speed
                    params['walking_speed'] = params['stride_length'] / gait_cycle_time
        
        # Calculate step width (lateral distance between feet)
        if 'right_heel' in marker_data and 'left_heel' in marker_data:
            # Average distance between right and left heel markers
            right_heel = marker_data['right_heel']
            left_heel = marker_data['left_heel']
            
            # Calculate step width as average lateral distance
            step_widths = np.abs(right_heel[:, 1] - left_heel[:, 1])  # Y-axis is lateral
            params['step_width'] = np.mean(step_widths)
        
        return params
    
    def _calculate_kinematic_parameters(self, marker_data, gait_events):
        """
        Calculate joint kinematic parameters throughout gait cycle
        """
        kinematics = {}
        
        # Calculate joint angles using marker positions
        # This requires defining anatomical coordinate systems
        # For simplicity, we'll use basic vector calculations
        
        if all(foot in marker_data for foot in ['right_heel', 'right_toe', 'left_heel', 'left_toe']):
            # Calculate ankle angles based on foot segment orientation
            right_ankle_angles = self._calculate_ankle_angles(
                marker_data['right_heel'], 
                marker_data['right_toe']
            )
            left_ankle_angles = self._calculate_ankle_angles(
                marker_data['left_heel'], 
                marker_data['left_toe']
            )
            
            kinematics['right_ankle'] = right_ankle_angles
            kinematics['left_ankle'] = left_ankle_angles
        
        return kinematics
    
    def _calculate_ankle_angles(self, heel_marker, toe_marker):
        """
        Calculate ankle angles based on foot segment orientation
        """
        ankle_angles = []
        
        # For each time point, calculate foot angle relative to horizontal
        for i in range(len(heel_marker)):
            heel_pos = heel_marker[i]
            toe_pos = toe_marker[i]
            
            # Vector from heel to toe
            foot_vector = toe_pos - heel_pos
            foot_vector[2] = 0  # Project to horizontal plane for dorsiflexion/plantarflexion
            
            # Calculate angle with positive x-axis (forward direction)
            angle = np.arctan2(foot_vector[1], foot_vector[0])  # Simplified
            
            ankle_angles.append(angle)
        
        return np.array(ankle_angles)
    
    def _calculate_kinetic_parameters(self, force_plate_data, gait_events):
        """
        Calculate kinetic parameters from force plate data
        """
        kinetics = {}
        
        if force_plate_data is not None:
            # Calculate ground reaction forces and moments
            GRF = force_plate_data['forces']  # [Fx, Fy, Fz] in Newtons
            COP = force_plate_data['COP']    # Center of pressure [x, y] in meters
            
            # Calculate impulses
            dt = 1/1000  # Assume 1000 Hz force data
            impulses = np.cumsum(GRF, axis=0) * dt
            
            kinetics['GRF'] = GRF
            kinetics['COP'] = COP
            kinetics['impulses'] = impulses
            
            # Calculate vertical impulse (supports body weight)
            v_impulse = np.trapz(GRF[:, 2], dx=dt)  # Integral of vertical GRF
            kinetics['vertical_impulse'] = v_impulse
        
        return kinetics
    
    def _estimate_muscle_activation(self, marker_data, gait_events):
        """
        Estimate muscle activation patterns based on kinematics
        This is a simplified simulation based on EMG literature
        """
        # Define phases of gait cycle
        # Each phase has characteristic muscle activation patterns
        muscle_activation = {
            'gastrocnemius': np.zeros(100),  # 100 points representing gait cycle
            'soleus': np.zeros(100),
            'tibialis_anterior': np.zeros(100),
            'vastus_lateralis': np.zeros(100),
            'hamstrings': np.zeros(100),
            'gluteus_maximus': np.zeros(100)
        }
        
        # Define activation bursts based on gait phase
        # Initial contact - heel strike
        muscle_activation['gastrocnemius'][5:15] = np.linspace(0, 0.8, 10)  # Pre-activation
        muscle_activation['gastrocnemius'][15:35] = 0.8  # Peak during loading response
        
        # Terminal stance - push off
        muscle_activation['gastrocnemius'][75:85] = np.linspace(0.3, 1.0, 10)  # Push-off burst
        muscle_activation['soleus'][75:85] = np.linspace(0.2, 0.9, 10)
        
        # Swing phase preparation
        muscle_activation['tibialis_anterior'][85:95] = np.linspace(0, 0.7, 10)  # Foot clearance
        
        return muscle_activation
    
    def compare_to_normal_gait(self, analyzed_gait, subject_height):
        """
        Compare subject's gait to normal values scaled by height
        """
        comparison = {}
        
        # Scale normal values by subject height ratio
        height_ratio = subject_height / 1.7  # Normal is for 1.7m person
        
        # Compare spatiotemporal parameters
        norm_params = self.normal_gait_params.copy()
        
        for param_name, normal_val in norm_params.items():
            if param_name in ['cadence']:  # Not height-dependent
                scaled_normal = normal_val
            else:  # Height dependent parameters
                scaled_normal = normal_val * height_ratio
            
            subject_val = analyzed_gait['spatiotemporal'].get(param_name)
            if subject_val is not None:
                percent_diff = ((subject_val - scaled_normal) / scaled_normal) * 100
                comparison[param_name] = {
                    'subject_value': subject_val,
                    'normal_value': scaled_normal,
                    'percent_difference': percent_diff,
                    'within_normal_limits': abs(percent_diff) < 20  # Arbitrary threshold
                }
            else:
                comparison[param_name] = {
                    'subject_value': 'Not Calculated',
                    'normal_value': scaled_normal,
                    'percent_difference': 'N/A',
                    'within_normal_limits': False
                }
        
        return comparison

class GaitPhaseDetector:
    """
    Advanced gait phase detection and classification
    """
    def __init__(self):
        # Define gait phases and their characteristics
        self.gait_phases = {
            'Loading Response': {'start': 0, 'end': 10, 'description': 'Initial ground contact, shock absorption'},
            'Midstance': {'start': 10, 'end': 30, 'description': 'Single limb support, progression'},
            'Terminal Stance': {'start': 30, 'end': 50, 'description': 'Forward progression, heel rise'},
            'Preswing': {'start': 50, 'end': 60, 'description': 'Toe off preparation'},
            'Initial Swing': {'start': 60, 'end': 70, 'description': 'Toe clearance, acceleration'},
            'Midswing': {'start': 70, 'end': 85, 'description': 'Limb advancement'},
            'Terminal Swing': {'start': 85, 'end': 100, 'description': 'Limb deceleration, preparation for contact'}
        }
    
    def classify_gait_phases(self, joint_angles, force_data=None, emg_data=None):
        """
        Classify gait cycle into distinct phases using multiple data sources
        """
        phase_classifications = []
        
        # For each point in the gait cycle, determine which phase it belongs to
        num_points = len(next(iter(joint_angles.values())))  # Assume all have same length
        
        for i in range(num_points):
            # Use joint angle patterns to classify phase
            phase = self._classify_single_point(
                {key: joint_angles[key][i] for key in joint_angles},
                force_data[i] if force_data is not None and i < len(force_data) else None,
                emg_data[i] if emg_data is not None and i < len(emg_data) else None
            )
            
            phase_classifications.append(phase)
        
        return phase_classifications
    
    def _classify_single_point(self, joint_angles, force_data, emg_data):
        """
        Classify a single point in the gait cycle
        """
        # Simplified classification based on joint angles
        hip_flexion = joint_angles.get('hip_flexion', 0)
        knee_flexion = joint_angles.get('knee_flexion', 0)
        ankle_angle = joint_angles.get('ankle_angle', 0)
        
        # Phase classification based on angle ranges (simplified)
        if hip_flexion > 25 and knee_flexion > 15:  # Early stance with flexed joints
            return 'Loading Response'
        elif hip_flexion > 10 and hip_flexion < 25:  # Mid-stance
            return 'Midstance'
        elif hip_flexion < 10 and knee_flexion < 10:  # Late stance with extending joints
            if force_data is not None and force_data[2] > 800:  # High vertical GRF
                return 'Terminal Stance'
            else:
                return 'Preswing'
        elif hip_flexion < 0 and knee_flexion > 30:  # Swing phase with limb flexed
            if knee_flexion > 60:
                return 'Initial Swing'
            elif knee_flexion > 40:
                return 'Midswing'
            else:
                return 'Terminal Swing'
        else:
            return 'Unspecified'  # Could not classify

def analyze_human_gait_patterns():
    """
    Demonstrate gait analysis with sample data
    """
    print("Analyzing Human Gait Patterns...")
    
    gait_analyzer = GaitAnalysis()
    
    # Create simulated marker data for demonstration
    # This would normally come from motion capture
    time = np.linspace(0, 2, 200)  # 2 seconds, 100 Hz sampling
    
    # Simulate heel marker trajectories for one gait cycle
    right_heel_x = 0.5 + 0.7 * time / 2  # Heel moves forward
    right_heel_y = 0.05 * np.sin(2 * np.pi * time)  # Slight lateral sway
    right_heel_z = -0.02 + 0.01 * np.sin(4 * np.pi * time)  # Small vertical movement
    
    right_heel_trajectory = np.column_stack([right_heel_x, right_heel_y, right_heel_z])
    
    left_heel_x = 0.5 + 0.7 * time / 2
    left_heel_y = -0.05 * np.sin(2 * np.pi * time)
    left_heel_z = -0.02 + 0.01 * np.sin(4 * np.pi * time)
    
    left_heel_trajectory = np.column_stack([left_heel_x, left_heel_y, left_heel_z])
    
    # Create marker data dictionary
    marker_data = {
        'right_heel': right_heel_trajectory,
        'left_heel': left_heel_trajectory,
        # Add other markers as needed
    }
    
    # Analyze the gait
    analysis = gait_analyzer.analyze_gait_cycle(marker_data)
    
    print(f"\nSpatiotemporal Parameters:")
    for param, value in analysis['spatiotemporal'].items():
        print(f"  {param}: {value}")
    
    print(f"\nComparison to Normal Gait (for 1.7m person):")
    comparison = gait_analyzer.compare_to_normal_gait(analysis, 1.7)
    for param, data in comparison.items():
        status = "✓" if data.get('within_normal_limits', False) else "✗"
        print(f"  {param}: {data.get('subject_value', 'N/A'):>8s} vs {data['normal_value']:>6.3f} normal {status}")

analyze_human_gait_patterns()
```

## Upper Extremity Biomechanics

### Arm Movement Biomechanics

Human arm movement has distinctive kinematic and kinetic patterns that differ from leg movement:

```python
class UpperExtremityAnalysis:
    """
    Analysis of upper extremity (arm) biomechanics
    """
    def __init__(self):
        # Anthropometric data for arms
        self.arm_data = {
            'upper_arm_length_ratio': 0.186,  # proportion of height
            'forearm_length_ratio': 0.146,
            'hand_length_ratio': 0.108,
            'upper_arm_mass_ratio': 0.028,
            'forearm_mass_ratio': 0.016,
            'hand_mass_ratio': 0.006
        }
        
        # Normal joint ranges of motion (degrees)
        self.normal_arm_rom = {
            'shoulder_flexion': (0, 180),
            'shoulder_extension': (0, 60),
            'shoulder_abduction': (0, 180),
            'shoulder_adduction': (0, 45),
            'shoulder_internal_rotation': (0, 90),
            'shoulder_external_rotation': (0, 90),
            'elbow_flexion': (0, 150),
            'elbow_extension': (0, 5),  # Usually negative - hyperextension
            'forearm_pronation': (0, 90),
            'forearm_supination': (0, 90),
            'wrist_flexion': (0, 80),
            'wrist_extension': (0, 70),
            'wrist_radial_deviation': (0, 20),
            'wrist_ulnar_deviation': (0, 30)
        }
    
    def analyze_reaching_movement(self, marker_data, task_description="reaching"):
        """
        Analyze reaching movement kinematics and kinematics
        marker_data: Dictionary containing marker trajectories
        task_description: Type of reaching task
        """
        analysis = {
            'task': task_description,
            'kinematics': {},
            'kinetics': {},
            'coordination': {},
            'efficiency': {}
        }
        
        # Calculate reaching path and kinematic measures
        if 'hand' in marker_data:
            hand_trajectory = marker_data['hand']
            
            # Calculate path length
            path_length = np.sum(np.sqrt(np.sum(np.diff(hand_trajectory, axis=0)**2, axis=1)))
            analysis['kinematics']['path_length'] = path_length
            
            # Calculate straightness (ratio of straight-line distance to actual path)
            start_pos = hand_trajectory[0]
            end_pos = hand_trajectory[-1]
            straight_distance = np.linalg.norm(end_pos - start_pos)
            straightness = straight_distance / path_length if path_length > 0 else 0
            analysis['kinematics']['straightness'] = straightness
            
            # Calculate movement time
            if 'timestamps' in marker_data:
                movement_time = marker_data['timestamps'][-1] - marker_data['timestamps'][0]
                analysis['kinematics']['movement_time'] = movement_time
                analysis['kinematics']['average_velocity'] = straight_distance / movement_time if movement_time > 0 else 0
            else:
                # Assume 100 Hz sampling for demonstration
                movement_time = len(hand_trajectory) / 100.0
                analysis['kinematics']['movement_time'] = movement_time
                analysis['kinematics']['average_velocity'] = straight_distance / movement_time if movement_time > 0 else 0
        
        # Analyze joint coordination patterns
        joint_coordination = self._analyze_joint_coordination(marker_data)
        analysis['coordination'] = joint_coordination
        
        # Calculate movement efficiency measures
        efficiency = self._calculate_efficiency(marker_data)
        analysis['efficiency'] = efficiency
        
        return analysis
    
    def _analyze_joint_coordination(self, marker_data):
        """
        Analyze coordination between different joints during reaching
        """
        coordination = {}
        
        # For this example, assume we can derive joint angles from markers
        # This would typically require marker setup that allows joint angle calculation
        
        if all(part in marker_data for part in ['shoulder', 'elbow', 'hand']):
            shoulder_traj = marker_data['shoulder']
            elbow_traj = marker_data['elbow']
            hand_traj = marker_data['hand']
            
            # Calculate joint angular velocities (rate of configuration change)
            # This is a simplified approach
            shoulder_angles = self._markers_to_joint_angles(shoulder_traj, elbow_traj)
            elbow_angles = self._markers_to_joint_angles(elbow_traj, hand_traj)
            
            # Calculate correlation between joints (coordination measure)
            if len(shoulder_angles) > 1 and len(elbow_angles) > 1:
                # Cross-correlation between shoulder and elbow
                correlation = np.corrcoef(shoulder_angles, elbow_angles)[0, 1]
                coordination['shoulder_elbow_coupling'] = correlation
        
        return coordination
    
    def _markers_to_joint_angles(self, proximal_marker, distal_marker):
        """
        Convert marker positions to joint angle approximations
        """
        # Calculate angle of limb segment relative to vertical
        segment_vectors = distal_marker - proximal_marker
        # Simplified - just looking at y-z plane for arm flexion/extension
        angles = np.arctan2(segment_vectors[:, 0], segment_vectors[:, 2])  # relative to z-axis
        
        return angles
    
    def _calculate_efficiency(self, marker_data):
        """
        Calculate movement efficiency measures
        """
        efficiency = {}
        
        if 'hand' in marker_data:
            hand_trajectory = marker_data['hand']
            
            # Calculate number of velocity peaks (smoothness indicator)
            hand_velocity = np.gradient(hand_trajectory, axis=0)
            hand_speed = np.linalg.norm(hand_velocity, axis=1)
            
            # Find local maxima in speed profile
            from scipy.signal import find_peaks
            peaks, _ = find_peaks(hand_speed)
            efficiency['number_of_peaks'] = len(peaks)
            efficiency['smoothness_index'] = 1.0 / (1 + len(peaks))  # Fewer peaks = smoother
            
            # Calculate path efficiency (directness)
            start_to_end = np.linalg.norm(hand_trajectory[-1] - hand_trajectory[0])
            total_path_length = np.sum(np.sqrt(np.sum(np.diff(hand_trajectory, axis=0)**2, axis=1)))
            efficiency['path_efficiency'] = start_to_end / total_path_length if total_path_length > 0 else 0
        
        return efficiency
    
    def analyze_manipulation_tasks(self, marker_data, object_data=None):
        """
        Analyze manipulation tasks involving hand and finger movements
        """
        manipulation_analysis = {
            'grasping_pattern': {},
            'fine_motor_control': {},
            'object_interaction': {}
        }
        
        if 'hand' in marker_data and 'fingers' in marker_data:
            hand_pos = marker_data['hand']
            finger_pos = marker_data['fingers']
            
            # Calculate grip aperture (distance between thumb and fingers)
            grip_aperture = np.linalg.norm(finger_pos - hand_pos, axis=1)
            
            manipulation_analysis['fine_motor_control']['grip_aperture'] = grip_aperture
            manipulation_analysis['fine_motor_control']['grip_stability'] = np.std(grip_aperture)
        
        return manipulation_analysis
    
    def assess_arm_function(self, analysis_results, task_type="reaching"):
        """
        Assess arm function based on analysis results
        """
        assessment = {
            'functional_capacity': {},
            'movement_quality': {},
            'clinical_significance': {}
        }
        
        # Evaluate based on task type
        if task_type == "reaching":
            kinematics = analysis_results.get('kinematics', {})
            
            # Evaluate range and speed
            path_len = kinematics.get('path_length', 0)
            avg_vel = kinematics.get('average_velocity', 0)
            straightness = kinematics.get('straightness', 0)
            
            # Functional capacity scoring
            path_score = min(path_len / 0.5, 1.0)  # Normal reaching ~0.5m
            speed_score = min(avg_vel / 0.5, 1.0)  # Normal speed ~0.5 m/s
            straightness_score = straightness  # Closer to 1.0 is better
            
            assessment['functional_capacity']['reaching_ability'] = {
                'path_length_score': path_score,
                'speed_score': speed_score,
                'accuracy_score': straightness_score,
                'composite_score': (path_score + speed_score + straightness_score) / 3.0
            }
        
        return assessment

def analyze_upper_extremity_function():
    """
    Demonstrate upper extremity analysis
    """
    print("Analyzing Upper Extremity Function...")
    
    # Create simulated data for reaching movement
    time = np.linspace(0, 1.5, 150)  # 1.5 seconds of movement
    
    # Simulate reaching from (0.3, -0.2, 1.0) to (0.7, 0.1, 1.2)
    x_pos = 0.3 + (0.7 - 0.3) * (1 - np.cos(np.pi * time / 1.5)) / 2  # Smooth acceleration/deceleration
    y_pos = -0.2 + (0.1 - (-0.2)) * (1 - np.cos(np.pi * time / 1.5)) / 2
    z_pos = 1.0 + (1.2 - 1.0) * (1 - np.cos(np.pi * time / 1.5)) / 2
    
    hand_trajectory = np.column_stack([x_pos, y_pos, z_pos])
    
    # Add some noise to simulate real movement
    noise_level = 0.005  # 5mm noise
    hand_trajectory += noise_level * np.random.randn(*hand_trajectory.shape)
    
    # Create marker data
    marker_data = {
        'hand': hand_trajectory,
        # In a real analysis, we'd have shoulder, elbow, etc. markers
    }
    
    # Analyze the movement
    arm_analyzer = UpperExtremityAnalysis()
    analysis = arm_analyzer.analyze_reaching_movement(marker_data)
    
    print(f"\nKinematic Analysis:")
    for param, value in analysis['kinematics'].items():
        if isinstance(value, float):
            print(f"  {param}: {value:.3f}")
        else:
            print(f"  {param}: {value}")
    
    print(f"\nEfficiency Measures:")
    for param, value in analysis['efficiency'].items():
        if isinstance(value, float):
            print(f"  {param}: {value:.3f}")
        else:
            print(f"  {param}: {value}")
    
    # Assess function
    assessment = arm_analyzer.assess_arm_function(analysis)
    print(f"\nFunctional Assessment:")
    for category, measures in assessment.items():
        for measure, values in measures.items():
            if isinstance(values, dict):
                for submeasure, score in values.items():
                    if isinstance(score, float):
                        print(f"  {submeasure}: {score:.3f}")
                    else:
                        print(f"  {submeasure}: {score}")

analyze_upper_extremity_function()

class ManipulationAnalyzer:
    """
    Analysis of manipulation tasks and fine motor control
    """
    def __init__(self):
        # Parameters for manipulation analysis
        self.manipulation_thresholds = {
            'precision_grip_force': 5.0,  # Normal grip force in Newtons
            'gross_manual_dexterity_time': 30.0,  # Normal time for peg test in seconds
            'manual_dexterity_score': 20.0  # Normal score for dexterity test
        }
    
    def analyze_grasp_and_transport(self, marker_data, object_properties=None):
        """
        Analyze grasp and transport movements
        """
        analysis = {
            'transport_phase': {},
            'grasp_phase': {},
            'release_phase': {}
        }
        
        if 'hand' in marker_data:
            hand_pos = marker_data['hand']
            hand_vel = np.gradient(hand_pos, axis=0) * 100  # Assuming 100 Hz, so *100 for units
            
            # Identify transport phase (when moving to target)
            speed_threshold = 0.05  # m/s
            transport_mask = np.linalg.norm(hand_vel, axis=1) > speed_threshold
            
            # Calculate transport smoothness
            transport_segments = self._segment_movement(hand_pos, transport_mask)
            for i, segment in enumerate(transport_segments):
                if len(segment) > 10:  # Long enough to analyze
                    curvature = self._calculate_curvature(segment)
                    analysis['transport_phase'][f'segment_{i}_curvature'] = curvature
        
        return analysis
    
    def _segment_movement(self, positions, phase_mask):
        """
        Segment movement into distinct phases
        """
        segments = []
        current_segment = []
        
        for i, is_phase in enumerate(phase_mask):
            if is_phase:
                current_segment.append(positions[i])
            else:
                if current_segment:
                    segments.append(np.array(current_segment))
                    current_segment = []
        
        if current_segment:
            segments.append(np.array(current_segment))
        
        return segments
    
    def _calculate_curvature(self, trajectory):
        """
        Calculate local curvature of trajectory
        Higher curvature = less straight movement
        """
        if len(trajectory) < 3:
            return 0
        
        # Calculate curvature using three-point method
        curvatures = []
        for i in range(1, len(trajectory) - 1):
            p1 = trajectory[i-1]
            p2 = trajectory[i]
            p3 = trajectory[i+1]
            
            # Vectors
            v1 = p2 - p1
            v2 = p3 - p2
            
            # Angle between vectors
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
            angle = np.arccos(np.clip(cos_angle, -1, 1))
            
            # Curvature is inverse of radius of curvature
            chord_length = np.linalg.norm(p3 - p1)
            if chord_length > 1e-8:
                curvature = angle / chord_length
            else:
                curvature = 0
            
            curvatures.append(curvature)
        
        return np.mean(curvatures) if curvatures else 0

def analyze_manipulation():
    """
    Demonstrate manipulation analysis
    """
    print("\nAnalyzing Manipulation Tasks...")
    
    # Simulate hand movement for pick-and-place task
    time = np.linspace(0, 3, 300)  # 3 seconds
    
    # Movement phases: reach, grasp, lift, transport, release, return
    reach_duration = 0.8
    grasp_duration = 0.3
    lift_duration = 0.4
    transport_duration = 1.0
    release_duration = 0.3
    return_duration = 0.2
    
    positions = []
    
    # Reach phase
    for t in time[time <= reach_duration]:
        x = 0.2 + (0.3 - 0.2) * (1 - np.cos(np.pi * t / reach_duration)) / 2
        y = -0.3
        z = 0.2
        positions.append([x, y, z])
    
    # Grasp phase (minimal movement)
    grasp_start = reach_duration
    grasp_end = grasp_start + grasp_duration
    for t in time[(time > grasp_start) & (time <= grasp_end)]:
        positions.append([0.3, -0.3, 0.2])  # Hold position while grasping
    
    # Lift phase
    lift_start = grasp_end
    lift_end = lift_start + lift_duration
    for t in time[(time > lift_start) & (time <= lift_end)]:
        x = 0.3
        y = -0.3
        z = 0.2 + (0.4 - 0.2) * (1 - np.cos(np.pi * (t - lift_start) / lift_duration)) / 2
        positions.append([x, y, z])
    
    # Transport phase
    trans_start = lift_end
    trans_end = trans_start + transport_duration
    for t in time[(time > trans_start) & (time <= trans_end)]:
        x = 0.3 + (0.6 - 0.3) * (1 - np.cos(np.pi * (t - trans_start) / transport_duration)) / 2
        y = -0.3
        z = 0.4  # Maintain height
        positions.append([x, y, z])
    
    hand_trajectory = np.array(positions)
    
    # Add noise
    hand_trajectory += 0.002 * np.random.randn(*hand_trajectory.shape)
    
    # Analyze
    manip_analyzer = ManipulationAnalyzer()
    analysis = manip_analyzer.analyze_grasp_and_transport({
        'hand': hand_trajectory
    })
    
    print(f"Transport phase analysis:")
    for key, value in analysis['transport_phase'].items():
        print(f"  {key}: {value:.4f}")

analyze_manipulation()
```

## Balance and Posture Control

### Human Balance Control Strategies

Human balance involves multiple control strategies and sensory integration:

```python
class BalanceControlAnalysis:
    """
    Analysis of human balance and posture control mechanisms
    """
    def __init__(self):
        # Sensory weights in balance control
        self.sensory_weights = {
            'vestibular': 0.4,
            'somatosensory': 0.4, 
            'visual': 0.2
        }
        
        # Balance control strategies
        self.control_strategies = {
            'ankle_strategy': {
                'range': 0.05,  # meters anterior/posterior
                'frequency': 1.0,  # Hz for small perturbations
                'gain': 1.2  # Feedback gain
            },
            'hip_strategy': {
                'range': 0.15,  # meters, larger range
                'frequency': 0.5,  # Hz for larger perturbations
                'gain': 0.8
            },
            'stepping_strategy': {
                'onset_threshold': 0.12,  # meters CoM-BoS distance
                'latency': 0.2  # seconds
            }
        }
        
        # Normal sway parameters (Romberg Quotient related)
        self.normal_sway_params = {
            'eyes_open_area': 50,  # mm²
            'eyes_closed_area': 100,  # mm² (increases with visual dependence)
            'mean_velocity_open': 5.0,  # mm/s
            'mean_velocity_closed': 10.0,  # mm/s
            'frequency_centroid_open': 0.5,  # Hz
            'frequency_centroid_closed': 0.8  # Hz
        }
    
    def analyze_postural_sway(self, cop_data, sampling_rate=100):
        """
        Analyze center of pressure (COP) data for balance assessment
        cop_data: Time series of COP positions [x, y] in mm
        """
        analysis = {
            'spatial_measures': {},
            'temporal_measures': {},
            'frequency_measures': {},
            'control_strategy_indicators': {}
        }
        
        # Convert to numpy array if needed
        cop = np.array(cop_data)
        if cop.ndim == 1:
            cop = cop.reshape(-1, 1)
        
        if cop.shape[1] >= 2:
            cop_x = cop[:, 0]  # Anterior-posterior
            cop_y = cop[:, 1]  # Medial-lateral
        else:
            cop_x = cop.flatten()
            cop_y = np.zeros_like(cop_x)  # No medial-lateral data
        
        dt = 1.0 / sampling_rate
        
        # Spatial measures
        analysis['spatial_measures']['x_range'] = np.ptp(cop_x)  # Peak-to-peak range
        analysis['spatial_measures']['y_range'] = np.ptp(cop_y)
        analysis['spatial_measures']['x_std'] = np.std(cop_x)
        analysis['spatial_measures']['y_std'] = np.std(cop_y)
        analysis['spatial_measures']['total_area'] = np.pi * np.std(cop_x) * np.std(cop_y)
        
        # Velocity calculations
        vx = np.gradient(cop_x) / dt
        vy = np.gradient(cop_y) / dt
        velocities = np.sqrt(vx**2 + vy**2)
        
        analysis['temporal_measures']['mean_velocity'] = np.mean(velocities)
        analysis['temporal_measures']['max_velocity'] = np.max(velocities)
        
        # Frequency domain analysis
        frequencies, power_spectrum_x = self._power_spectrum(cop_x, dt)
        frequencies, power_spectrum_y = self._power_spectrum(cop_y, dt)
        
        analysis['frequency_measures']['freq_centroid_x'] = self._frequency_centroid(frequencies, power_spectrum_x)
        analysis['frequency_measures']['freq_centroid_y'] = self._frequency_centroid(frequencies, power_spectrum_y)
        analysis['frequency_measures']['spectral_peaks'] = self._find_spectral_peaks(frequencies, power_spectrum_x)
        
        # Control strategy indicators
        analysis['control_strategy_indicators']['sway_regularity'] = self._assess_sway_regularity(velocities)
        analysis['control_strategy_indicators']['frequency_profile'] = self._assess_frequency_profile(
            analysis['frequency_measures']['freq_centroid_x'],
            analysis['frequency_measures']['freq_centroid_y']
        )
        
        return analysis
    
    def _power_spectrum(self, signal, dt):
        """
        Calculate power spectrum using FFT
        """
        # Apply windowing to reduce spectral leakage
        windowed = signal * np.hanning(len(signal))
        
        fft = np.fft.fft(windowed)
        magnitude = np.abs(fft) / len(signal)
        power = magnitude**2
        
        # Create frequency axis
        freqs = np.fft.fftfreq(len(signal), dt)
        
        # Take only positive frequencies
        pos_mask = freqs >= 0
        freqs = freqs[pos_mask]
        power = power[pos_mask]
        
        return freqs, power
    
    def _frequency_centroid(self, frequencies, power_spectrum):
        """
        Calculate frequency centroid (center of mass of power spectrum)
        """
        if len(frequencies) == 0:
            return 0.0
        
        # Weighted average of frequencies
        weighted_sum = np.sum(frequencies * power_spectrum)
        total_power = np.sum(power_spectrum)
        
        return weighted_sum / total_power if total_power > 0 else 0.0
    
    def _find_spectral_peaks(self, frequencies, power_spectrum, prominence=None):
        """
        Find peaks in the power spectrum
        """
        from scipy.signal import find_peaks
        
        if prominence is None:
            # Automatic prominence based on 5% of max power
            prominence = 0.05 * np.max(power_spectrum)
        
        peaks, properties = find_peaks(power_spectrum, prominence=prominence)
        
        peak_info = []
        for pk in peaks:
            if 0 < frequencies[pk] < 10:  # Only show peaks in typical physiological range
                peak_info.append({
                    'frequency': frequencies[pk],
                    'power': power_spectrum[pk],
                    'prominence': properties['prominences'][list(peaks).index(pk)]
                })
        
        return peak_info
    
    def _assess_sway_regularity(self, velocities):
        """
        Assess regularity of postural sway
        """
        # Calculate sample entropy or regularity index
        # For simplicity, use coefficient of variation of velocities
        mean_vel = np.mean(velocities)
        std_vel = np.std(velocities)
        
        # Low coefficient of variation = regular movement
        cv = std_vel / mean_vel if mean_vel > 0 else 1.0
        
        # Convert to regularity index (higher = more regular)
        regularity = 1.0 / (1.0 + cv)
        return regularity
    
    def _assess_frequency_profile(self, fc_x, fc_y):
        """
        Assess frequency profile for balance control strategy inference
        """
        # Low frequencies (0.05-0.5 Hz) dominated by ankle strategy
        # Higher frequencies (>0.5 Hz) may indicate hip strategy or poor control
        
        if fc_x < 0.5 and fc_y < 0.5:
            return 'ankle_strategy_dominant'
        elif fc_x > 0.8 or fc_y > 0.8:
            return 'hip_strategy_or_instability'
        else:
            return 'mixed_control_strategy'
    
    def detect_balance_control_strategy(self, cop_data, time_derivatives=None, sampling_rate=100):
        """
        Detect which balance control strategy is being used
        """
        # Calculate COP velocity and acceleration
        cop = np.array(cop_data)
        dt = 1.0 / sampling_rate
        
        if time_derivatives is None:
            vx = np.gradient(cop[:, 0], dt)
            vy = np.gradient(cop[:, 1], dt)
            ax = np.gradient(vx, dt)
            ay = np.gradient(vy, dt)
        else:
            vx, vy = time_derivatives['velocity'].T if 'velocity' in time_derivatives else (None, None)
            ax, ay = time_derivatives['acceleration'].T if 'acceleration' in time_derivatives else (None, None)
        
        # Strategy detection based on sway characteristics
        strategy_indicators = {
            'ankle_strategy': self._is_using_ankle_strategy(cop, np.array([vx, vy]).T if vx is not None else None),
            'hip_strategy': self._is_using_hip_strategy(cop, np.array([ax, ay]).T if ax is not None else None),
            'stepping_imminent': self._is_stepping_imminent(cop)
        }
        
        return strategy_indicators
    
    def _is_using_ankle_strategy(self, cop, velocities=None):
        """
        Assess if ankle strategy is being used
        """
        # Ankle strategy: small amplitude, low frequency oscillations
        x_std = np.std(cop[:, 0]) if cop.shape[1] > 0 else 0
        y_std = np.std(cop[:, 1]) if cop.shape[1] > 1 else 0
        
        sway_amplitude = np.sqrt(x_std**2 + y_std**2)
        
        # If velocities provided, assess frequency content
        if velocities is not None:
            speed = np.linalg.norm(velocities, axis=1)
            mean_speed = np.mean(speed)
            # Ankle strategy: lower overall velocity
            return sway_amplitude < 10 and mean_speed < 5  # Thresholds in mm units
        
        return sway_amplitude < 10  # Threshold in mm
    
    def _is_using_hip_strategy(self, cop, accelerations=None):
        """
        Assess if hip strategy is being used
        """
        # Hip strategy: larger amplitude, higher frequency oscillations
        x_std = np.std(cop[:, 0] if cop.shape[1] > 0 else np.zeros(len(cop)))
        y_std = np.std(cop[:, 1] if cop.shape[1] > 1 else np.zeros(len(cop)))
        
        sway_amplitude = np.sqrt(x_std**2 + y_std**2)
        
        if accelerations is not None:
            acc = np.linalg.norm(accelerations, axis=1)
            mean_acc = np.mean(acc)
            # Hip strategy: higher acceleration
            return sway_amplitude > 15 and mean_acc > 10  # Thresholds in mm/s^2
        
        return sway_amplitude > 15  # Threshold in mm
    
    def _is_stepping_imminent(self, cop):
        """
        Assess if stepping strategy might be needed
        """
        # Calculate distance from COP to convex hull of feet (base of support)
        # For now, use simple threshold
        x_range = np.ptp(cop[:, 0]) if cop.shape[1] > 0 else 0
        y_range = np.ptp(cop[:, 1]) if cop.shape[1] > 1 else 0
        
        max_excursion = np.sqrt(x_range**2 + y_range**2)
        
        # If COP excursion is large, stepping may be imminent
        return max_excursion > 20  # Threshold in mm (typical foot length)
    
    def assess_balance_performance(self, cop_analysis, condition="eyes_open"):
        """
        Assess balance performance based on COP analysis
        """
        performance = {
            'sway_magnitude': {},
            'sway_velocity': {},
            'frequency_characteristics': {},
            'clinical_interpretation': ''
        }
        
        # Assess sway magnitude
        area = cop_analysis['spatial_measures'].get('total_area', 0)
        norm_area = self.normal_sway_params[f'eyes_{"open" if "open" in condition.lower() else "closed"}_area']
        performance['sway_magnitude']['area_ratio'] = area / norm_area
        performance['sway_magnitude']['stability_index'] = max(1.0 - area/norm_area, 0)
        
        # Assess sway velocity
        mean_vel = cop_analysis['temporal_measures'].get('mean_velocity', 0)
        norm_vel = self.normal_sway_params[f'mean_velocity_{"open" if "open" in condition.lower() else "closed"}']
        performance['sway_velocity']['velocity_ratio'] = mean_vel / norm_vel
        performance['sway_velocity']['velocity_stability'] = max(1.0 - mean_vel/norm_vel, 0)
        
        # Assess frequency characteristics
        fc_x = cop_analysis['frequency_measures'].get('freq_centroid_x', 0)
        fc_y = cop_analysis['frequency_measures'].get('freq_centroid_y', 0)
        norm_fc = self.normal_sway_params[f'frequency_centroid_{"open" if "open" in condition.lower() else "closed"}']
        
        # Composite score
        stability_score = (
            performance['sway_magnitude']['stability_index'] * 0.5 +
            performance['sway_velocity']['velocity_stability'] * 0.3 +
            (1 - abs(fc_x - norm_fc)/norm_fc) * 0.2  # Frequency stability
        )
        
        # Interpretation
        if stability_score > 0.8:
            interpretation = "Excellent balance control. Minimal sway with appropriate control strategies."
        elif stability_score > 0.6:
            interpretation = "Good balance control. Mild increase in sway but stable."
        elif stability_score > 0.4:
            interpretation = "Fair balance control. Increased sway with possible strategy changes."
        else:
            interpretation = "Poor balance control. Significant instability requiring clinical attention."
        
        performance['clinical_interpretation'] = interpretation
        performance['composite_stability_score'] = stability_score
        
        return performance

def analyze_balance_control():
    """
    Demonstrate balance control analysis
    """
    print("Analyzing Balance Control...")
    
    # Simulate COP data (in mm)
    duration = 30  # seconds
    sampling_rate = 100  # Hz
    total_samples = duration * sampling_rate
    
    time = np.linspace(0, duration, total_samples)
    
    # Simulate normal quiet standing (combination of low and high frequency oscillations)
    cop_x = (
        2 * np.sin(0.5 * 2 * np.pi * time) +  # Low frequency (hip sway)
        1 * np.sin(1.5 * 2 * np.pi * time) +  # Higher frequency (ankle adjustments)  
        0.5 * np.random.randn(total_samples)    # Noise
    )
    
    cop_y = (
        1.5 * np.sin(0.4 * 2 * np.pi * time) +
        0.8 * np.sin(1.2 * 2 * np.pi * time) +
        0.4 * np.random.randn(total_samples)
    )
    
    # Combine into COP data
    cop_data = np.column_stack([cop_x, cop_y])
    
    # Analyze balance
    balance_analyzer = BalanceControlAnalysis()
    cop_analysis = balance_analyzer.analyze_postural_sway(cop_data, sampling_rate=sampling_rate)
    
    print(f"\nCOP Analysis Results:")
    print(f"  Spatial measures:")
    for k, v in cop_analysis['spatial_measures'].items():
        print(f"    {k}: {v:.3f}")
    
    print(f"  Temporal measures:")
    for k, v in cop_analysis['temporal_measures'].items():
        print(f"    {k}: {v:.3f}")
    
    print(f"  Frequency measures:")
    for k, v in cop_analysis['frequency_measures'].items():
        if isinstance(v, float):
            print(f"    {k}: {v:.3f}")
        else:
            print(f"    {k}: {v}")
    
    # Assess balance performance
    performance = balance_analyzer.assess_balance_performance(cop_analysis, condition="eyes_open")
    print(f"\nBalance Performance:")
    print(f"  Composite Stability Score: {performance['composite_stability_score']:.3f}")
    print(f"  Clinical Interpretation: {performance['clinical_interpretation']}")
    
    # Detect control strategy
    strategy = balance_analyzer.detect_balance_control_strategy(cop_data, sampling_rate=sampling_rate)
    print(f"\nControl Strategy Indicators:")
    for strat, indicator in strategy.items():
        print(f"  {strat}: {indicator}")

analyze_balance_control()
```

## Energy Efficiency in Human Movement

### Metabolic Cost of Transport

Humans are remarkably efficient at locomotion, and understanding this efficiency can inform humanoid design:

```python
class EnergyEfficiencyAnalyzer:
    """
    Analysis of energy efficiency in human movement
    """
    def __init__(self):
        # Human energy values (typical values)
        self.baseline_metabolic_rates = {
            'basal_metabolic_rate': 4.2,  # W/kg body mass
            'resting_oxygen_cost': 3.5,  # ml O2/kg/min (definition of 1 MET)
            'walking_metabolic_rate': {
                'speed_0.5m_s': 2.9,  # METs
                'speed_1.0m_s': 3.3,
                'speed_1.5m_s': 3.8,
                'speed_2.0m_s': 5.0,
                'speed_2.5m_s': 7.0
            },
            'running_metabolic_rate': {
                'speed_2.5m_s': 7.0,  # METs
                'speed_3.0m_s': 8.5,
                'speed_3.5m_s': 10.0,
                'speed_4.0m_s': 11.5
            }
        }
        
        # Efficiency values for different activities
        self.mechanical_efficiencies = {
            'level_walking': 0.15,  # 15% efficiency
            'uphill_walking': 0.25,  # 25% efficiency - better than level walking
            'level_running': 0.12,   # 12% efficiency
            'cycling': 0.23,         # 23% efficiency
            'swimming': 0.08         # 8% efficiency
        }
    
    def calculate_metabolic_cost(self, subject_mass, movement_data):
        """
        Calculate metabolic cost of movement based on kinematic data
        movement_data: dictionary containing 'speed', 'duration', 'terrain' info
        """
        # Extract movement parameters
        speed = movement_data.get('speed', 1.0)  # m/s
        duration = movement_data.get('duration', 600)  # seconds (10 minutes)
        terrain = movement_data.get('terrain', 'level')
        grade = movement_data.get('incline', 0)  # decimal (0.1 = 10% grade)
        
        # Estimate metabolic rate based on speed and terrain
        met_rate = self._estimate_metabolic_rate(speed, terrain, grade)
        
        # Calculate total energy expenditure
        energy_joules = met_rate * subject_mass * duration * 6.12  # Convert METs to J/kg/s
        
        # Calculate cost of transport (energy per unit weight per unit distance)
        distance = speed * duration
        cot = energy_joules / (subject_mass * 9.81 * distance) if distance > 0 else float('inf')
        
        return {
            'metabolic_rate': met_rate,
            'total_energy_expenditure': energy_joules,
            'cost_of_transport': cot,
            'energy_per_km': energy_joules / max(distance / 1000, 0.001) if distance > 0 else 0,
            'oxygen_consumption': met_rate * 3.5 * duration / 60  # ml O2 consumed
        }
    
    def _estimate_metabolic_rate(self, speed, terrain, grade):
        """
        Estimate metabolic rate based on movement parameters
        Uses various equations from literature
        """
        if terrain == 'level':
            # Use ACSM equation for walking
            if speed < 1.34:  # Walking
                # Mc Ardle, Katch & Katch (2010): VO2 = (0.1 * speed) + (1.8 x speed x gravity) + 3.5
                # Converted to METs (multiply by 2.2 for km/h, then divide by 3.5 to get MET)
                speed_kmh = speed * 3.6  # Convert m/s to km/h
                vo2 = (0.1 * speed * 60) + (1.8 * speed * grade * 60) + 3.5  # ml/kg/min
                met_rate = vo2 / 3.5
            else:  # Running
                # For running: VO2 = (0.2 * speed) + (0.9 * speed * grade) + 3.5
                vo2 = (0.2 * speed * 60) + (0.9 * speed * grade * 60) + 3.5
                met_rate = vo2 / 3.5
        else:  # Uphill/other terrain
            # Add grade effect
            if speed < 1.34:  # Walking
                vo2 = (0.1 * speed * 60) + (1.8 * speed * grade * 60) + 3.5
            else:  # Running
                vo2 = (0.2 * speed * 60) + (0.9 * speed * grade * 60) + 3.5
            met_rate = vo2 / 3.5
        
        return max(met_rate, 1.0)  # Metabolic rate cannot be below resting
    
    def calculate_economy(self, subject_mass, movement_data, performance_metric):
        """
        Calculate economy of movement (performance per unit energy)
        performance_metric: specific measure based on task
        """
        # For running: economy = time to complete distance / energy expenditure
        # For walking: economy = distance covered / energy per unit distance
        # Etc.
        
        metabolic_data = self.calculate_metabolic_cost(subject_mass, movement_data)
        energy_expenditure = metabolic_data['total_energy_expenditure']
        
        # For different tasks, economy has different meanings
        if 'distance' in movement_data:
            distance = movement_data['distance']
            economy = distance / (energy_expenditure + 1e-8)  # m/J
        elif 'work_done' in movement_data:
            work = movement_data['work_done']
            economy = work / (energy_expenditure + 1e-8)  # J/J (efficiency)
        else:
            # Default: efficiency of movement
            speed = movement_data.get('speed', 1.0)
            duration = movement_data.get('duration', 600)
            distance = speed * duration
            economy = distance / (energy_expenditure + 1e-8)
        
        return {
            'economy': economy,
            'energy_expenditure': energy_expenditure,
            'performance': movement_data.get('distance') or (speed * duration),
            'efficiency': economy * 100  # percentage
        }
    
    def compare_efficiency_across_modes(self, subject_mass, speed_range):
        """
        Compare energy efficiency across different locomotion modes
        """
        results = {}
        
        for mode in self.mechanical_efficiencies.keys():
            # Calculate energy cost per unit distance for each mode
            # This is simplified but demonstrates the concept
            
            if mode == 'level_walking':
                # Walking metabolic cost: about 3.8 METs at 1.5 m/s
                met_rate = self.baseline_metabolic_rates['walking_metabolic_rate']['speed_1_5m_s']
                cost_per_km = (met_rate * subject_mass * 6.12 * 1000) / (speed_range * 60)  # J/kg/km
                
            elif mode == 'level_running':
                # Running metabolic cost: about 8.5 METs at 3.0 m/s
                met_rate = self.baseline_metabolic_rates['running_metabolic_rate']['speed_3_0m_s']
                speed_for_running = 3.0  # m/s
                cost_per_km = (met_rate * subject_mass * 6.12 * 1000) / (speed_for_running * 60)
                
            elif mode == 'cycling':
                # Cycling is more efficient, ~1.5 W/kg at moderate intensity
                power_per_kg = 1.5
                cost_per_km = (power_per_kg * subject_mass * 60) / speed_range  # J/kg/km
                
            else:
                # Default - use mechanical efficiency
                mech_eff = self.mechanical_efficiencies[mode]
                power_per_kg = 4.0 / mech_eff  # Higher efficiency = lower power needed
                cost_per_km = (power_per_kg * subject_mass * 60) / speed_range
            
            results[mode] = {
                'energy_cost_per_km': cost_per_km,
                'efficiency': 1.0 / (cost_per_km + 1e-8),
                'relative_efficiency': self.mechanical_efficiencies[mode]
            }
        
        return results
    
    def identify_efficiency_optima(self, subject_mass, speed_range):
        """
        Identify optimal speeds for maximum efficiency
        """
        optimal_speeds = {}
        
        # For walking, optimal speed is usually around 1.3-1.4 m/s
        walking_speeds = np.linspace(0.5, 2.0, 31)  # 0.5 to 2.0 m/s
        walking_costs = []
        
        for speed in walking_speeds:
            mov_data = {'speed': speed, 'duration': 60, 'terrain': 'level'}
            cost = self.calculate_metabolic_cost(subject_mass, mov_data)
            walking_costs.append(cost['cost_of_transport'])
        
        optimal_walking_speed = walking_speeds[np.argmin(walking_costs)]
        
        # For running, optimal is usually around 3.5-4.0 m/s
        running_speeds = np.linspace(2.5, 5.0, 26)  # 2.5 to 5.0 m/s
        running_costs = []
        
        for speed in running_speeds:
            mov_data = {'speed': speed, 'duration': 60, 'terrain': 'level'}
            cost = self.calculate_metabolic_cost(subject_mass, mov_data)
            running_costs.append(cost['cost_of_transport'])
        
        optimal_running_speed = running_speeds[np.argmin(running_costs)]
        
        optimal_speeds['walking'] = {
            'optimal_speed': optimal_walking_speed,
            'min_cost': min(walking_costs),
            'speed_range': (float(min(walking_speeds)), float(max(walking_speeds)))
        }
        
        optimal_speeds['running'] = {
            'optimal_speed': optimal_running_speed,
            'min_cost': min(running_costs),
            'speed_range': (float(min(running_speeds)), float(max(running_speeds)))
        }
        
        return optimal_speeds
    
    def calculate_robustness_metrics(self, movement_data):
        """
        Calculate metrics of movement robustness to metabolic efficiency
        """
        robustness = {}
        
        # Efficiency variability: how much energy cost varies over time
        # This could be calculated from time-series data
        if 'energy_cost_timeline' in movement_data:
            energy_costs = np.array(movement_data['energy_cost_timeline'])
            robustness['efficiency_variability'] = np.std(energy_costs) / np.mean(energy_costs)
            robustness['efficiency_stability'] = 1.0 / (1.0 + robustness['efficiency_variability'])
        else:
            robustness['efficiency_variability'] = 0.1  # Default estimate
            robustness['efficiency_stability'] = 0.9   # Default estimate
        
        # Metabolic economy: work done per unit energy
        if all(key in movement_data for key in ['external_work', 'metabolic_energy']):
            ex_work = movement_data['external_work']
            met_energy = movement_data['metabolic_energy']
            robustness['metabolic_economy'] = ex_work / (met_energy + 1e-8)
        else:
            # Use proxy metrics
            robustness['metabolic_economy'] = 0.15  # Typical human efficiency
        
        # Adaptability: ability to maintain economy despite disturbances
        robustness['metabolic_adaptability'] = self._assess_adaptability(movement_data)
        
        return robustness
    
    def _assess_adaptability(self, movement_data):
        """
        Assess metabolic adaptability
        """
        # In real analysis, this would look at how metabolism responds to
        # changes in terrain, load, or other external factors
        return 0.7  # Placeholder indicating good adaptability

def analyze_energy_efficiency():
    """
    Demonstrate energy efficiency analysis
    """
    print("Analyzing Energy Efficiency in Human Movement...")
    
    energy_analyzer = EnergyEfficiencyAnalyzer()
    
    # Analyze different movement modes
    subject_mass = 70.0  # kg
    speed = 1.5  # m/s (comfortable walking)
    duration = 600  # 10 minutes
    terrain = 'level'
    
    movement_data = {
        'speed': speed,
        'duration': duration,
        'terrain': terrain
    }
    
    # Calculate metabolic cost of transport
    metabolic_cost = energy_analyzer.calculate_metabolic_cost(subject_mass, movement_data)
    
    print(f"\nMetabolic Cost of Transport:")
    print(f"  Speed: {speed} m/s")
    print(f"  Time: {duration} s ({duration/60:.1f} min)")
    print(f"  Energy expenditure: {metabolic_cost['total_energy_expenditure']/1000:.2f} kJ")
    print(f"  Cost of transport: {metabolic_cost['cost_of_transport']*1000:.4f} J/N/m")
    print(f"  Energy per kilometer: {metabolic_cost['energy_per_km']/1000:.2f} kJ/kg/km")
    
    # Compare efficiencies of different locomotion modes
    print(f"\nEfficiency Comparison (relative to human walking):")
    speed_range = 1.5  # m/s
    efficiency_comparison = energy_analyzer.compare_efficiency_across_modes(subject_mass, speed_range)
    
    for mode, eff_data in efficiency_comparison.items():
        efficiency_ratio = eff_data['efficiency'] / efficiency_comparison['level_walking']['efficiency']
        print(f"  {mode:20s}: {eff_data['energy_cost_per_km']:.2f} J/kg/km "
              f"(efficiency ratio: {efficiency_ratio:.2f})")
    
    # Find optimal speeds
    print(f"\nOptimal Speeds for Minimum Cost of Transport:")
    optimal_speeds = energy_analyzer.identify_efficiency_optima(subject_mass, speed_range)
    
    for mode, opt_data in optimal_speeds.items():
        print(f"  {mode:10s}: {opt_data['optimal_speed']:.2f} m/s "
              f"(min cost: {opt_data['min_cost']*1000:.4f} J/N/m)")

analyze_energy_efficiency()
```

## Bio-Inspired Control Strategies

### Biological Movement Control Principles

Human movement control offers insights for designing more natural robot control systems:

```python
class BioInspiredController:
    """
    Bio-inspired controllers based on human movement principles
    """
    def __init__(self):
        # Human control system parameters
        self.control_params = {
            'reflex_delay': 0.02,  # 20ms stretch reflex delay
            'feedback_delay': 0.1,  # 100ms for higher-level feedback
            'visuomotor_delay': 0.2,  # 200ms for visual feedback
            'reflex_gain': 1.5,  # Stretch reflex gain
            'feedback_gain': 1.0,  # Feedback gain for higher control
            'adaptation_rate': 0.01,  # Rate of adaptation
            'cocontraction_ratio': 0.3  # Antagonist co-contraction ratio
        }
        
        # Motor unit recruitment and rate coding
        self.motor_unit_properties = {
            'size_principle_thresholds': [5, 10, 20, 40, 60, 80, 100],  # Recruitment thresholds (% MVC)
            'force_capacity_range': [0.5, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0],  # Force per unit (N)
            'rate_frequencies': [5, 10, 15, 20, 25, 30, 35],  # Spikes/s
            'activation_time': [0.05, 0.04, 0.03, 0.02, 0.015, 0.01, 0.01]  # Time constants (s)
        }
    
    def stretch_reflex_control(self, joint_angle, desired_angle, velocity, dt):
        """
        Implement stretch reflex control (monosynaptic and polysynaptic pathways)
        """
        # Calculate joint error
        angle_error = joint_angle - desired_angle
        
        # Stretch reflex: increases muscle activation when muscle is stretched rapidly
        stretch_sensitivity = 2.0  # Gain for stretch velocity
        reflex_response = self.control_params['reflex_gain'] * (stretch_sensitivity * velocity + angle_error)
        
        # Ensure positive response (flexor excitation / extensor inhibition)
        reflex_response = max(0, reflex_response)
        
        return reflex_response
    
    def equilibrium_point_control(self, desired_joint_config, current_joint_config, stiffness=50):
        """
        Equilibrium point control (lambda model)
        Adjusts muscle lengths to reach a desired equilibrium configuration
        """
        # Difference between desired and current configuration
        config_error = desired_joint_config - current_joint_config
        
        # Apply restoring force based on stiffness
        restoring_force = stiffness * config_error
        
        # Calculate muscle activations needed to achieve this (simplified)
        # In reality, this would involve complex musculoskeletal transformations
        muscle_activations = np.clip(restoring_force / 100, 0, 1)  # Normalize to [0,1]
        
        return muscle_activations
    
    def impedance_control(self, desired_position, current_position, desired_stiffness, damping_ratio=0.7):
        """
        Impedance control - control mechanical impedance (stiffness, damping)
        """
        # Error in position
        pos_error = desired_position - current_position
        
        # Desired impedance: F = K*(x_d - x) + B*(v_d - v)
        stiffness_term = desired_stiffness * pos_error
        damping_term = damping_ratio * np.sqrt(desired_stiffness) * pos_error  # Simplified damping
        
        required_force = stiffness_term + damping_term
        
        return required_force
    
    def feedforward_internal_model(self, desired_trajectory, time_step):
        """
        Feedforward control using internal models of limb dynamics
        """
        # This would use an internal model to predict required motor commands
        # based on desired movement and known limb dynamics
        
        # Simple inverse dynamics model
        # In reality, this would involve complex musculoskeletal modeling
        if len(desired_trajectory) > 1:
            # Calculate needed acceleration
            if len(desired_trajectory) > 2:
                velocity = (desired_trajectory[-1] - desired_trajectory[-2]) / time_step
                if len(desired_trajectory) > 3:
                    prev_velocity = (desired_trajectory[-2] - desired_trajectory[-3]) / time_step
                    acceleration = (velocity - prev_velocity) / time_step
                else:
                    acceleration = 0
            else:
                velocity = 0
                acceleration = 0
        else:
            velocity = 0
            acceleration = 0
        
        # Simple dynamical model: F = m*a + b*v + k*x
        mass = 1.0  # Effective limb mass
        damping = 0.1  # Viscous damping coefficient  
        spring = 0.5  # Spring constant
        
        required_force = (
            mass * acceleration + 
            damping * velocity + 
            spring * (desired_trajectory[-1] - current_position if 'current_position' in locals() else 0)
        )
        
        return required_force
    
    def adaptive_control(self, error_signal, learning_rate=0.01):
        """
        Adaptive control based on error minimization
        """
        # Adjust control parameters based on observed errors
        # This mimics the way humans adapt motor commands over time
        
        # Calculate adaptation update
        adaptation_update = learning_rate * error_signal
        
        # In a real system, this would update internal model parameters
        # For now, return the adaptation signal
        return adaptation_update
    
    def synergy_control(self, task_variables, principle_components):
        """
        Control based on muscle synergies (coordinated activation patterns)
        """
        # Muscle synergies are low-dimensional control signals that recruit
        # muscle groups in coordinated patterns
        
        # Apply dimensionality reduction to task space
        # In reality, this would use learned synergies
        muscle_activations = principle_components.T @ task_variables
        
        # Apply non-negativity and saturation constraints
        muscle_activations = np.clip(muscle_activations, 0, 1)
        
        return muscle_activations
    
    def hierarchical_control(self, high_level_goal, low_level_commands):
        """
        Hierarchical control: high-level goals translated to low-level commands
        """
        # High-level: "reach to target"
        # Mid-level: "move endpoint to target"
        # Low-level: "activate muscles to achieve joint torques"
        
        # This would involve multiple control loops at different levels
        # For now, demonstrate the concept
        
        # High-level: define the task
        task_level_commands = self._interpret_high_level_command(high_level_goal)
        
        # Mid-level: transform to joint space
        joint_level_commands = self._transform_to_joint_space(task_level_commands, low_level_commands)
        
        # Low-level: muscle activation
        muscle_commands = self._generate_muscle_activations(joint_level_commands)
        
        return {
            'task_commands': task_level_commands,
            'joint_commands': joint_level_commands,
            'muscle_commands': muscle_commands
        }
    
    def _interpret_high_level_command(self, goal):
        """
        Interpret high-level goals (e.g., "reach to object") into kinematic goals
        """
        # This would use internal models to convert goals to trajectories
        # Simplified for demonstration
        if "reach" in str(goal).lower():
            # Generate reaching trajectory
            return self._generate_reaching_trajectory(goal)
        elif "grasp" in str(goal).lower():
            # Generate grasping parameters
            return self._generate_grasping_params(goal)
        else:
            # Default: maintain current position
            return np.zeros(6)  # [x, y, z, rx, ry, rz]
    
    def _generate_reaching_trajectory(self, goal_params):
        """
        Generate reaching trajectory based on goal parameters
        """
        # Simplified: generate smooth reaching trajectory
        # In reality, this would be more complex and subject to biomechanical constraints
        trajectory = np.zeros(6)  # [x, y, z, rx, ry, rz]
        
        if isinstance(goal_params, dict) and 'target_position' in goal_params:
            trajectory[:3] = np.array(goal_params['target_position'])
        
        return trajectory
    
    def _generate_grasping_params(self, goal_params):
        """
        Generate grasping parameters based on object properties
        """
        # Simplified grasping parameters
        # In reality, would include grasp type, finger positions, force control, etc.
        grasp_params = np.zeros(6)  # [aperture, force, rotation, etc.]
        
        return grasp_params
    
    def _transform_to_joint_space(self, task_commands, low_level_refs):
        """
        Transform task-space commands to joint space using inverse kinematics
        """
        # In reality, this would use inverse kinematics and redundancy resolution
        # For this example, use simplified joint mapping
        joint_commands = np.zeros(len(low_level_refs) if hasattr(low_level_refs, '__len__') else 7)  # Default 7-DOF arm
        return joint_commands
    
    def _generate_muscle_activations(self, joint_commands):
        """
        Generate muscle activations from joint commands
        """
        # In reality, this would use musculoskeletal model
        # For this example, use simplified approach
        if isinstance(joint_commands, np.ndarray):
            muscle_commands = np.clip(joint_commands * 0.5 + 0.2, 0, 1)  # Scale and shift
        else:
            muscle_commands = np.ones(8) * 0.5  # Default activation
            
        return muscle_commands

class BiomimeticControlSystem:
    """
    Overall control system with multiple biologically-inspired control layers
    """
    def __init__(self):
        self.bio_controller = BioInspiredController()
        self.stored_models = {}  # Internal models of dynamics, kinematics, etc.
        self.adaptive_filters = []  # Learned correction signals
        
    def control_step(self, desired_state, actual_state, task_context):
        """
        Main control step combining all bio-inspired control elements
        """
        # Calculate state errors
        state_error = desired_state - actual_state
        
        # 1. Feedforward control (internal model prediction)
        feedforward_command = self._feedforward_model(desired_state)
        
        # 2. Feedback control (reflexes and voluntary corrections)
        feedback_command = self._feedback_control(state_error, actual_state)
        
        # 3. Impedance control (mechanical compliance)
        impedance_command = self._impedance_modulation(desired_state)
        
        # 4. Adaptive correction (learned compensation)
        adaptive_command = self._adaptive_compensation(state_error)
        
        # 5. Combine commands using weighted sum (similar to how CNS integrates signals)
        total_command = (
            0.4 * feedforward_command +  # Feedforward dominance
            0.3 * feedback_command +    # Sensory feedback
            0.2 * impedance_command +   # Mechanical compliance
            0.1 * adaptive_command     # Learned corrections
        )
        
        # Apply redundancy resolution and synergy patterns
        final_command = self._resolve_redundancy(total_command)
        
        return final_command
    
    def _feedforward_model(self, desired_state):
        """
        Use internal model to predict motor commands
        """
        # In reality, this would be a learned model of limb dynamics
        # For this example, just return scaled desired state
        return 0.8 * desired_state  # 80% of desired with learning-based correction
    
    def _feedback_control(self, state_error, current_state):
        """
        Multimodal feedback control (proprioceptive, visual, vestibular)
        """
        # Proprioceptive feedback (fast - spinal cord level)
        prop_feedback = self.bio_controller.stretch_reflex_control(
            joint_angle=current_state[0] if len(current_state) > 0 else 0,
            desired_angle=0,  # Would use desired state
            velocity=1.0,  # Would use actual velocity
            dt=0.001  # 1ms time step
        )
        
        # Visual feedback (slower but accurate)
        vis_feedback = 0.5 * state_error[:3]  # Position error feedback
        
        # Combine feedback types
        total_feedback = np.zeros_like(current_state)
        if len(total_feedback) > 0:
            total_feedback[0:min(3, len(total_feedback))] = vis_feedback
            if len(total_feedback) > 0:
                total_feedback[0] += prop_feedback * 0.1  # Scale appropriately
        
        return total_feedback
    
    def _impedance_modulation(self, desired_state):
        """
        Adjust limb impedance (stiffness, damping) based on task requirements
        """
        # Adjust stiffness based on task demands (high for precision tasks)
        task_demands = self._assess_task_demands(desired_state)
        
        # Higher stiffness for more precise tasks
        stiffness = 50 * (1 + task_demands['precision_requirement'])
        
        # Impedance command
        impedance_cmd = np.ones(len(desired_state)) * stiffness
        return impedance_cmd
    
    def _assess_task_demands(self, desired_state):
        """
        Assess task demands (precision, stability, etc.)
        """
        # Simplified assessment based on desired state
        # In reality, this would consider environment, obstacles, task objectives
        return {
            'precision_requirement': 0.5,  # Default medium precision
            'stability_requirement': 0.3,  # Default stability
            'compliance_requirement': 0.2  # Default compliance
        }
    
    def _adaptive_compensation(self, error_signal):
        """
        Apply learned corrections to compensate for predictable errors
        """
        # In reality, this would use learned internal models
        # For now, return a simple correction based on error history
        
        # Store recent errors (learning)
        if not hasattr(self, 'recent_errors'):
            self.recent_errors = np.zeros_like(error_signal)
            self.error_history = []
        
        # Update error history
        self.error_history.append(error_signal)
        if len(self.error_history) > 100:  # Keep last 100 samples
            self.error_history.pop(0)
        
        # Calculate adaptive command based on error trends
        if len(self.error_history) > 1:
            # Use recent error history to predict compensation needed
            recent_error = np.mean(self.error_history[-10:], axis=0)  # Average recent errors
            adaptation = self.bio_controller.adaptive_control(recent_error)
            return adaptation
        
        return np.zeros_like(error_signal)  # No compensation if insufficient history
    
    def _resolve_redundancy(self, command):
        """
        Resolve redundancy using biological principles (optimality criteria, synergies, etc.)
        """
        # In biological systems, redundancy is resolved using:
        # - Minimum energy
        # - Minimum commanded jerk
        # - Muscle synergies
        # - Biomechanical constraints
        
        # For this example, use simple pseudo-inverse and null-space optimization
        # In reality, would use more sophisticated biological models
        
        # Apply redundancy resolution
        resolved_command = command  # In simple cases, may not need significant changes
        
        return resolved_command

def demonstrate_bio_inspired_control():
    """
    Demonstrate bio-inspired control principles
    """
    print("Demonstrating Bio-Inspired Control Strategies...")
    
    # Initialize controllers
    bio_controller = BioInspiredController()
    control_system = BiomimeticControlSystem()
    
    # Simulate a reaching movement
    desired_state = np.array([0.5, 0.2, 0.8, 0, 0, 0])  # [x, y, z, rx, ry, rz]
    actual_state = np.array([0.3, 0.1, 0.6, 0, 0, 0])  # Somewhat different
    task_context = {"task": "reaching", "precision": "high", "environment": "free_space"}
    
    print(f"\nDesired state: {desired_state}")
    print(f"Actual state: {actual_state}")
    
    # Apply bio-inspired control
    control_command = control_system.control_step(desired_state, actual_state, task_context)
    print(f"\nControl command: {control_command}")
    
    # Demonstrate individual control components
    print(f"\nIndividual Control Components:")
    
    # Stretch reflex
    stretch_response = bio_controller.stretch_reflex_control(
        joint_angle=0.2, 
        desired_angle=0.0, 
        velocity=0.5, 
        dt=0.001
    )
    print(f"  Stretch reflex response: {stretch_response:.3f}")
    
    # Equilibrium point control
    eq_point_activation = bio_controller.equilibrium_point_control(
        desired_joint_config=np.array([0.1, 0.2, 0.05]),
        current_joint_config=np.array([0.05, 0.15, 0.02]),
        stiffness=80
    )
    print(f"  Equilibrium point activation: {eq_point_activation[:3]}...")
    
    # Impedance control
    impedance_force = bio_controller.impedance_control(
        desired_position=np.array([0.4, 0.3, 0.7]),
        current_position=np.array([0.3, 0.2, 0.6]),
        desired_stiffness=100
    )
    print(f"  Impedance control force: {impedance_force}")
    
    # Hierarchical control
    high_level_command = "reach to object at (0.6, 0.1, 0.8)"
    low_level_refs = np.zeros(7)  # 7-DOF arm
    hierarchy_output = bio_controller.hierarchical_control(high_level_command, low_level_refs)
    
    print(f"\nHierarchical Control Example:")
    print(f"  Task level: {hierarchy_output['task_commands']}")
    print(f"  Joint level: {hierarchy_output['joint_commands'][:3]}...")
    print(f"  Muscle level: {hierarchy_output['muscle_commands'][:4]}...")

demonstrate_bio_inspired_control()

class LearningBasedAdaptation:
    """
    Learning-based adaptation similar to motor learning in humans
    """
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        
        # Internal model (linear for simplicity)
        self.internal_model = np.random.normal(0, 0.1, (action_size, state_size))
        self.model_learning_rate = 0.01
        
        # Motor primitive weights (basis functions for movement)
        self.primitive_weights = np.random.normal(0, 0.1, (action_size, 10))  # 10 primitives
        self.primitive_learning_rate = 0.005
        
        # Forward model (state prediction)
        self.forward_model = np.random.normal(0, 0.1, (state_size, state_size + action_size))
        self.forward_model_lr = 0.01
    
    def adapt_internal_model(self, state, action, outcome, target):
        """
        Adapt internal model based on prediction error
        """
        # Calculate prediction error
        predicted_next_state = self.predict_next_state(state, action)
        actual_next_state = outcome
        
        error = actual_next_state - predicted_next_state
        
        # Update internal model using gradient descent
        # Error × d(state)/d(model_parameters)
        state_extended = np.append(state, 1)  # Add bias term
        
        # Update model weights
        model_error = error.reshape(-1, 1) @ state_extended.reshape(1, -1)
        self.internal_model += self.model_learning_rate * model_error
        
        return error
    
    def predict_next_state(self, current_state, action):
        """
        Predict next state based on current state and action using forward model
        """
        # This is a simplified linear forward model
        # In reality, would be more complex
        state_action = np.append(current_state, action)
        prediction = self.forward_model @ state_action
        
        return prediction
    
    def generate_feedforward_command(self, desired_state, current_state):
        """
        Generate feedforward command using internal model
        """
        state_error = desired_state - current_state
        
        # Use internal model to predict required action
        # This is inverse model: state_error -> required action
        # In reality, might use learned inverse mapping
        command = self.internal_model @ state_error
        
        return command  # This would be refined based on actual learning
    
    def learn_motor_primitives(self, state_trajectory, action_trajectory):
        """
        Learn motor primitives that capture common movement patterns
        """
        # This is a simplified version of motor primitive learning
        # In reality, would use techniques like Dynamic Movement Primitives (DMPs)
        
        # For now, just update primitive weights based on observed state-action patterns
        for state, action in zip(state_trajectory, action_trajectory):
            # Calculate activation of each primitive (simplified)
            activations = np.random.dirichlet(np.ones(10))  # Random activation pattern
            
            # Update primitive weights based on error
            error = action - self.get_primitive_output(state, activations)
            weight_updates = self.primitive_learning_rate * error.reshape(-1, 1) @ activations.reshape(1, -1)
            self.primitive_weights += weight_updates
    
    def get_primitive_output(self, state, activations):
        """
        Get motor output based on primitive activation
        """
        # Weighted sum of primitives
        output = np.sum(self.primitive_weights * activations, axis=1)
        return output
    
    def adapt_to_new_environment(self, environment_feedback):
        """
        Adapt to new environment conditions (like learning to walk on split-belt treadmill)
        """
        # This would involve detecting environmental changes and adapting
        # control strategies accordingly
        pass

def demonstrate_motor_learning():
    """
    Demonstrate motor learning concepts
    """
    print("\nDemonstrating Motor Learning and Adaptation...")
    
    # Initialize learning system for a 7-DOF arm
    learner = LearningBasedAdaptation(state_size=7, action_size=7)
    
    # Simulate a learning task: reaching with novel dynamics
    initial_state = np.zeros(7)
    target_state = np.array([0.5, 0.2, 0.8, 0.1, 0.0, 0.0, 0.0])
    
    print(f"\nLearning to reach target: {target_state[:3]}...")
    
    # Simulate multiple reaching attempts
    for trial in range(20):
        # Start from initial position
        current_state = initial_state.copy()
        
        # Generate feedforward command
        ff_command = learner.generate_feedforward_command(target_state, current_state)
        
        # Add some noise to simulate real conditions
        actual_command = ff_command + 0.02 * np.random.randn(len(ff_command))
        
        # Simulate next state (simplified dynamics)
        next_state = current_state + 0.1 * actual_command  # Simple integration
        
        # Calculate error for adaptation
        error = target_state - next_state
        
        # Adapt based on error
        prediction_error = learner.adapt_internal_model(current_state, actual_command, next_state, target_state)
        
        if trial % 5 == 0:  # Print every 5 trials
            error_magnitude = np.linalg.norm(error)
            print(f"  Trial {trial}: Error magnitude = {error_magnitude:.3f}")
    
    # After learning, check improvement
    final_command = learner.generate_feedforward_command(target_state, initial_state)
    final_state = initial_state + 0.1 * final_command
    final_error = target_state - final_state
    final_error_mag = np.linalg.norm(final_error)
    
    print(f"\nAfter learning: Error magnitude = {final_error_mag:.3f}")
    print(f"Learning reduced error by: {(np.linalg.norm(target_state - initial_state)*100/(final_error_mag + 0.01) - 100):.1f}%")

demonstrate_motor_learning()
```

## Motion Capture and Analysis Techniques

### Processing and Analysis of Movement Data

Motion capture is crucial for understanding and replicating human movement:

```python
class MotionCaptureAnalyzer:
    """
    Analyze motion capture data for biomechanical assessment
    """
    def __init__(self, sampling_rate=100):
        self.sampling_rate = sampling_rate
        self.lowpass_cutoff = 6  # Hz for kinematic data
        self.micromotion_threshold = 2.0  # mm for eliminating noise
    
    def process_marker_data(self, raw_marker_data):
        """
        Process raw marker data: filtering, gap filling, coordinate system
        raw_marker_data: dict of marker_name -> (N, 3) array of x,y,z positions
        """
        processed_data = {}
        
        for marker_name, positions in raw_marker_data.items():
            # Check for gaps in data (NaN values)
            if np.any(np.isnan(positions)):
                # Interpolate gaps using spline-based methods
                positions = self._fill_marker_gaps(positions)
            
            # Apply low-pass filter to remove high-frequency noise
            filtered_positions = self._apply_lowpass_filter(positions)
            
            # Remove micromotions (very small movements that are likely noise)
            if self._is_just_noise(filtered_positions):
                print(f"Marker {marker_name} appears to be noise")
                continue
            
            processed_data[marker_name] = filtered_positions
        
        return processed_data
    
    def _fill_marker_gaps(self, positions):
        """
        Fill gaps in marker data using interpolation
        """
        # Identify valid (non-NaN) points
        valid_mask = ~np.isnan(positions).any(axis=1)
        
        if not np.any(valid_mask):
            return np.zeros_like(positions)  # No valid data, return zeros
        
        # For each coordinate
        filled_positions = positions.copy()
        
        for i in range(positions.shape[1]):  # x, y, z
            if np.any(~valid_mask):
                # Use cubic splines for smooth interpolation
                from scipy.interpolate import UnivariateSpline
                
                valid_indices = np.where(valid_mask)[0]
                x_vals = np.arange(len(positions))
                
                if len(valid_indices) > 3:  # Need at least 4 points for cubic spline
                    spline = UnivariateSpline(valid_indices, positions[valid_indices, i], s=0, k=min(3, len(valid_indices)-1))
                    filled_positions[:, i] = spline(x_vals)
        
        return filled_positions
    
    def _apply_lowpass_filter(self, positions):
        """
        Apply low-pass Butterworth filter to marker data
        """
        # For each coordinate (x, y, z), apply filter
        filtered_positions = np.zeros_like(positions)
        
        # Filter parameters
        nyquist = self.sampling_rate / 2
        cutoff_norm = self.lowpass_cutoff / nyquist  # Normalize by Nyquist
        order = 4  # Filter order
        
        from scipy.signal import butter, filtfilt
        
        # Design filter
        b, a = butter(order, cutoff_norm, btype='low', analog=False)
        
        for i in range(positions.shape[1]):  # Filter each axis
            # Apply zero-phase filter to avoid phase lag
            filtered_positions[:, i] = filtfilt(b, a, positions[:, i])
        
        return filtered_positions
    
    def _is_just_noise(self, positions):
        """
        Determine if marker movement is just noise (very small movements)
        """
        # Calculate movement statistics
        movement_amplitude = np.max(positions, axis=0) - np.min(positions, axis=0)
        avg_step = np.mean(np.sqrt(np.sum(np.diff(positions, axis=0)**2, axis=1))
        
        # If maximum movement is small and average step between frames is small
        if np.max(movement_amplitude) < self.micromotion_threshold:
            if avg_step < 0.1:  # Less than 0.1mm per frame
                return True
        
        return False
    
    def calculate_joint_angles(self, marker_data, segment_definitions):
        """
        Calculate joint angles from marker data using segment definitions
        segment_definitions: dict of joint -> [proimal_marker, distal_marker, ...]
        """
        joint_angles = {}
        
        # Example for simple elbow joint calculation (shank_marker - knee_marker - foot_marker)
        for joint_name, markers in segment_definitions.items():
            if len(markers) >= 3 and all(marker in marker_data for marker in markers):
                # Calculate joint angle based on marker positions
                angle = self._calculate_joint_angle(
                    marker_data[markers[0]],  # Proximal
                    marker_data[markers[1]],  # Joint center (or middle marker)
                    marker_data[markers[2]]   # Distal
                )
                joint_angles[joint_name] = angle
        
        return joint_angles
    
    def _calculate_joint_angle(self, proximal_pos, joint_pos, distal_pos):
        """
        Calculate joint angle from three marker positions
        """
        # Vector from proximal to joint
        v1 = joint_pos - proximal_pos
        # Vector from joint to distal
        v2 = distal_pos - joint_pos
        
        # Calculate angle between vectors
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        angle_radians = np.arccos(np.clip(cos_angle, -1.0, 1.0))
        
        # Convert to degrees
        return np.degrees(angle_radians)
    
    def calculate_deriatives(self, position_data):
        """
        Calculate velocities and accelerations from position data
        """
        dt = 1.0 / self.sampling_rate  # Time step
        
        velocities = np.gradient(position_data, dt, axis=0)
        accelerations = np.gradient(velocities, dt, axis=0)
        
        return {
            'positions': position_data,
            'velocities': velocities,
            'accelerations': accelerations
        }
    
    def identify_movement_phases(self, kinematic_data, task_type="walking"):
        """
        Identify different phases of movement based on kinematic patterns
        """
        if task_type == "walking":
            return self._identify_gait_phases(kinematic_data)
        elif task_type == "reaching":
            return self._identify_reaching_phases(kinematic_data)
        else:
            return self._identify_generic_movement_phases(kinematic_data)
    
    def _identify_gait_phases(self, kinematic_data):
        """
        Identify gait phases based on kinematic data
        """
        # Simplified gait phase identification
        # In reality, this would use force plate data or more sophisticated algorithms
        
        phases = []
        
        if 'ankle_angle' in kinematic_data and 'knee_angle' in kinematic_data:
            ankle_angles = kinematic_data['ankle_angle']
            knee_angles = kinematic_data['knee_angle']
            
            # Identify events based on angle patterns
            # This is a simplified approach
            for i in range(len(ankle_angles)):
                # Determine phase based on angle patterns
                if knee_angles[i] > 60 and ankle_angles[i] < -10:  # Highly flexed knee, dorsi-flexed ankle
                    phase = 'Swing Phase (Early)'
                elif knee_angles[i] < 10 and ankle_angles[i] < 0:  # Extended leg
                    phase = 'Stance Phase (Terminal Stance)'
                elif ankle_angles[i] > 10:  # Plantar flexed
                    phase = 'Push-off'
                elif knee_angles[i] > 30:  # Moderately flexed
                    phase = 'Swing Phase'
                else:
                    phase = 'Stance Phase'
                
                phases.append(phase)
        
        return phases
    
    def _identify_reaching_phases(self, kinematic_data):
        """
        Identify reaching movement phases
        """
        phases = []
        
        if 'hand_velocity' in kinematic_data:
            velocities = kinematic_data['hand_velocity']
            speed_profile = np.linalg.norm(velocities, axis=1)
            
            # Identify movement onset, peak, and offset
            velocity_threshold = 0.05  # m/s
            
            for i, vel in enumerate(speed_profile):
                if i == 0:
                    continue
                
                # Determine phase based on velocity pattern
                if vel > velocity_threshold:
                    if i > 0 and speed_profile[i-1] <= velocity_threshold:  # Just started moving
                        phase = 'Movement Onset'
                    elif i < len(speed_profile) - 1 and speed_profile[i+1] < vel:  # Decelerating
                        phase = 'Deceleration'
                    elif vel > 0.8 * np.max(speed_profile[:i+1]):  # Approaching peak
                        phase = 'Acceleration'
                    else:
                        phase = 'Movement Phase'
                else:
                    phase = 'Holding Phase'  # Not moving significantly
                
                phases.append(phase)
        
        return phases
    
    def _identify_generic_movement_phases(self, kinematic_data):
        """
        Generic phase identification based on kinematic patterns
        """
        # For generic movements, identify phases based on movement velocity and acceleration
        phases = []
        
        if 'velocity_magnitude' in kinematic_data:
            vel_mag = kinematic_data['velocity_magnitude']
            accel_mag = kinematic_data.get('acceleration_magnitude', np.gradient(vel_mag))
            
            for i, (v, a) in enumerate(zip(vel_mag, accel_mag)):
                if v < 0.02:  # Not moving (threshold)
                    phase = 'Rest Phase'
                elif a > 0.1:  # Accelerating
                    phase = 'Acceleration Phase'
                elif a < -0.1:  # Decelerating
                    phase = 'Deceleration Phase' 
                else:  # Moving at relatively constant speed
                    phase = 'Movement Phase'
                
                phases.append(phase)
        
        return phases
    
    def calculate_energy_measures(self, kinematic_data, body_segment_params):
        """
        Calculate energy measures from kinematic data
        body_segment_params: Mass and MOI for each segment
        """
        # Calculate kinetic energy for each segment
        energy_data = {
            'kinetic_energy': [],
            'potential_energy': [],
            'total_mechanical_energy': [],
            'power': []
        }
        
        dt = 1.0 / self.sampling_rate
        
        for t in range(kinematic_data['positions'].shape[0]):
            KE = 0  # Total kinetic energy
            PE = 0  # Total potential energy
            
            for segment_name, params in body_segment_params.items():
                # Get segment position and velocity
                segment_pos = kinematic_data['positions'][t, :3]  # Simplified
                segment_vel = kinematic_data['velocities'][t, :3]  # Simplified
                
                # Kinetic energy: KE = 0.5 * m * v^2
                mass = params['mass']
                velocity_squared = np.sum(segment_vel**2)
                KE += 0.5 * mass * velocity_squared
                
                # Potential energy: PE = m * g * h
                height = segment_pos[2]  # Z-axis is vertical
                PE += mass * 9.81 * height
            
            total_energy = KE + PE
            
            # Power: rate of energy change
            current_power = 0
            if t > 0:
                energy_change = total_energy - energy_data['total_mechanical_energy'][t-1]
                current_power = energy_change / dt
            
            energy_data['kinetic_energy'].append(KE)
            energy_data['potential_energy'].append(PE)
            energy_data['total_mechanical_energy'].append(total_energy)
            energy_data['power'].append(current_power)
        
        # Convert to numpy arrays
        for key, value in energy_data.items():
            if isinstance(value, list):
                energy_data[key] = np.array(value)
        
        return energy_data

def process_motion_capture_data():
    """
    Process and analyze sample motion capture data
    """
    print("Processing Motion Capture Data...")
    
    # Simulate marker data
    duration = 10  # seconds
    sampling_rate = 100  # Hz
    total_samples = int(duration * sampling_rate)
    
    # Generate sample marker positions (reaching movement)
    time = np.linspace(0, duration, total_samples)
    
    # Hand marker trajectory for a reaching task
    hand_x = 0.3 + (0.6 - 0.3) * (1 - np.cos(np.pi * time[:total_samples//2]) ) / 2  # Reach out
    hand_y = -0.2 + 0.1 * np.sin(2 * np.pi * time[:total_samples//2] / 2)  # Slight lateral movement
    hand_z = 1.0 + 0.1 * np.cos(2 * np.pi * time[:total_samples//2] / 2)  # Slight vertical movement
    
    # Return to start
    return_x = 0.6 + (0.3 - 0.6) * (1 - np.cos(np.pi * time[total_samples//2:]) / 2
    return_y = hand_y[total_samples//2:]  # Same y as on way out
    return_z = hand_z[total_samples//2:]  # Same z as on way out
    
    # Combine reaching and returning
    hand_trajectory = np.column_stack([
        np.concatenate([hand_x, return_x]),
        np.concatenate([hand_y, return_y]),
        np.concatenate([hand_z, return_z])
    ])
    
    # Add noise to make it more realistic
    noise_level = 0.005  # 5mm RMS noise
    hand_trajectory += noise_level * np.random.randn(*hand_trajectory.shape)
    
    # Create marker data dictionary
    raw_marker_data = {
        'hand_marker': hand_trajectory,
        'elbow_marker': hand_trajectory + np.array([0.1, 0.05, 0.1]),  # Offset elbow marker
        'shoulder_marker': hand_trajectory + np.array([0.2, 0.1, 0.2])  # Offset shoulder marker
    }
    
    # Process the data
    analyzer = MotionCaptureAnalyzer(sampling_rate=sampling_rate)
    processed_data = analyzer.process_marker_data(raw_marker_data)
    
    print(f"  Processed {len(processed_data)} markers")
    for marker_name, pos_data in processed_data.items():
        print(f"    {marker_name}: {pos_data.shape} samples, range: [{np.min(pos_data):.3f} to {np.max(pos_data):.3f}] m")
    
    # Calculate kinematic derivatives
    if 'hand_marker' in processed_data:
        hand_pos = processed_data['hand_marker']
        kin_derivatives = analyzer.calculate_derivatives(hand_pos)
        
        print(f"\nKinematic Derivatives for Hand Marker:")
        print(f"  Position range: {np.min(kin_derivatives['positions']):.3f} to {np.max(kin_derivatives['positions']):.3f} m")
        print(f"  Velocity range: {np.min(kin_derivatives['velocities']):.3f} to {np.max(kin_derivatives['velocities']):.3f} m/s")
        print(f"  Acceleration range: {np.min(kin_derivatives['accelerations']):.3f} to {np.max(kin_derivatives['accelerations']):.3f} m/s²")
        
        # Identify movement phases
        hand_speed = np.linalg.norm(kin_derivatives['velocities'], axis=1)
        hand_accel_magnitude = np.linalg.norm(kin_derivatives['accelerations'], axis=1)
        
        kin_data = {
            'hand_velocity': kin_derivatives['velocities'],
            'velocity_magnitude': hand_speed,
            'acceleration_magnitude': hand_accel_magnitude,
            'positions': kin_derivatives['positions']
        }
        
        phases = analyzer.identify_movement_phases(kin_data, task_type="reaching")
        unique_phases, counts = np.unique(phases, return_counts=True)
        
        print(f"\nMovement Phases Identified:")
        for phase, count in zip(unique_phases, counts):
            time_percentage = 100 * count / len(phases)
            print(f"  {phase}: {count} samples ({time_percentage:.1f}%)")

process_motion_capture_data()
```

## Hands-On Lab: Comparing Human and Robot Movement

### Lab Exercise: Movement Comparison and Analysis

```python
class MovementComparisonLab:
    """
    Laboratory exercises comparing human and robot movement patterns
    """
    def __init__(self):
        self.human_analyzer = self._setup_human_analyzer()
        self.robot_analyzer = self._setup_robot_analyzer()
        self.comparison_metrics = self._define_comparison_metrics()
    
    def _setup_human_analyzer(self):
        """Setup human movement analysis tools"""
        return {
            'biomech': HumanBiomechanics(),
            'gait': GaitAnalysis(),
            'upper_extremity': UpperExtremityAnalysis(),
            'balance': BalanceControlAnalysis()
        }
    
    def _setup_robot_analyzer(self):
        """Setup robot movement analysis tools"""
        return {
            'kinematics': self._robot_kinematic_analyzer(),
            'energy': self._robot_energy_analyzer()
        }
    
    def _robot_kinematic_analyzer(self):
        """Robot-specific kinematic analysis"""
        # Would include robot-specific DH parameters, joint limits, etc.
        return lambda joints: {
            'joint_angles': joints,
            'end_effector_poses': self._fk_robot(joints),
            'jacobian_matrices': self._jacobian_robot(joints)
        }
    
    def _robot_energy_analyzer(self):
        """Robot energy analysis"""
        return lambda torques, velocities: {
            'joint_power': [t*v for t, v in zip(torques, velocities)],
            'total_energy': sum(t*v for t, v in zip(torques, velocities))
        }
    
    def _define_comparison_metrics(self):
        """Define metrics for comparing human and robot movement quality"""
        return {
            'smoothness': self._smoothness_metric,
            'accuracy': self._accuracy_metric,
            'efficiency': self._efficiency_metric,
            'stability': self._stability_metric,
            'biomimicry': self._biomimicry_metric
        }
    
    def _smoothness_metric(self, human_data, robot_data):
        """Compare movement smoothness (lower jerk = smoother)"""
        # Calculate jerk (derivative of acceleration) for both
        if 'acceleration' in human_data:
            human_jerk = np.gradient(human_data['acceleration'], axis=0)
            human_smoothness = np.mean(np.abs(human_jerk))
        else:
            human_smoothness = 0.5  # Default if no acceleration data
        
        if 'acceleration' in robot_data:
            robot_jerk = np.gradient(robot_data['acceleration'], axis=0)
            robot_smoothness = np.mean(np.abs(robot_jerk))
        else:
            robot_smoothness = 0.7  # Default for robot
        
        # Compare smoothness (lower is better)
        # Normalize to 0-1 range, where 1 = perfect smoothness
        max_score = max(human_smoothness, robot_smoothness, 0.1)  # Avoid division by zero
        score = 1.0 - abs(human_smoothness - robot_smoothness) / max_score
        return {'value': 1.0 - min(robot_smoothness / max(human_smoothness, 0.01), 1.0),
                'human_score': 1.0 - min(human_smoothness / max(human_smoothness, 0.01), 1.0),
                'robot_score': 1.0 - min(robot_smoothness / max(human_smoothness, 0.01), 1.0)}
    
    def _accuracy_metric(self, human_data, robot_data):
        """Compare movement accuracy"""
        # Calculate deviation from target
        human_deviation = human_data.get('endpoint_error', 0.05)  # 5cm default
        robot_deviation = robot_data.get('endpoint_error', 0.02)  # 2cm default
        
        # Lower error = higher accuracy
        human_accuracy = 1.0 - min(human_deviation / 0.5, 1.0)  # 50cm = 0 accuracy
        robot_accuracy = 1.0 - min(robot_deviation / 0.5, 1.0)
        
        comparison_score = min(robot_accuracy / (human_accuracy + 0.01), 1.0)  # Robot accuracy relative to human
        
        return {
            'value': comparison_score,
            'human_score': human_accuracy,
            'robot_score': robot_accuracy
        }
    
    def _efficiency_metric(self, human_data, robot_data):
        """Compare movement efficiency"""
        # Efficiency: work out / energy in
        human_efficiency = human_data.get('mechanical_efficiency', 0.15)  # Typical 15% for human walking
        robot_efficiency = robot_data.get('mechanical_efficiency', 0.30)  # Robot potentially more efficient
        
        # Higher efficiency is better
        score = robot_efficiency / (human_efficiency + 0.01)  # Robot efficiency relative to human
        score = min(score, 2.0)  # Cap at 200% of human efficiency
        
        return {
            'value': min(score, 1.0),  # Cap at 1 for fair comparison
            'human_score': human_efficiency,
            'robot_score': robot_efficiency
        }
    
    def _stability_metric(self, human_data, robot_data):
        """Compare movement stability"""
        # Lower COP sway = higher stability
        human_stability = 1.0 / (human_data.get('cop_sway', 10.0) + 1.0)  # Invert so lower sway = higher score
        robot_stability = 1.0 / (robot_data.get('base_sway', 5.0) + 1.0)
        
        # Relative stability (robot vs human)
        relative_stability = robot_stability / (human_stability + 1e-6)
        return {
            'value': min(relative_stability, 1.0),
            'human_score': human_stability,
            'robot_score': robot_stability
        }
    
    def _biomimicry_metric(self, human_data, robot_data):
        """Compare how biomimetic the robot movement is"""
        # Calculate similarity to human movement patterns
        # This would involve comparing joint angle profiles, coordination patterns, etc.
        # For now, use a simple proxy based on joint angle similarity
        
        human_joints = human_data.get('joint_angles', np.array([0.5, 0.3, 0.2, 0.1, 0.05]))  # Default
        robot_joints = robot_data.get('joint_angles', np.array([0.45, 0.28, 0.22, 0.08, 0.06]))
        
        # Calculate similarity (cosine similarity)
        similarity = np.dot(human_joints, robot_joints) / (
            np.linalg.norm(human_joints) * np.linalg.norm(robot_joints) + 1e-8
        )
        
        return {
            'value': similarity,
            'human_norm': np.linalg.norm(human_joints),
            'robot_norm': np.linalg.norm(robot_joints)
        }
    
    def compare_movements(self, human_data, robot_data):
        """
        Compare human and robot movement across all metrics
        """
        comparison_results = {}
        
        for metric_name, metric_func in self.comparison_metrics.items():
            try:
                result = metric_func(human_data, robot_data)
                comparison_results[metric_name] = result
            except Exception as e:
                print(f"Error computing {metric_name}: {e}")
                comparison_results[metric_name] = {'value': 0.5, 'note': f'Error: {e}'}
        
        # Calculate composite score
        metric_values = [comp['value'] for comp in comparison_results.values() 
                         if isinstance(comp, dict) and 'value' in comp]
        if metric_values:
            composite_score = np.mean(metric_values)
            comparison_results['composite'] = {
                'value': composite_score,
                'individual_scores': metric_values
            }
        
        return comparison_results
    
    def generate_report(self, comparison_results):
        """
        Generate a comprehensive comparison report
        """
        report = {
            'executive_summary': "",
            'detailed_results': comparison_results,
            'recommendations': []
        }
        
        composite = comparison_results.get('composite', {}).get('value', 0.5)
        
        if composite > 0.8:
            report['executive_summary'] = "Robot movement is highly biomimetic and comparable to human performance"
            report['recommendations'].append("Continue current approach - robot performs excellent biomimetic movement")
        elif composite > 0.6:
            report['executive_summary'] = "Robot movement is reasonably biomimetic with some improvements needed"
            report['recommendations'].extend([
                "Investigate specific metrics with low scores", 
                "Consider implementing human-inspired control strategies"
            ])
        elif composite > 0.4:
            report['executive_summary'] = "Robot movement has significant differences from human movement"
            report['recommendations'].extend([
                "Implement bio-inspired control algorithms",
                "Focus on specific metrics with lowest scores",
                "Study human movement data more closely"
            ])
        else:
            report['executive_summary'] = "Robot movement is significantly different from human movement"
            report['recommendations'].extend([
                "Major redesign of control system may be needed",
                "Implement comprehensive bio-inspired control approach",
                "Consider fundamental changes to robot morphology if needed"
            ])
        
        # Add specific metric insights
        for metric, result in comparison_results.items():
            if isinstance(result, dict) and 'value' in result and metric != 'composite':
                score = result['value']
                if score < 0.5:
                    report['recommendations'].append(
                        f"Aim to improve {metric} performance (current: {score:.2f})"
                    )
        
        return report

def run_movement_comparison_lab():
    """
    Run the complete movement comparison lab
    """
    print("Running Movement Comparison Lab: Human vs Robot Movement")
    print("=" * 60)
    
    # Create sample human and robot data
    # In a real lab, this would come from actual motion capture and robot data
    human_data = {
        'joint_angles': np.array([0.5, 0.3, 0.2, 0.1, 0.05]),  # [shoulder, elbow, etc.]
        'endpoint_error': 0.03,  # 3cm error
        'cop_sway': 8.0,  # mm of COP sway
        'mechanical_efficiency': 0.12,  # 12% efficiency
        'acceleration': np.random.randn(100, 3) * 0.5  # Simulate acceleration data
    }
    
    robot_data = {
        'joint_angles': np.array([0.48, 0.32, 0.19, 0.12, 0.04]),  # Similar to human
        'endpoint_error': 0.015,  # 1.5cm error (better accuracy)
        'base_sway': 2.0,  # mm of base sway (better stability)
        'mechanical_efficiency': 0.25,  # 25% efficiency (more efficient electric motors)
        'acceleration': np.random.randn(100, 3) * 0.3  # Potentially smoother
    }
    
    # Set up the comparison lab
    lab = MovementComparisonLab()
    
    # Compare movements
    comparison = lab.compare_movements(human_data, robot_data)
    
    # Generate report
    report = lab.generate_report(comparison)
    
    # Print results
    print(f"\nExecutive Summary: {report['executive_summary']}")
    
    print(f"\nDetailed Comparison Results:")
    for metric, result in comparison.items():
        if isinstance(result, dict) and 'value' in result:
            print(f"  {metric:15s}: {result['value']:.3f}")
            if 'robot_score' in result and 'human_score' in result:
                print(f"      (Human: {result.get('human_score', 0):.3f}, Robot: {result.get('robot_score', 0):.3f})")
    
    print(f"\nRecommendations:")
    for rec in report['recommendations']:
        print(f"  - {rec}")
    
    # Additional specific analysis
    print(f"\nSpecific Analysis:")
    print(f"  Human Joint Angles: {[f'{a:.3f}' for a in human_data['joint_angles']]}")
    print(f"  Robot Joint Angles: {[f'{a:.3f}' for a in robot_data['joint_angles']]}")
    print(f"  Angle Similarity: {comparison['biomimicry']['value']:.3f}")
    
    # Calculate smoothness separately to show detailed analysis
    human_smoothness = np.std(human_data['acceleration'])
    robot_smoothness = np.std(robot_data['acceleration'])
    print(f"  Human Acceleration Std Dev: {human_smoothness:.3f}")
    print(f"  Robot Acceleration Std Dev: {robot_smoothness:.3f}")
    print(f"  Smoothness Ratio (Robot/Human): {robot_smoothness/(human_smoothness + 0.001):.3f} (lower is better)")

run_movement_comparison_lab()
```

## Summary

This comprehensive section on Biomechanics and Human Movement Analysis covers:

1. **Human Biomechanics Fundamentals**: Understanding anatomical systems and segment parameters that govern movement

2. **Gait Analysis**: Comprehensive analysis of walking mechanics, including event detection and phase classification

3. **Upper Extremity Mechanics**: Analysis of arm movement, reaching, and manipulation tasks

4. **Balance Control**: Understanding postural control mechanisms and stability assessment

5. **Energy Efficiency**: Analysis of metabolic costs and efficient movement patterns

6. **Bio-Inspired Control**: Implementing control strategies inspired by human movement control

7. **Motion Capture Analysis**: Processing and analysis of movement data for biomechanical assessment

8. **Human-Robot Comparison**: Systematic comparison of human and robot movement quality

Key concepts covered:
- The importance of multi-joint coordination in natural movement
- Energy efficiency as a key driver of biological movement patterns
- Sensory integration in balance and movement control  
- The role of internal models in motor control
- Bio-inspired approaches to robot control and learning

This foundational understanding enables the design of humanoid robots that move more naturally and efficiently by learning from biological systems.