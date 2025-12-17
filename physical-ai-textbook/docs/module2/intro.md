# Module 2: Digital Twin (Gazebo & Unity)

## Overview
This module explores digital twins for robotics, focusing on Gazebo and Unity as leading simulation platforms. Digital twins allow for safe, cost-effective testing of robotic algorithms before deploying them on real hardware.

## Learning Objectives
By the end of this module, students will be able to:
- Understand the concept of digital twins in robotics
- Configure and use Gazebo for physics-based simulation
- Create complex environments and robot models in Unity
- Transfer simulated behaviors to real robots
- Evaluate simulation fidelity and limitations

## Table of Contents
1. [Introduction to Digital Twins in Robotics](#introduction-to-digital-twins-in-robotics)
2. [Gazebo Simulation Environment](#gazebo-simulation-environment)
3. [Unity for Advanced Simulation](#unity-for-advanced-simulation)
4. [Simulation-to-Reality Transfer Challenges](#simulation-to-reality-transfer-challenges)
5. [Hands-On Lab: Creating a Mobile Robot Simulation](#hands-on-lab-creating-a-mobile-robot-simulation)

## Introduction to Digital Twins in Robotics

### Definition and Purpose
A digital twin is a virtual replica of a physical system that uses real-time data to enable understanding, prediction, and optimization of performance. In robotics, digital twins serve as virtual counterparts of physical robots that allow for:

- Safe testing of algorithms without risk to hardware
- Cost-effective development and debugging
- Accelerated learning through simulation
- Risk-free failure experimentation

```
Physical Robot ←→ Digital Twin (Simulation)
     ↑                      ↑
     └── Real Data ──→ State Replication ──→ Control Commands ──┘
```

### Benefits in Robotics
- **Safety**: Test dangerous maneuvers in simulation before real-world execution
- **Cost Reduction**: Minimize hardware damage and reduce development costs
- **Time Efficiency**: Run multiple experiments in parallel without hardware constraints
- **Scalability**: Develop and test with multiple robots simultaneously
- **Predictability**: Control environmental conditions for repeatable experiments

### Key Components of Digital Twin Systems
1. **Simulation Engine**: Physics, rendering, and environment modeling
2. **Communication Interface**: Real-time data exchange between physical and virtual systems
3. **Model Synchronization**: Keeping digital and physical states aligned
4. **Validation Mechanisms**: Ensuring simulation accuracy

## Gazebo Simulation Environment

### Overview
Gazebo is a physics-based simulation engine with integrated 3D rendering capabilities. It's widely used in the ROS community for simulating robots in indoor and outdoor environments.

### Key Features
- Realistic physics simulation (ODE, Bullet, Simbody)
- Dynamic light effects and realistic rendering
- Sound propagation simulation
- Joint and contact force feedback
- Comprehensive sensor simulation (cameras, laser scanners, IMUs, GPS, etc.)
- Plugin system for custom functionality
- Integration with ROS/ROS 2

### SDF (Simulation Description Format)
SDF is an XML-based format for describing robot models and environments in Gazebo. It allows for detailed specification of robot properties, sensors, and environmental elements.

```xml
<?xml version="1.0"?>
<sdf version="1.6">
  <model name="my_robot">
    <!-- Link definition -->
    <link name="base_link">
      <pose>0 0 0.1 0 0 0</pose>
      
      <!-- Collision geometry -->
      <collision name="collision">
        <geometry>
          <box><size>0.5 0.5 0.2</size></box>
        </geometry>
      </collision>
      
      <!-- Visual geometry -->
      <visual name="visual">
        <geometry>
          <box><size>0.5 0.5 0.2</size></box>
        </geometry>
        <material>
          <ambient>1 0 0 1</ambient>
          <diffuse>1 0 0 1</diffuse>
        </material>
      </visual>
      
      <!-- Sensor definition -->
      <sensor name="camera_sensor" type="camera">
        <camera name="head">
          <horizontal_fov>1.047</horizontal_fov>
          <image>
            <width>800</width>
            <height>600</height>
          </image>
          <clip>
            <near>0.1</near>
            <far>10</far>
          </clip>
        </camera>
      </sensor>
    </link>
    
    <!-- Joint definition -->
    <joint name="wheel_joint" type="continuous">
      <parent>base_link</parent>
      <child>wheel_link</child>
      <axis>
        <xyz>0 1 0</xyz>
      </axis>
    </joint>
  </model>
</sdf>
```

### Physics Engines in Gazebo
Gazebo supports multiple physics engines, each with different characteristics:

- **ODE (Open Dynamics Engine)**: Default engine, good balance of speed and accuracy
- **Bullet**: Good for complex contact scenarios
- **Simbody**: High-accuracy simulation for biomechanical applications

## Unity for Advanced Simulation

### Overview
Unity is a powerful game engine that can be adapted for robotics simulation, offering advanced graphics capabilities and realistic environments.

### Unity Robotics Ecosystem
- **Unity Robotics Hub**: Centralized access to robotics-specific tools and packages
- **ROS-TCP-Connector**: Communication bridge between Unity and ROS/ROS 2
- **Robot Framework**: Templates and tools for creating robot models
- **Perception Package**: Synthetic data generation for training AI models
- **Simulation Package**: Tools for creating and running large-scale simulations

### Setting Up Unity for Robotics
1. Install Unity Hub and Unity 2021.3 LTS or later
2. Install Unity Robotics packages via Package Manager
3. Import ROS-TCP-Connector
4. Configure connection to ROS 2 network

```csharp
// Example Unity script for robot control via ROS
using UnityEngine;
using RosSharp;

public class RobotController : MonoBehaviour
{
    [Header("Robot Configuration")]
    public float linearSpeed = 1.0f;
    public float angularSpeed = 1.0f;
    
    [Header("ROS Connection")]
    public string rosIpAddress = "127.0.0.1";
    public int rosPort = 10000;
    
    private Rigidbody rb;
    private float linearVelocity = 0f;
    private float angularVelocity = 0f;
    
    void Start()
    {
        rb = GetComponent<Rigidbody>();
        ConnectToRos();
    }
    
    void FixedUpdate()
    {
        // Apply movement based on velocities received from ROS
        Vector3 movement = new Vector3(0, 0, linearVelocity) * linearSpeed * Time.fixedDeltaTime;
        movement = transform.TransformDirection(movement);
        
        rb.MovePosition(rb.position + movement);
        rb.MoveRotation(rb.rotation * Quaternion.Euler(0, angularVelocity * angularSpeed * Time.fixedDeltaTime, 0));
    }
    
    public void SetVelocities(float linear, float angular)
    {
        linearVelocity = linear;
        angularVelocity = angular;
    }
    
    private void ConnectToRos()
    {
        // Initialize ROS connection
        RosSocket.Connect(rosIpAddress, rosPort);
    }
    
    void OnApplicationQuit()
    {
        RosSocket.Close();
    }
}
```

### Advantages of Unity for Robotics
- **Photorealistic Rendering**: High-quality graphics for computer vision training
- **Asset Store**: Extensive library of pre-made models and environments
- **Cross-Platform**: Deploy simulations on various platforms
- **Scripting**: Powerful C# scripting for complex behaviors
- **Physics**: Advanced physics simulation with PhysX engine
- **AI Integration**: Built-in ML-Agents for reinforcement learning

### Unity vs. Gazebo Comparison

| Feature | Gazebo | Unity |
|---------|--------|-------|
| Physics Accuracy | Very High | High |
| Graphics Quality | Good | Very High |
| Development Ease | Moderate | Easy |
| Robotics Integration | Excellent (native) | Good (plugins) |
| Community | Large robotics-focused | Large game-focused |
| Cost | Free | Free (personal), Paid (commercial) |
| Learning Curve | Moderate | Moderate |
| Performance | Good | Excellent |

## Simulation-to-Reality Transfer Challenges

### The Sim-to-Real Gap
The sim-to-real gap refers to differences between simulation and reality that can cause algorithms trained in simulation to fail when deployed on real robots.

### Common Issues
1. **Sensor Noise and Bias**
   - Simulated sensors are often idealized
   - Real sensors have noise, drift, and calibration errors
   - Different response times and latencies

2. **Physics Approximation Differences**
   - Simulation physics engines have limitations
   - Real-world friction, elasticity, and contact dynamics
   - Unmodeled hardware dynamics

3. **Environmental Conditions**
   - Lighting variations not captured in simulation
   - Surface properties (friction, texture)
   - External disturbances

4. **Latency and Bandwidth Constraints**
   - Communication delays between components
   - Processing time differences
   - Network limitations

### Domain Randomization
A technique to make algorithms robust by training them with varied simulation parameters.

```python
# Example domain randomization implementation
import numpy as np

class DomainRandomization:
    def __init__(self):
        self.param_ranges = {
            'friction_coeff': (0.1, 0.9),
            'object_mass': (0.5, 2.0),
            'gravity': (9.0, 10.0),
            'light_intensity': (0.5, 1.5),
            'texture_scale': (0.8, 1.2)
        }
    
    def randomize_environment(self):
        """Apply randomized parameters to the simulation"""
        randomized_params = {}
        for param, (min_val, max_val) in self.param_ranges.items():
            randomized_params[param] = np.random.uniform(min_val, max_val)
        return randomized_params
    
    def apply_randomization(self, simulation_env, params):
        """Apply the randomized parameters to the simulation"""
        simulation_env.set_friction(params['friction_coeff'])
        simulation_env.set_gravity(params['gravity'])
        # Apply other parameters...
```

### System Identification
Method to improve simulation fidelity by matching real robot dynamics.

## Hands-On Lab: Creating a Mobile Robot Simulation

### Lab Objective
Create both a Gazebo and Unity simulation of the same mobile robot, comparing their capabilities and limitations.

### Gazebo Simulation Steps
1. Create an SDF model of a wheeled mobile robot
2. Design a custom environment with obstacles
3. Implement basic navigation using ROS 2
4. Test path planning algorithms in the simulation

### Unity Simulation Steps
1. Import the Unity Robotics packages
2. Create a robot model using Unity's physics engine
3. Implement sensor systems (cameras, LIDAR simulation)
4. Test the same navigation algorithms in Unity

### Exercises
**Exercise 2.1**: Compare the performance of a path-following algorithm in both simulators.

**Exercise 2.2**: Implement domain randomization by varying friction coefficients and surface textures.

## Summary
This module introduced digital twin concepts and the two major simulation platforms used in robotics: Gazebo for physics-based simulation and Unity for advanced graphics and realistic environments. Understanding both platforms and their trade-offs is crucial for effective simulation-based robotics development.