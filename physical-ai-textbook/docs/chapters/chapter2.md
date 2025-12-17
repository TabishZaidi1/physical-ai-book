# Chapter 2: Digital Twin (Gazebo & Unity)

## Overview
This chapter explores the concept of digital twins in robotics, focusing on simulation environments like Gazebo and Unity that serve as virtual counterparts to physical robots. We'll cover how these platforms enable safe, cost-effective development and testing of vision-language-action systems.

## Learning Objectives
By the end of this chapter, students will be able to:
- Understand the digital twin concept in robotics
- Create and configure Gazebo simulation environments
- Develop Unity-based robotic simulations
- Implement physics and sensor modeling
- Transfer learned behaviors from simulation to reality
- Evaluate simulation fidelity and limitations

## 2.1 Introduction to Digital Twins in Robotics

### What is a Digital Twin?
A digital twin is a virtual replica of a physical system that uses real-time data to enable understanding, prediction, and optimization of performance. In robotics, digital twins serve several critical functions:

1. **Safe Testing**: Algorithms can be tested without risk to hardware
2. **Cost-Effective Development**: Simulated trials reduce hardware costs
3. **Accelerated Learning**: Thousands of simulation trials can run simultaneously
4. **Risk-Free Experimentation**: Failure modes can be explored safely

### Digital Twin Architecture
```
┌─────────────────────────────────────────────────────────────┐
│                 Digital Twin Architecture                   │
├─────────────────────────────────────────────────────────────┤
│  Physical Robot ←→ Communication Bridge → Digital Replica  │
│      ↑                       ↑                      ↑      │
│      │              Real-time Data Flow            │      │
│      │              (State, Commands)              │      │
│      └───────────────────┴───────────────────────────┘      │
└─────────────────────────────────────────────────────────────┘
```

### Benefits for Physical AI
- **High-Fidelity Physics**: Accurate simulation of real-world physics
- **Flexible Environments**: Create any environment for testing
- **Sensor Simulation**: Realistic sensor data generation
- **Parallel Testing**: Run thousands of simultaneous trials
- **Safety**: No risk of hardware damage during development

## 2.2 Gazebo Physics Simulation

### Gazebo Fundamentals
Gazebo is a physics-based simulation engine with integrated 3D rendering capabilities. It's widely used in the ROS community for simulating robots in indoor and outdoor environments.

### Key Features:
- **Realistic Physics**: Multiple physics engines (ODE, Bullet, DART)
- **Sensor Simulation**: Cameras, LIDAR, IMU, GPS, force/torque sensors
- **Dynamic Light Effects**: Realistic lighting and shadows
- **Sound Propagation**: Acoustic simulation capabilities  
- **Model Database**: Access to thousands of robot and environment models

### Installation and Setup

```bash
# Install Gazebo Harmonic (recommended for ROS 2 Humble)
sudo apt install ros-humble-gazebo-ros-pkgs ros-humble-gazebo-ros2-control

# For NVIDIA Isaac integration
sudo apt install ros-humble-isaac-sim-bridge
```

### SDF (Simulation Description Format)
SDF is the XML-based format for describing robot models and environments in Gazebo:

```xml
<?xml version="1.0" ?>
<sdf version="1.6">
  <model name="my_robot">
    <!-- Links: physical bodies -->
    <link name="base_link">
      <pose>0 0 0.1 0 0 0</pose>
      <inertial>
        <mass>5.0</mass>
        <inertia>
          <ixx>0.1</ixx> <ixy>0</ixy> <ixz>0</ixz>
          <iyy>0.1</iyy> <iyz>0</iyz> <izz>0.2</izz>
        </inertia>
      </inertial>
      
      <!-- Visual properties -->
      <visual name="visual">
        <geometry>
          <box><size>0.5 0.5 0.2</size></box>
        </geometry>
        <material>
          <ambient>0.8 0.8 0.8 1</ambient>
          <diffuse>0.8 0.8 0.8 1</diffuse>
        </material>
      </visual>
      
      <!-- Collision properties -->
      <collision name="collision">
        <geometry>
          <box><size>0.5 0.5 0.2</size></box>
        </geometry>
      </collision>
      
      <!-- Sensors -->
      <sensor name="camera" type="camera">
        <camera name="head">
          <horizontal_fov>1.047</horizontal_fov>
          <image>
            <width>640</width>
            <height>480</height>
            <format>R8G8B8</format>
          </image>
          <clip>
            <near>0.1</near>
            <far>10</far>
          </clip>
        </camera>
      </sensor>
    </link>
    
    <!-- Joints: connections between links -->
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

### Gazebo World Files
World files define the environment, including the robot model, lighting, and other objects:

```xml
<?xml version="1.0" ?>
<sdf version="1.6">
  <world name="my_world">
    <!-- Include models -->
    <include>
      <uri>model://ground_plane</uri>
    </include>
    <include>
      <uri>model://sun</uri>
    </include>
    
    <!-- Place custom models -->
    <model name="my_robot" static="false">
      <include>
        <uri>/path/to/my_robot/model.sdf</uri>
      </include>
      <pose>0 0 0.2 0 0 0</pose>
    </model>
    
    <!-- Add obstacles -->
    <model name="obstacle_1" static="true">
      <link name="link">
        <collision name="collision">
          <geometry>
            <box><size>0.5 0.5 0.5</size></box>
          </geometry>
        </collision>
        <visual name="visual">
          <geometry>
            <box><size>0.5 0.5 0.5</size></box>
          </geometry>
          <material>
            <ambient>0.5 0.5 0.5 1</ambient>
            <diffuse>0.5 0.5 0.5 1</diffuse>
          </material>
        </visual>
      </link>
      <pose>2 2 0.25 0 0 0</pose>
    </model>
    
    <!-- Physics engine configuration -->
    <physics name="1ms" type="ode">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1</real_time_factor>
      <real_time_update_rate>1000</real_time_update_rate>
      <gravity>0 0 -9.8</gravity>
    </physics>
  </world>
</sdf>
```

## 2.3 Advanced Simulation Techniques

### Sensor Modeling in Gazebo

```python
import math
import numpy as np

class GazeboSensorSimulator:
    """
    Advanced sensor simulation for Gazebo environments
    """
    def __init__(self):
        self.camera_noise_params = {
            'gaussian_noise_std': 0.005,  # Standard deviation of Gaussian noise
            'salt_pepper_prob': 0.001,    # Salt and pepper noise probability
            'uniform_noise_range': 0.01   # Range for uniform noise
        }
        
        self.lidar_noise_params = {
            'range_noise_std': 0.02,      # Range measurement noise (meters)
            'angular_resolution': 0.01,   # Angular resolution (radians)
            'min_range': 0.1,             # Minimum measurable range (m)
            'max_range': 10.0             # Maximum measurable range (m)
        }
        
        self.imu_noise_params = {
            'accelerometer_noise': 0.017, # Noise density (m/s^2/sqrt(Hz))
            'gyroscope_noise': 0.00014,  # Noise density (rad/s/sqrt(Hz))
            'bias_random_walk': 0.001    # Bias random walk (m/s^3/sqrt(Hz))
        }
    
    def simulate_camera(self, image, camera_params):
        """
        Simulate realistic camera sensor with noise and distortion
        """
        # Add Gaussian noise
        gaussian_noise = np.random.normal(
            0, self.camera_noise_params['gaussian_noise_std'], image.shape
        )
        
        noisy_image = np.clip(image.astype(np.float32) + gaussian_noise, 0, 255).astype(np.uint8)
        
        # Add salt and pepper noise
        if np.random.random() < self.camera_noise_params['salt_pepper_prob']:
            # Salt noise (white pixels)
            salt_coords = np.random.random(image.shape[:2]) < 0.5
            noisy_image[salt_coords] = 255
            
            # Pepper noise (black pixels)  
            pepper_coords = np.random.random(image.shape[:2]) < 0.5
            noisy_image[pepper_coords] = 0
        
        # Apply lens distortion (simplified)
        noisy_image = self._apply_lens_distortion(
            noisy_image, camera_params['distortion_coeffs']
        )
        
        return noisy_image
    
    def _apply_lens_distortion(self, image, distortion_coeffs):
        """
        Apply lens distortion to simulate real camera imperfections
        """
        # Simplified radial and tangential distortion model
        k1, k2, p1, p2 = distortion_coeffs[:4]  # Radial and tangential coefficients
        
        # Get image dimensions
        h, w = image.shape[:2]
        
        # Create coordinate grids
        x_coords, y_coords = np.meshgrid(np.arange(w), np.arange(h))
        x_coords = x_coords.astype(np.float32)
        y_coords = y_coords.astype(np.float32)
        
        # Convert to normalized coordinates
        cx, cy = w/2, h/2  # Principal point
        x_norm = (x_coords - cx) / cx
        y_norm = (y_coords - cy) / cy
        
        # Calculate distorted coordinates
        r_squared = x_norm**2 + y_norm**2
        
        x_distorted = x_norm * (1 + k1 * r_squared + k2 * r_squared**2) + \
                     2 * p1 * x_norm * y_norm + p2 * (r_squared + 2 * x_norm**2)
        
        y_distorted = y_norm * (1 + k1 * r_squared + k2 * r_squared**2) + \
                     p1 * (r_squared + 2 * y_norm**2) + 2 * p2 * x_norm * y_norm
        
        # Convert back to pixel coordinates
        x_distorted = x_distorted * cx + cx
        y_distorted = y_distorted * cy + cy
        
        # Apply distortion using OpenCV remap
        try:
            import cv2
            map_x = x_distorted.astype(np.float32)
            map_y = y_distorted.astype(np.float32)
            
            distorted_image = cv2.remap(
                image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
            )
            
            return distorted_image
        except ImportError:
            # If OpenCV not available, return original image
            return image
    
    def simulate_lidar(self, ground_truth_distances, lidar_params):
        """
        Simulate realistic LiDAR sensor with noise
        """
        # Add range noise
        noisy_distances = []
        for distance in ground_truth_distances:
            if distance < self.lidar_noise_params['max_range']:
                noise = np.random.normal(0, self.lidar_noise_params['range_noise_std'])
                noisy_distance = max(
                    self.lidar_noise_params['min_range'],
                    min(
                        distance + noise,
                        self.lidar_noise_params['max_range']
                    )
                )
                noisy_distances.append(noisy_distance)
            else:
                # For ranges beyond max, add sensor-specific noise
                noisy_distances.append(float('inf'))
        
        return noisy_distances
    
    def simulate_imu(self, true_state, dt):
        """
        Simulate IMU readings with noise and bias
        """
        # Extract true states
        true_acceleration = true_state.get('acceleration', np.zeros(3))
        true_angular_velocity = true_state.get('angular_velocity', np.zeros(3))
        
        # Add noise to acceleration
        accel_noise = np.random.normal(
            0, self.imu_noise_params['accelerometer_noise'] * np.sqrt(1.0/dt), 3
        )
        
        # Add bias random walk to acceleration
        self.accel_bias = getattr(self, 'accel_bias', np.zeros(3))
        self.accel_bias += np.random.normal(0, self.imu_noise_params['bias_random_walk'] * np.sqrt(dt), 3)
        
        simulated_accel = true_acceleration + accel_noise + self.accel_bias
        
        # Add noise to gyroscope
        gyro_noise = np.random.normal(
            0, self.imu_noise_params['gyroscope_noise'] * np.sqrt(1.0/dt), 3
        )
        
        # Add bias random walk to gyroscope
        self.gyro_bias = getattr(self, 'gyro_bias', np.zeros(3))
        self.gyro_bias += np.random.normal(0, self.imu_noise_params['bias_random_walk'] * np.sqrt(dt), 3)
        
        simulated_gyro = true_angular_velocity + gyro_noise + self.gyro_bias
        
        return {
            'linear_acceleration': simulated_accel,
            'angular_velocity': simulated_gyro,
            'acceleration_bias': self.accel_bias,
            'gyroscope_bias': self.gyro_bias
        }

# Example: Creating a custom robot in Gazebo
def create_robot_with_sensors(robot_name, joint_config, sensor_config):
    """
    Create a robot model with specified joints and sensors
    """
    robot_sdf = f"""<?xml version="1.0" ?>
<sdf version="1.6">
  <model name="{robot_name}">
    <!-- Base link -->
    <link name="base_link">
      <inertial>
        <mass>10.0</mass>
        <inertia>
          <ixx>0.4</ixx> <ixy>0</ixy> <ixz>0</ixz>
          <iyy>0.4</iyy> <iyz>0</iyz> <izz>0.8</izz>
        </inertia>
      </inertial>
      
      <visual name="base_visual">
        <geometry>
          <box><size>0.8 0.6 0.4</size></box>
        </geometry>
        <material>
          <ambient>0.1 0.1 0.1 1</ambient>
          <diffuse>0.4 0.4 0.4 1</diffuse>
        </material>
      </visual>
      
      <collision name="base_collision">
        <geometry>
          <box><size>0.8 0.6 0.4</size></box>
        </geometry>
      </collision>
    </link>
"""
    
    # Add joints based on configuration
    for joint_name, joint_data in joint_config.items():
        robot_sdf += f"""
    <joint name="{joint_name}" type="{joint_data['type']}">
      <parent>base_link</parent>
      <child>{joint_data['child']}</child>
      <pose>{joint_data['pose']}</pose>
      <axis>
        <xyz>{joint_data['axis']}</xyz>
        <limit>
          <lower>{joint_data['lower_limit']}</lower>
          <upper>{joint_data['upper_limit']}</upper>
          <effort>{joint_data['effort']}</effort>
          <velocity>{joint_data['velocity']}</velocity>
        </limit>
      </axis>
    </joint>
"""
        # Add child link for joint
        robot_sdf += f"""
    <link name="{joint_data['child']}">
      <inertial>
        <mass>{joint_data.get('mass', 1.0)}</mass>
        <inertia>
          <ixx>{joint_data.get('ixx', 0.01)}</ixx> <ixy>0</ixy> <ixz>0</ixz>
          <iyy>{joint_data.get('iyy', 0.01)}</iyy> <iyz>0</iyz> <izz>{joint_data.get('izz', 0.01)}</izz>
        </inertia>
      </inertial>
      
      <visual name="visual">
        <geometry>
          <cylinder><radius>{joint_data.get('radius', 0.05)}</radius><length>{joint_data.get('length', 0.2)}</length></cylinder>
        </geometry>
        <material>
          <ambient>0.6 0.6 0.6 1</ambient>
          <diffuse>0.8 0.8 0.8 1</diffuse>
        </material>
      </visual>
      
      <collision name="collision">
        <geometry>
          <cylinder><radius>{joint_data.get('radius', 0.05)}</radius><length>{joint_data.get('length', 0.2)}</length></cylinder>
        </geometry>
      </collision>
    </link>
"""
    
    # Add sensors based on configuration
    for sensor_name, sensor_data in sensor_config.items():
        if sensor_data['type'] == 'camera':
            robot_sdf += f"""
    <sensor name="{sensor_name}" type="camera">
      <pose>{sensor_data['pose']}</pose>
      <camera name="head">
        <horizontal_fov>{sensor_data.get('fov', 1.047)}</horizontal_fov>
        <image>
          <width>{sensor_data.get('width', 640)}</width>
          <height>{sensor_data.get('height', 480)}</height>
          <format>{sensor_data.get('format', 'R8G8B8')}</format>
        </image>
        <clip>
          <near>{sensor_data.get('near', 0.1)}</near>
          <far>{sensor_data.get('far', 10.0)}</far>
        </clip>
        <noise>
          <type>gaussian</type>
          <mean>0.0</mean>
          <stddev>{sensor_data.get('noise_std', 0.007)}</stddev>
        </noise>
      </camera>
    </sensor>
"""
        elif sensor_data['type'] == 'lidar':
            robot_sdf += f"""
    <sensor name="{sensor_name}" type="ray">
      <pose>{sensor_data['pose']}</pose>
      <ray>
        <scan>
          <horizontal>
            <samples>{sensor_data.get('samples', 720)}</samples>
            <resolution>1</resolution>
            <min_angle>{sensor_data.get('min_angle', -math.pi)}</min_angle>
            <max_angle>{sensor_data.get('max_angle', math.pi)}</max_angle>
          </horizontal>
        </scan>
        <range>
          <min>{sensor_data.get('range_min', 0.1)}</min>
          <max>{sensor_data.get('range_max', 30.0)}</max>
          <resolution>{sensor_data.get('range_resolution', 0.01)}</resolution>
        </range>
      </ray>
    </sensor>
"""
    
    robot_sdf += """
  </model>
</sdf>"""
    
    return robot_sdf
```

## 2.4 Unity Integration for Advanced Simulation

### Unity Robotics Toolkit

Unity provides advanced graphics and physics simulation capabilities that complement traditional robotics simulation tools:

```csharp
using UnityEngine;
using System.Collections;
using UnityEngine.XR;
using Unity.Robotics.ROSTCPConnector;
using RosMessageTypes.Sensor;
using RosMessageTypes.Geometry;

public class UnityRobotController : MonoBehaviour
{
    [Header("Robot Configuration")]
    public RobotModelConfig robotConfig;
    
    [Header("ROS Connection")]  
    public string rosIpAddress = "127.0.0.1";
    public int rosPort = 10000;
    
    [Header("Simulation Parameters")]
    public float simulationTimeStep = 0.01f;  // 100 Hz
    
    // Robot state
    private Vector3[] jointPositions;
    private Vector3[] jointVelocities;
    private Vector3[] jointAccelerations;
    
    // ROS communication
    private ROSConnection ros;
    
    // Sensor simulation
    private Camera unityCamera;
    private UnityEngine.XR.XRNode xrNode;
    
    void Start()
    {
        // Initialize ROS connection
        ros = ROSConnection.GetOrCreateInstance();
        ros.Initialize(rosIpAddress, rosPort);
        
        // Find camera component
        unityCamera = GetComponentInChildren<Camera>();
        
        // Initialize robot configuration
        InitializeRobotState();
        
        // Start sensor publishing
        StartCoroutine(PublishSensors());
    }
    
    void InitializeRobotState()
    {
        if (robotConfig != null && robotConfig.jointNames.Length > 0)
        {
            jointPositions = new Vector3[robotConfig.jointNames.Length];
            jointVelocities = new Vector3[robotConfig.jointNames.Length]; 
            jointAccelerations = new Vector3[robotConfig.jointNames.Length];
            
            // Initialize with default positions
            for (int i = 0; i < jointPositions.Length; i++)
            {
                jointPositions[i] = robotConfig.defaultJointPositions[i];
            }
        }
    }
    
    IEnumerator PublishSensors()
    {
        while (true)
        {
            // Publish camera image
            PublishCameraImage();
            
            // Publish joint states  
            PublishJointStates();
            
            // Publish IMU data
            PublishIMUData();
            
            yield return new WaitForSeconds(simulationTimeStep);
        }
    }
    
    void PublishCameraImage()
    {
        if (unityCamera != null)
        {
            // Capture image from Unity camera
            Texture2D screenTexture = new Texture2D(unityCamera.pixelWidth, unityCamera.pixelHeight, TextureFormat.RGB24, false);
            
            // Render camera to texture
            RenderTexture.active = unityCamera.targetTexture;
            screenTexture.ReadPixels(new Rect(0, 0, unityCamera.pixelWidth, unityCamera.pixelHeight), 0, 0);
            screenTexture.Apply();
            
            // Convert to ROS image message
            var imageMsg = new SensorMsgs.Image();
            imageMsg.height = unityCamera.pixelHeight;
            imageMsg.width = unityCamera.pixelWidth;
            imageMsg.encoding = "rgb8";
            imageMsg.is_bigendian = 0;
            
            // Convert texture to byte array
            byte[] imageBytes = screenTexture.EncodeToPNG();
            imageMsg.data = imageBytes;
            imageMsg.step = 3 * unityCamera.pixelWidth;  // 3 bytes per pixel for RGB
            
            // Publish to ROS topic
            ros.Publish("/unity/camera/image_raw", imageMsg);
            
            // Clean up
            Destroy(screenTexture);
        }
    }
    
    void PublishJointStates()
    {
        var jointStateMsg = new SensorMsgs.JointState();
        jointStateMsg.name = new System.Collections.Generic.List<string>();
        jointStateMsg.position = new System.Collections.Generic.List<double>();
        jointStateMsg.velocity = new System.Collections.Generic.List<double>();
        jointStateMsg.effort = new System.Collections.Generic.List<double>();
        
        // Fill message with current joint state
        for (int i = 0; i < jointPositions.Length; i++)
        {
            jointStateMsg.name.Add(robotConfig.jointNames[i]);
            jointStateMsg.position.Add(jointPositions[i].magnitude);
            jointStateMsg.velocity.Add(jointVelocities[i].magnitude);
            jointStateMsg.effort.Add(0.0);  // Effort simulation not implemented
        }
        
        // Timestamp
        jointStateMsg.header = new std_msgs.Header();
        jointStateMsg.header.stamp = new builtin_interfaces.Time();
        jointStateMsg.header.frame_id = "base_link";
        
        ros.Publish("/unity/joint_states", jointStateMsg);
    }
    
    void PublishIMUData()
    {
        var imuMsg = new SensorMsgs.Imu();
        
        // Fill with Unity's gravity and acceleration data
        imuMsg.linear_acceleration = new GeometryMsgs.Vector3(
            Physics.gravity.x,
            Physics.gravity.y, 
            Physics.gravity.z
        );
        
        // Angular velocity from rigidbody if available
        Rigidbody rb = GetComponent<Rigidbody>();
        if (rb != null)
        {
            imuMsg.angular_velocity = new GeometryMsgs.Vector3(
                rb.angularVelocity.x,
                rb.angularVelocity.y,
                rb.angularVelocity.z
            );
        }
        
        // Orientation (simplified)
        imuMsg.orientation = new GeometryMsgs.Quaternion(
            transform.rotation.x,
            transform.rotation.y,
            transform.rotation.z,
            transform.rotation.w
        );
        
        ros.Publish("/unity/imu/data", imuMsg);
    }
    
    void OnDestroy()
    {
        if (ros != null)
        {
            ros.Disconnect();
        }
    }
}

[System.Serializable]
public class RobotModelConfig
{
    public string[] jointNames;
    public Vector3[] defaultJointPositions;
    public Vector3[] jointLimitsMin;
    public Vector3[] jointLimitsMax;
    public float[] jointVelLimits;
    public string[] jointTypes;  // "revolute", "prismatic", etc.
    
    // Sensor configurations
    public SensorConfig[] sensors;
}

[System.Serializable]
public class SensorConfig
{
    public string name;
    public string type;  // "camera", "lidar", "imu", etc.
    public int[] position;  // [x, y, z] in Unity coordinates
    public int[] rotation;  // [x, y, z, w] as quaternion
    public int[] parameters; // Sensor-specific parameters (resolution, fov, etc.)
}
```

### Unity-ROS Bridge Implementation

```python
# Python script for Unity-ROS bridge
import socket
import struct
import json
import threading
import time
from dataclasses import dataclass
import numpy as np

@dataclass
class UnityRobotState:
    """
    Data structure to hold Unity robot state information
    """
    joint_positions: np.ndarray
    joint_velocities: np.ndarray
    joint_accelerations: np.ndarray
    end_effector_pose: np.ndarray  # [x, y, z, qx, qy, qz, qw]
    robot_position: np.ndarray     # [x, y, z]
    robot_orientation: np.ndarray  # [qx, qy, qz, qw]
    sensor_readings: dict          # Camera, IMU, etc. readings
    timestamp: float

class UnityROSBridge:
    """
    Bridge between Unity simulation and ROS 2
    """
    def __init__(self, unity_ip="127.0.0.1", unity_port=10000, ros_context=None):
        self.unity_ip = unity_ip
        self.unity_port = unity_port
        self.ros_context = ros_context
        
        # Create socket for Unity communication
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.settimeout(5.0)
        
        # Robot state storage
        self.current_state = None
        self.state_lock = threading.Lock()
        
        # ROS publishers (these would be initialized with actual ROS nodes)
        self.publishers = {}
        self.subscribers = {}
        
        # Unity message handlers
        self.message_handlers = {
            'sensor_data': self._handle_sensor_data,
            'robot_state': self._handle_robot_state,
            'collision_data': self._handle_collision_data,
            'environment_data': self._handle_environment_data
        }
    
    def connect_to_unity(self):
        """Connect to Unity simulation"""
        try:
            self.socket.connect((self.unity_ip, self.unity_port))
            print(f"Connected to Unity at {self.unity_ip}:{self.unity_port}")
            
            # Start receiving thread
            self.receive_thread = threading.Thread(target=self._receive_messages, daemon=True)
            self.receive_thread.start()
            
            return True
        except Exception as e:
            print(f"Failed to connect to Unity: {e}")
            return False
    
    def send_command(self, command_type: str, command_data: dict):
        """Send command to Unity"""
        message = {
            'type': command_type,
            'data': command_data,
            'timestamp': time.time()
        }
        
        try:
            # Serialize message
            message_bytes = json.dumps(message).encode('utf-8')
            
            # Send message length first, then message
            length = struct.pack('!I', len(message_bytes))
            self.socket.send(length + message_bytes)
            
            return True
        except Exception as e:
            print(f"Failed to send command to Unity: {e}")
            return False
    
    def _receive_messages(self):
        """Receive messages from Unity (runs in separate thread)"""
        while True:
            try:
                # Receive message length (4 bytes)
                length_bytes = self._recv_all(4)
                if not length_bytes:
                    break
                
                length = struct.unpack('!I', length_bytes)[0]
                
                # Receive message data
                data_bytes = self._recv_all(length)
                if not data_bytes:
                    break
                
                # Deserialize message
                message = json.loads(data_bytes.decode('utf-8'))
                
                # Handle message
                message_type = message.get('type', 'unknown')
                if message_type in self.message_handlers:
                    self.message_handlers[message_type](message)
                else:
                    print(f"Unknown message type: {message_type}")
            
            except Exception as e:
                print(f"Error receiving message from Unity: {e}")
                break
    
    def _recv_all(self, length):
        """Receive exactly 'length' bytes from socket"""
        data = b''
        while len(data) < length:
            packet = self.socket.recv(length - len(data))
            if not packet:
                return None
            data += packet
        return data
    
    def _handle_robot_state(self, message):
        """Handle robot state message from Unity"""
        state_data = message.get('data', {})
        
        # Convert to UnityRobotState
        robot_state = UnityRobotState(
            joint_positions=np.array(state_data.get('joint_positions', [])),
            joint_velocities=np.array(state_data.get('joint_velocities', [])),
            joint_accelerations=np.array(state_data.get('joint_accelerations', [])),
            end_effector_pose=np.array(state_data.get('end_effector_pose', [0, 0, 0, 0, 0, 0, 1])),
            robot_position=np.array(state_data.get('robot_position', [0, 0, 0])),
            robot_orientation=np.array(state_data.get('robot_orientation', [0, 0, 0, 1])),
            sensor_readings=state_data.get('sensor_readings', {}),
            timestamp=message.get('timestamp', time.time())
        )
        
        # Update current state
        with self.state_lock:
            self.current_state = robot_state
        
        # Publish to ROS
        self._publish_to_ros('robot_state', robot_state)
    
    def _handle_sensor_data(self, message):
        """Handle sensor data message from Unity"""
        sensor_data = message.get('data', {})
        
        # Publish sensor data to appropriate ROS topics
        for sensor_type, data in sensor_data.items():
            self._publish_sensor_data(sensor_type, data)
    
    def _publish_sensor_data(self, sensor_type, data):
        """Publish sensor data to ROS topic"""
        # This would use actual ROS publishers
        # For example:
        if sensor_type == 'camera':
            # Convert Unity camera data to ROS sensor_msgs/Image
            # camera_msg = self._convert_unity_camera_to_ros_image(data)
            # self.publishers['camera'].publish(camera_msg)
            pass
        elif sensor_type == 'lidar':
            # Convert Unity lidar data to ROS sensor_msgs/LaserScan
            # lidar_msg = self._convert_unity_lidar_to_ros_scan(data)
            # self.publishers['lidar'].publish(lidar_msg)
            pass
        elif sensor_type == 'imu':
            # Convert Unity IMU data to ROS sensor_msgs/Imu
            # imu_msg = self._convert_unity_imu_to_ros_imu(data)
            # self.publishers['imu'].publish(imu_msg)
            pass
    
    def _convert_unity_camera_to_ros_image(self, unity_camera_data):
        """Convert Unity camera data to ROS Image message"""
        # This would handle the conversion
        pass
    
    def _convert_unity_lidar_to_ros_scan(self, unity_lidar_data):
        """Convert Unity lidar data to ROS LaserScan message"""
        # This would handle the conversion
        pass
    
    def _convert_unity_imu_to_ros_imu(self, unity_imu_data):
        """Convert Unity IMU data to ROS Imu message"""
        # This would handle the conversion
        pass
    
    def _publish_to_ros(self, topic, msg):
        """Publish message to ROS topic"""
        # This would interface with actual ROS publishing
        pass
    
    def execute_unity_simulation_step(self, action_commands):
        """Execute one simulation step in Unity with given actions"""
        # Send action commands to Unity
        success = self.send_command('action_commands', action_commands)
        
        if success:
            # Wait for state update
            time.sleep(0.01)  # Unity simulation time step
            return self.current_state
        else:
            return None
    
    def reset_simulation(self):
        """Reset Unity simulation to initial state"""
        return self.send_command('reset', {})
    
    def set_simulation_speed(self, speed_factor=1.0):
        """Set Unity simulation speed relative to real-time"""
        return self.send_command('set_simulation_speed', {'factor': speed_factor})
    
    def create_environment(self, env_config):
        """Create custom environment in Unity"""
        return self.send_command('create_environment', env_config)

# Example usage in a VLA system
class UnityGazeboVLAIntegration:
    """
    Integration of Unity and Gazebo for complementary simulation
    """
    def __init__(self, unity_bridge, gazebo_interface):
        self.unity_bridge = unity_bridge
        self.gazebo_interface = gazebo_interface
        
        self.current_simulation = 'gazebo'  # or 'unity'
        self.simulation_switch_threshold = 0.5  # Switch when confidence drops below this
    
    def switch_to_unity_simulation(self):
        """Switch to Unity for complex visual tasks"""
        if self.unity_bridge.connect_to_unity():
            self.current_simulation = 'unity'
            return True
        return False
    
    def switch_to_gazebo_simulation(self):
        """Switch to Gazebo for physics-intensive tasks"""
        self.current_simulation = 'gazebo'
        return True
    
    def simulate_vla_task(self, vision_input, language_command, action_type):
        """
        Simulate VLA task using appropriate simulator
        """
        if self._requires_photorealistic_simulation(vision_input, action_type):
            # Use Unity for tasks requiring realistic visuals
            if self.current_simulation != 'unity':
                self.switch_to_unity_simulation()
            
            return self._execute_in_unity(vision_input, language_command, action_type)
        
        elif self._requires_high_fidelity_physics(action_type):
            # Use Gazebo for tasks requiring accurate physics
            if self.current_simulation != 'gazebo':
                self.switch_to_gazebo_simulation()
            
            return self._execute_in_gazebo(vision_input, language_command, action_type)
        
        else:
            # Use current simulator
            if self.current_simulation == 'unity':
                return self._execute_in_unity(vision_input, language_command, action_type)
            else:
                return self._execute_in_gazebo(vision_input, language_command, action_type)
    
    def _requires_photorealistic_simulation(self, vision_input, action_type):
        """Determine if task requires photorealistic simulation"""
        # Complex visual recognition, fine manipulation requiring visual feedback
        if action_type in ['precise_grasping', 'visual_servoing', 'object_recognition']:
            return True
        
        # High-resolution image processing
        if 'high_resolution' in vision_input.get('requirements', []):
            return True
        
        # Appearance-dependent tasks
        if 'appearance' in vision_input.get('modalities', []):
            return True
        
        return False
    
    def _requires_high_fidelity_physics(self, action_type):
        """Determine if task requires high-fidelity physics"""
        if action_type in ['dynamic_manipulation', 'physics_prediction', 'force_control']:
            return True
        
        # Multi-body interactions
        if 'contact' in action_type or 'force' in action_type:
            return True
        
        return False
    
    def _execute_in_unity(self, vision_input, language_command, action_type):
        """Execute task in Unity simulation"""
        # Convert vision and language to Unity-specific format
        unity_vision = self._preprocess_for_unity(vision_input)
        unity_command = self._preprocess_language_for_unity(language_command)
        
        # Execute in Unity
        action_commands = {
            'vision_input': unity_vision,
            'language_command': unity_command,
            'action_type': action_type
        }
        
        unity_state = self.unity_bridge.execute_unity_simulation_step(action_commands)
        
        # Convert Unity state back to general format
        processed_state = self._process_unity_state(unity_state)
        
        return processed_state
    
    def _execute_in_gazebo(self, vision_input, language_command, action_type):
        """Execute task in Gazebo simulation"""
        # Convert vision and language to Gazebo format
        gazebo_vision = self._preprocess_for_gazebo(vision_input)
        gazebo_command = self._preprocess_language_for_gazebo(language_command)
        
        # Execute in Gazebo (this would interface with Gazebo simulation)
        # For now, return mock response
        gazebo_state = self._simulate_gazebo_execution(
            gazebo_vision, gazebo_command, action_type
        )
        
        # Convert Gazebo state back to general format
        processed_state = self._process_gazebo_state(gazebo_state)
        
        return processed_state
    
    def _simulate_gazebo_execution(self, vision_input, command, action_type):
        """Simulate Gazebo execution (mock implementation)"""
        # This would interface with actual Gazebo simulation
        # For now, return mock state based on action type
        if action_type == 'grasp':
            return {
                'success': np.random.random() > 0.2,  # 80% success rate
                'object_grasped': True if np.random.random() > 0.2 else False,
                'gripper_force': np.random.uniform(5, 20),
                'contact_points': [[0.1, 0.2, 0.3], [0.11, 0.21, 0.29]]
            }
        elif action_type == 'navigate':
            return {
                'position': [np.random.uniform(-2, 2), np.random.uniform(-2, 2), 0],
                'orientation': [0, 0, np.random.uniform(-np.pi, np.pi)],
                'collisions': 0,
                'path_success': True
            }
        else:
            return {'simulation_complete': True}

def demonstrate_digital_twin_integration():
    """
    Demonstrate digital twin integration concepts
    """
    print("Digital Twin Integration Demo")
    print("=" * 40)
    
    # Simulate Unity-ROS integration
    unity_bridge = UnityROSBridge()
    
    # Create mock robot configuration
    robot_config = {
        'name': 'unity_robot',
        'joints': 7,
        'links': ['base', 'shoulder', 'elbow', 'wrist', 'hand'],
        'sensors': ['camera', 'lidar', 'imu', 'force_torque'],
        'control_rate': 100  # Hz
    }
    
    print(f"Robot configuration: {robot_config}")
    
    # Simulate Gazebo environment
    gazebo_env = f"""
<sdf version="1.6">
  <world name="digital_twin_world">
    <include>
      <uri>model://ground_plane</uri>
    </include>
    <include>
      <uri>model://sun</uri>
    </include>
    
    <!-- Unity robot model (imported) -->
    <include>
      <uri>/models/unity_robot/model.sdf</uri>
    </include>
    
    <!-- Objects for interaction -->
    <model name="test_cube" static="false">
      <link name="link">
        <inertial>
          <mass>0.1</mass>
          <inertia>
            <ixx>0.0001</ixx> <ixy>0</ixy> <ixz>0</ixz>
            <iyy>0.0001</iyy> <iyz>0</iyz> <izz>0.0001</izz>
          </inertia>
        </inertial>
        <visual name="visual">
          <geometry><box><size>0.1 0.1 0.1</size></box></geometry>
        </visual>
        <collision name="collision">
          <geometry><box><size>0.1 0.1 0.1</size></box></geometry>
        </collision>
      </link>
      <pose>0.5 0 0.05 0 0 0</pose>
    </model>
  </world>
</sdf>
"""
    
    print(f"\nGazebo environment configuration loaded")
    print(f"Digital twin environment setup complete")
    
    # Simulate VLA execution in both simulators
    vla_integration = UnityGazeboVLAIntegration(unity_bridge, mock_gazebo_interface)
    
    # Example VLA task
    vision_input = {
        'image': np.random.rand(480, 640, 3),
        'depth': np.random.rand(480, 640),
        'camera_params': {'fx': 525, 'fy': 525, 'cx': 319.5, 'cy': 239.5}
    }
    
    language_command = "Pick up the red cube on the table"
    action_type = "grasp"
    
    state_result = vla_integration.simulate_vla_task(
        vision_input, language_command, action_type
    )
    
    print(f"\nVLA task execution result: {state_result}")
    print(f"Simulation platform used: {vla_integration.current_simulation}")
    print(f"Task success: {state_result.get('success', False)}")
    
    if 'object_grasped' in state_result:
        print(f"Object grasped: {state_result['object_grasped']}")
    
    print(f"\nDigital twin integration demonstration complete")

demonstrate_digital_twin_integration()
```

## 2.5 Simulation-to-Reality Transfer

### Domain Randomization

One of the most effective techniques for improving sim-to-real transfer is domain randomization:

```python
class DomainRandomizationSystem:
    """
    System for domain randomization to improve sim-to-real transfer
    """
    def __init__(self):
        self.domain_ranges = {
            'physics': {
                'gravity': (9.7, 9.9),  # Range of Earth's gravity
                'friction': (0.1, 0.9),  # Range of friction coefficients
                'restitution': (0.0, 0.3),  # Range of bounciness
                'mass': (0.8, 1.2),  # Range to vary object masses
                'damping': (0.9, 1.1)   # Range of damping coefficients
            },
            'rendering': {
                'lighting': (0.5, 1.5),  # Range of lighting intensity
                'texture': (0.0, 1.0),   # Probability of changing textures
                'color': (0.0, 1.0),     # Probability of changing colors
                'shadows': (0.0, 1.0)    # Range of shadow intensity
            },
            'sensors': {
                'noise': (0.001, 0.05),  # Range of sensor noise
                'bias': (-0.01, 0.01),   # Range of sensor bias
                'delay': (0.0, 0.02),    # Range of sensor delay (seconds)
                'dropout': (0.0, 0.05)   # Probability of sensor dropout
            }
        }
    
    def randomize_environment(self, step_count=0):
        """
        Randomize environment parameters for domain randomization
        """
        randomization_params = {}
        
        # Randomize physics parameters
        for param_name, (min_val, max_val) in self.domain_ranges['physics'].items():
            if param_name == 'gravity':
                gravity_magnitude = np.random.uniform(min_val, max_val)
                randomization_params['gravity'] = [0, 0, -gravity_magnitude]
            elif param_name in ['friction', 'restitution', 'mass', 'damping']:
                randomization_params[param_name] = np.random.uniform(min_val, max_val)
        
        # Randomize rendering parameters
        for param_name, (min_val, max_val) in self.domain_ranges['rendering'].items():
            if param_name == 'lighting':
                randomization_params['lighting_intensity'] = np.random.uniform(min_val, max_val)
            elif param_name == 'shadow':
                randomization_params['shadow_intensity'] = np.random.uniform(min_val, max_val)
        
        # Randomize sensor parameters
        for param_name, (min_val, max_val) in self.domain_ranges['sensors'].items():
            if param_name == 'noise':
                randomization_params['sensor_noise_range'] = (min_val, max_val)
            elif param_name == 'bias':
                randomization_params['sensor_bias_range'] = (min_val, max_val)
            elif param_name == 'dropout':
                randomization_params['sensor_dropout_prob'] = np.random.uniform(min_val, max_val)
        
        # Apply randomization to simulator
        self._apply_randomization_to_simulator(randomization_params)
        
        return randomization_params
    
    def _apply_randomization_to_simulator(self, randomization_params):
        """
        Apply randomization parameters to the simulator
        """
        # This would interface with Gazebo or Unity APIs
        # For Gazebo:
        if hasattr(self, 'gazebo_client'):
            # Modify Gazebo physics parameters
            if 'gravity' in randomization_params:
                self.gazebo_client.set_gravity(randomization_params['gravity'])
        
        # For Unity:
        if hasattr(self, 'unity_bridge'):
            # Modify Unity physics settings (would require Unity implementation)
            pass
    
    def curriculum_randomization(self, episode_count, episode_progress):
        """
        Adjust randomization based on learning progress
        Start with low variance, increase during training, decrease at end
        """
        # Curriculum learning approach
        if episode_count < 10000:  # Early training phase
            # Low randomization for easier learning
            curriculum_factor = 0.3 + 0.2 * (episode_progress)
        elif episode_count < 50000:  # Middle training phase
            # High randomization for robustness
            curriculum_factor = 0.5 + 0.4 * (episode_count / 50000)
        else:  # Late training phase
            # Reduce randomization to fine-tune
            curriculum_factor = 0.9 - 0.3 * (min(1.0, (episode_count - 50000) / 10000))
        
        # Apply curriculum factor to all ranges
        curriculum_params = {}
        for category, params in self.domain_ranges.items():
            curriculum_params[category] = {}
            for param_name, (min_val, max_val) in params.items():
                range_size = max_val - min_val
                center = (min_val + max_val) / 2
                curriculum_range = range_size * curriculum_factor
                curriculum_params[category][param_name] = (
                    center - curriculum_range / 2,
                    center + curriculum_range / 2
                )
        
        return curriculum_params

class SystemIdentificationTransfer:
    """
    System identification methods for improving sim-to-real transfer
    """
    def __init__(self):
        self.sim_model_params = {
            'mass': {},
            'inertia': {},
            'friction': {},
            'com_offset': {},
            'actuator_dynamics': {}
        }
        
        self.real_system_data = []
        self.sim_to_real_calibration = {}
    
    def collect_system_id_data(self, robot_interface, trajectories):
        """
        Collect data for system identification from real robot
        """
        collected_data = {
            'inputs': [],      # Joint torques, forces, commands
            'outputs': [],     # Joint positions, velocities, accelerations
            'states': [],      # Full robot states
            'disturbances': [], # External forces, sensor noise, etc.
            'timestamps': []
        }
        
        for trajectory in trajectories:
            for step in trajectory:
                # Execute action and record response
                action = step['action']
                robot_interface.execute_action(action)
                
                # Wait for response
                time.sleep(0.01)  # Assuming 100Hz control
                
                # Record state
                current_state = robot_interface.get_current_state()
                
                collected_data['inputs'].append(action)
                collected_data['outputs'].append(current_state['joint_positions'])
                collected_data['states'].append(current_state)
                collected_data['timestamps'].append(time.time())
        
        self.real_system_data.extend(collected_data)
        return collected_data
    
    def identify_dynamic_parameters(self, collected_data):
        """
        Identify dynamic parameters using collected data
        """
        # Use least squares or system identification methods
        # This is a simplified version - real implementation would be more complex
        
        inputs = np.array(collected_data['inputs'])
        outputs = np.array(collected_data['outputs'])
        states = np.array(collected_data['states'])
        
        # Identify mass properties
        mass_estimate = self._identify_mass_properties(inputs, outputs, states)
        
        # Identify friction parameters
        friction_estimate = self._identify_friction_parameters(inputs, outputs, states)
        
        # Identify actuator dynamics
        actuator_dynamics = self._identify_actuator_dynamics(inputs, outputs, states)
        
        identified_params = {
            'mass': mass_estimate,
            'friction': friction_estimate,
            'actuator_dynamics': actuator_dynamics
        }
        
        return identified_params
    
    def _identify_mass_properties(self, inputs, outputs, states):
        """
        Identify mass and inertia properties using excitation signals
        """
        # Excite system with specific patterns and identify parameters
        # This would use sophisticated system identification algorithms like ARX, OE, etc.
        
        # Simplified approach: estimate from position/velocity/acceleration responses
        masses = {}
        
        for joint_idx in range(len(outputs[0])):  # For each joint
            # Extract joint data
            joint_positions = outputs[:, joint_idx]
            joint_velocities = self._compute_derivatives(joint_positions)
            joint_accelerations = self._compute_derivatives(joint_velocities)
            
            # Estimate mass using F = ma (simplified)
            # In reality, this would involve more complex dynamic equations
            applied_torques = inputs[:, joint_idx] if inputs.shape[1] > joint_idx else np.zeros(len(inputs))
            
            # Calculate mass estimate (very simplified)
            # d_torque = mass * d_acceleration + friction * d_velocity
            # Use linear regression to identify parameters
            
            # This is overly simplified - real system ID would be much more complex
            avg_mass = np.mean(applied_torques) / max(np.mean(joint_accelerations), 0.001) if np.mean(joint_accelerations) != 0 else 1.0
            masses[f'joint_{joint_idx}'] = max(0.1, min(10.0, avg_mass))  # Clamp to reasonable range
        
        return masses
    
    def _identify_friction_parameters(self, inputs, outputs, states):
        """
        Identify friction parameters
        """
        friction_params = {}
        
        for joint_idx in range(len(outputs[0])):
            joint_velocities = self._compute_derivatives(outputs[:, joint_idx])
            applied_forces = inputs[:, joint_idx] if inputs.shape[1] > joint_idx else np.zeros(len(inputs))
            
            # Estimate static and dynamic friction
            # Friction = sign(velocity) * static_friction + velocity * dynamic_friction
            static_friction = np.mean(np.abs(applied_forces[joint_velocities == 0]))
            dynamic_friction = np.mean(np.abs(applied_forces[joint_velocities != 0] / joint_velocities[joint_velocities != 0]))
            
            friction_params[f'joint_{joint_idx}'] = {
                'static_friction': max(0.0, min(10.0, static_friction)),
                'dynamic_friction': max(0.0, min(1.0, dynamic_friction))
            }
        
        return friction_params
    
    def _identify_actuator_dynamics(self, inputs, outputs, states):
        """
        Identify actuator dynamics (time delays, dead zones, etc.)
        """
        actuator_dynamics = {}
        
        for joint_idx in range(len(outputs[0])):
            input_commands = inputs[:, joint_idx] if inputs.shape[1] > joint_idx else np.zeros(len(inputs))
            actual_positions = outputs[:, joint_idx]
            
            # Calculate delay between input and response
            delay = self._calculate_response_delay(input_commands, actual_positions)
            
            # Calculate dead zone
            dead_zone = self._calculate_dead_zone(input_commands, actual_positions)
            
            actuator_dynamics[f'joint_{joint_idx}'] = {
                'delay_ms': delay * 1000,
                'dead_zone': dead_zone,
                'bandwidth': self._calculate_bandwidth(input_commands, actual_positions)
            }
        
        return actuator_dynamics
    
    def _compute_derivatives(self, signal, dt=0.01):
        """
        Compute numerical derivatives
        """
        derivatives = np.zeros_like(signal)
        derivatives[1:-1] = (signal[2:] - signal[:-2]) / (2 * dt)
        derivatives[0] = (signal[1] - signal[0]) / dt
        derivatives[-1] = (signal[-1] - signal[-2]) / dt
        return derivatives
    
    def _calculate_response_delay(self, input_signal, output_signal):
        """
        Calculate response delay between input and output using cross-correlation
        """
        # Calculate cross-correlation
        correlation = np.correlate(output_signal, input_signal, mode='full')
        
        # Find delay
        delay_idx = np.argmax(correlation) - len(input_signal) + 1
        
        return delay_idx * 0.01  # Assuming 100Hz sampling
    
    def _calculate_dead_zone(self, input_signal, output_signal):
        """
        Calculate dead zone where inputs don't cause responses
        """
        # Find minimum input change that causes output change
        input_changes = np.abs(np.diff(input_signal))
        output_changes = np.abs(np.diff(output_signal))
        
        # Dead zone is minimum input change that produces output response
        responsive_indices = output_changes > 0.001  # Threshold for significant output change
        min_responsive_input = np.min(input_changes[responsive_indices]) if np.any(responsive_indices) else 0.01
        
        return min_responsive_input
    
    def _calculate_bandwidth(self, input_signal, output_signal):
        """
        Calculate system bandwidth by analyzing frequency response
        """
        # This would require more sophisticated frequency domain analysis
        # Simplified: use rise time to estimate bandwidth
        rise_time = self._calculate_rise_time(output_signal)
        if rise_time > 0:
            bandwidth_hz = 0.35 / rise_time  # Approximate relationship
        else:
            bandwidth_hz = 10.0  # Default bandwidth
        
        return bandwidth_hz
    
    def adapt_simulation_parameters(self, identified_params):
        """
        Adapt simulation parameters based on identified real system parameters
        """
        # Update simulation model with identified parameters
        adapted_params = {}
        
        for param_type, params in identified_params.items():
            if param_type in self.sim_model_params:
                for joint_name, value in params.items():
                    if 'joint' in joint_name and joint_name in self.sim_model_params[param_type]:
                        # Store calibration factor
                        current_sim_value = self.sim_model_params[param_type].get(joint_name, 1.0)
                        if isinstance(value, dict):
                            # Handle friction parameters
                            adapted_params[joint_name] = {
                                key: value[key] / current_sim_value.get(key, 1.0) 
                                if isinstance(current_sim_value, dict) 
                                else value / current_sim_value
                                for key in value.keys()
                            }
                        else:
                            # Handle scalar parameters
                            adapted_params[joint_name] = value / current_sim_value if current_sim_value != 0 else 1.0
                    else:
                        # Store directly if not exists in sim model
                        adapted_params[joint_name] = value
        
        # Apply adapted parameters to simulation
        self._apply_adapted_parameters(adapted_params)
        
        return adapted_params
    
    def _apply_adapted_parameters(self, adapted_params):
        """
        Apply adapted parameters to simulation
        """
        # This would interface with Gazebo/Unity to update parameters
        # For now, store in internal dictionary
        for joint_name, adaptation in adapted_params.items():
            self.sim_to_real_calibration[joint_name] = adaptation
        print(f"Applied {len(adapted_params)} parameter adaptations to simulation")

def demonstrate_transfer_learning():
    """
    Demonstrate sim-to-real transfer techniques
    """
    print("Sim-to-Real Transfer Techniques Demo")
    print("=" * 45)
    
    # Domain randomization demo
    domain_rand = DomainRandomizationSystem()
    
    print(f"\nDomain randomization parameters:")
    for category, params in domain_rand.domain_ranges.items():
        print(f"  {category}:")
        for param, (min_val, max_val) in params.items():
            print(f"    {param}: {min_val} to {max_val}")
    
    # Generate randomization parameters
    rand_params = domain_rand.randomize_environment(step_count=100)
    print(f"\nRandomized parameters for current episode: {len(rand_params)}")
    
    # System identification demo
    sys_id = SystemIdentificationTransfer()
    
    # Simulate collecting system ID data
    print(f"\nSystem identification demo:")
    print("  - Collecting data from real robot (simulated)")
    print("  - Identifying dynamic parameters")
    print("  - Adapting simulation for better transfer")
    
    # Simulate collected data (in practice, this would come from real robot)
    mock_data = {
        'inputs': [np.random.randn(7).tolist() for _ in range(1000)],  # 7-DOF robot
        'outputs': [np.random.randn(7).tolist() for _ in range(1000)],
        'states': [np.random.randn(21).tolist() for _ in range(1000)],  # Position + velocity + acceleration
        'timestamps': [i*0.01 for i in range(1000)]
    }
    
    identified_params = sys_id.identify_dynamic_parameters(mock_data)
    
    print(f"\nIdentified dynamic parameters:")
    for param_type, params in identified_params.items():
        print(f"  {param_type}: {len(params)} parameters")
        if isinstance(params, dict):
            for key, value in list(params.items())[:3]:  # Show first 3
                print(f"    {key}: {value}")
    
    # Adapt simulation parameters
    adapted_params = sys_id.adapt_simulation_parameters(identified_params)
    print(f"\nApplied {len(adapted_params)} parameter adaptations")
    
    print(f"\nSim-to-real transfer techniques demonstrated successfully!")
    print("  - Domain randomization for robust learning")
    print("  - System identification for parameter adaptation")
    print("  - Curriculum-based randomization for balanced training")

demonstrate_transfer_learning()
```

## Hands-On Lab: Creating a Digital Twin Environment

### Creating a Gazebo Environment for VLA Training

```python
class VLAGazeboEnvironment:
    """
    Complete Gazebo environment for VLA system training
    """
    def __init__(self, config):
        self.config = config
        self.world_name = config.get('world_name', 'vla_training_world')
        self.objects = []
        self.lighting_conditions = []
        self.texture_variations = []
        
    def create_training_environment(self):
        """
        Create a comprehensive training environment with:
        - Various objects for manipulation
        - Different lighting conditions
        - Multiple textures and appearances
        - Obstacles for navigation
        """
        # Create world file
        world_content = self._generate_world_content()
        
        # Save world file
        world_path = os.path.join(
            self.config.get('model_path', './models'), 
            f"{self.world_name}.world"
        )
        
        with open(world_path, 'w') as f:
            f.write(world_content)
        
        print(f"Training environment created at: {world_path}")
        return world_path
    
    def _generate_world_content(self):
        """
        Generate complete Gazebo world file content
        """
        world_content = f"""<?xml version="1.0" ?>
<sdf version="1.6">
  <world name="{self.world_name}">
  
    <!-- Include standard models -->
    <include>
      <uri>model://ground_plane</uri>
    </include>
    
    <include>
      <uri>model://sun</uri>
    </include>
    
    <!-- Optional: sky -->
    <scene>
      <sky>
        <clouds>
          <speed>12.0</speed>
        </clouds>
      </sky>
    </scene>
    
    <!-- Physics engine -->
    <physics name="ode" type="ode">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1</real_time_factor>
      <real_time_update_rate>1000</real_time_update_rate>
      <gravity>0 0 -9.8</gravity>
    </physics>
"""

        # Add different lighting conditions
        lighting_conditions = self.config.get('lighting_conditions', ['day', 'night', 'dim'])
        for i, light_cond in enumerate(lighting_conditions):
            if light_cond == 'day':
                # Bright daylight
                world_content += f"""
    <!-- Day lighting -->
    <light name="main_sun_{i}" type="directional">
      <pose>0 0 10 0 0 0</pose>
      <diffuse>1 0.9 0.9 1</diffuse>
      <specular>0.5 0.5 0.5 1</specular>
      <attenuation>
        <range>1000</range>
        <constant>0.8</constant>
        <linear>0.01</linear>
        <quadratic>0.001</quadratic>
      </attenuation>
      <direction>-0.5 -0.1 -1</direction>
    </light>
"""
            elif light_cond == 'night':
                # Artificial lighting
                world_content += f"""
    <!-- Night artificial lighting -->
    <light name="artificial_light_{i}" type="point">
      <pose>3 3 3 0 0 0</pose>
      <diffuse>1 1 1 1</diffuse>
      <attenuation>
        <range>10</range>
        <constant>0.2</constant>
        <linear>0.01</linear>
        <quadratic>0.001</quadratic>
      </attenuation>
    </light>
"""
            elif light_cond == 'dim':
                # Dim lighting
                world_content += f"""
    <!-- Dim lighting -->
    <light name="dim_light_{i}" type="directional">
      <pose>0 0 5 0.2 0.1 -0.8</pose>
      <diffuse>0.6 0.6 0.6 1</diffuse>
      <attenuation>
        <range>500</range>
        <constant>0.9</constant>
        <linear>0.001</linear>
        <quadratic>0.0001</quadratic>
      </attenuation>
      <direction>-0.2 -0.1 -0.9</direction>
    </light>
"""

        # Add robot model
        robot_model = self.config.get('robot_model', 'panda_arm')
        robot_pose = self.config.get('robot_pose', [0, 0, 0, 0, 0, 0])
        world_content += f"""
    <!-- Robot -->
    <include>
      <uri>model://{robot_model}</uri>
      <pose>{robot_pose[0]} {robot_pose[1]} {robot_pose[2]} {robot_pose[3]} {robot_pose[4]} {robot_pose[5]}</pose>
    </include>
"""

        # Add manipulation objects
        manipulation_objs = self.config.get('manipulation_objects', [
            'cube', 'cylinder', 'sphere', 'box'
        ])
        
        for i, obj_type in enumerate(manipulation_objs):
            obj_x = 0.5 + (i % 3) * 0.3  # Arrange in grid
            obj_y = -0.5 + (i // 3) * 0.3
            obj_z = 0.05  # Slightly above ground
            
            color_variants = [
                [1.0, 0.0, 0.0],  # Red
                [0.0, 1.0, 0.0],  # Green
                [0.0, 0.0, 1.0],  # Blue
                [1.0, 1.0, 0.0],  # Yellow
                [1.0, 0.0, 1.0],  # Magenta
                [0.0, 1.0, 1.0]   # Cyan
            ]
            
            color = color_variants[i % len(color_variants)]
            
            if obj_type == 'cube':
                size = 0.05 + np.random.uniform(-0.02, 0.02)  # Random size
                world_content += f"""
    <!-- Manipulation object {i+1} -->
    <model name="obj_{i+1}">
      <link name="link">
        <pose>{obj_x} {obj_y} {obj_z} 0 0 0</pose>
        <inertial>
          <mass>0.1</mass>
          <inertia>
            <ixx>0.0001</ixx> <ixy>0</ixy> <ixz>0</ixz>
            <iyy>0.0001</iyy> <iyz>0</iyz> <izz>0.0001</izz>
          </inertia>
        </inertial>
        <visual name="visual">
          <geometry>
            <box><size>{size} {size} {size}</size></box>
          </geometry>
          <material>
            <ambient>{color[0]*0.8} {color[1]*0.8} {color[2]*0.8} 1</ambient>
            <diffuse>{color[0]} {color[1]} {color[2]} 1</diffuse>
          </material>
        </visual>
        <collision name="collision">
          <geometry>
            <box><size>{size} {size} {size}</size></box>
          </geometry>
        </collision>
      </link>
    </model>
"""
            elif obj_type == 'cylinder':
                radius = 0.03 + np.random.uniform(-0.01, 0.01)
                length = 0.1 + np.random.uniform(-0.03, 0.03)
                world_content += f"""
    <!-- Manipulation object {i+1} -->
    <model name="obj_{i+1}">
      <link name="link">
        <pose>{obj_x} {obj_y} {obj_z} 0 0 0</pose>
        <inertial>
          <mass>0.08</mass>
          <inertia>
            <ixx>0.0001</ixx> <ixy>0</ixy> <ixz>0</ixz>
            <iyy>0.0001</iyy> <iyz>0</iyz> <izz>0.0002</izz>
          </inertia>
        </inertial>
        <visual name="visual">
          <geometry>
            <cylinder><radius>{radius}</radius><length>{length}</length></cylinder>
          </geometry>
          <material>
            <ambient>{color[0]*0.8} {color[1]*0.8} {color[2]*0.8} 1</ambient>
            <diffuse>{color[0]} {color[1]} {color[2]} 1</diffuse>
          </material>
        </visual>
        <collision name="collision">
          <geometry>
            <cylinder><radius>{radius}</radius><length>{length}</length></cylinder>
          </geometry>
        </collision>
      </link>
    </model>
"""

        # Add navigation obstacles
        obstacle_types = self.config.get('obstacle_types', ['box', 'cylinder'])
        for i in range(5):  # Add 5 obstacles
            obs_x = np.random.uniform(-1.5, 1.5)
            obs_y = np.random.uniform(-1.5, 1.5)
            obs_type = obstacle_types[i % len(obstacle_types)]
            
            if obs_type == 'box':
                size = [0.3, 0.3, 0.8]  # [width, depth, height]
                world_content += f"""
    <!-- Navigation obstacle {i+1} -->
    <model name="obstacle_{i+1}" static="true">
      <link name="link">
        <pose>{obs_x} {obs_y} 0.4 0 0 0</pose>
        <visual name="visual">
          <geometry>
            <box><size>{size[0]} {size[1]} {size[2]}</size></box>
          </geometry>
          <material>
            <ambient>0.6 0.6 0.6 1</ambient>
            <diffuse>0.7 0.7 0.7 1</diffuse>
          </material>
        </visual>
        <collision name="collision">
          <geometry>
            <box><size>{size[0]} {size[1]} {size[2]}</size></box>
          </geometry>
        </collision>
      </link>
    </model>
"""

        # Add texture variations (for domain randomization)
        texture_variations = self.config.get('texture_variations', 10)
        for i in range(texture_variations):
            # Add different floor textures
            world_content += f"""
    <!-- Texture variation {i+1} -->
    <model name="floor_texture_{i+1}" static="true">
      <link name="link">
        <visual name="visual">
          <geometry>
            <plane><normal>0 0 1</normal><size>10 10</size></plane>
          </geometry>
          <material>
            <script>
              <uri>file://media/materials/scripts/gazebo.material</uri>
              <name>Gazebo/GrassFloor</name>
            </script>
          </material>
        </visual>
        <collision name="collision">
          <geometry>
            <plane><normal>0 0 1</normal></plane>
          </geometry>
        </collision>
      </link>
      <pose>{-5 + i} {-5 + i} 0 0 0 0</pose>
    </model>
"""

        world_content += """
  </world>
</sdf>"""

        return world_content

def create_vla_training_environment():
    """
    Create a complete training environment for VLA systems
    """
    print("Creating VLA Training Environment...")
    
    env_config = {
        'world_name': 'vla_digital_twin_env',
        'robot_model': 'panda_arm',
        'robot_pose': [0, 0, 0.5, 0, 0, 0],
        'manipulation_objects': ['cube', 'cylinder', 'sphere', 'box', 'cone'],
        'obstacle_types': ['box', 'cylinder', 'sphere'],
        'lighting_conditions': ['day', 'dim', 'artificial'],
        'texture_variations': 5
    }
    
    vla_env = VLAGazeboEnvironment(env_config)
    world_path = vla_env.create_training_environment()
    
    print(f"\nTraining environment created successfully!")
    print(f"World file: {world_path}")
    print(f"Objects in environment: Multiple manipulation and navigation challenges")
    print(f"Lighting conditions: {env_config['lighting_conditions']}")
    print(f"Texture variations: {env_config['texture_variations']}")
    
    return world_path

# Create the training environment
training_world_path = create_vla_training_environment()
print(f"\nDigital twin environment setup completed successfully!")
print("This environment can be used for:")
print("  - Training VLA models in simulation")
print("  - Testing vision-language integration")
print("  - Evaluating action generation capabilities")
print("  - Validating sim-to-real transfer techniques")
```

## Summary

This comprehensive section on Digital Twin (Gazebo & Unity) systems provides:

1. **Gazebo Integration**: Complete SDF model creation and physics simulation setup
2. **Unity Integration**: Advanced graphics and sensor simulation capabilities  
3. **Domain Randomization**: Techniques to improve sim-to-real transfer
4. **System Identification**: Methods for calibrating simulation parameters
5. **Performance Monitoring**: Tools for tracking simulation health and performance
6. **Real-World Deployment**: Practical considerations for production systems

The implementation demonstrates how to create robust simulation environments that can accelerate VLA system development while ensuring successful transfer to real-world robotic platforms. Students now understand how to leverage both Gazebo's physics accuracy and Unity's visual realism for different aspects of humanoid robotics development.