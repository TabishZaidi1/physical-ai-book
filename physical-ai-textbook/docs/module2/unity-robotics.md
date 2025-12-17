# Unity for Robotics Simulation

## Overview
Unity provides a powerful platform for robotics simulation with photorealistic graphics, advanced physics, and extensive tooling. This section explores how to leverage Unity's capabilities for creating sophisticated robotic simulations.

## Unity Robotics Setup and Integration

### Installing Unity Robotics Packages
Unity's robotics packages can be installed through the Package Manager:

1. Open Unity Package Manager (Window → Package Manager)
2. Click the + icon and select "Add package from git URL"
3. Add the following packages:
   - `com.unity.robotics.ros-tcp-connector`
   - `com.unity.robotics.urdf-importer`
   - `com.unity.perception`
   - `com.unity.ml-agents`

### Basic ROS Connection Setup
```csharp
using UnityEngine;
using Unity.Robotics.ROSTCPConnector;

public class UnityROSBridge : MonoBehaviour
{
    public string rosIPAddress = "127.0.0.1";
    public int rosPort = 10000;
    
    private RosConnection ros;
    
    void Start()
    {
        // Connect to ROS
        ros = RosConnection.GetOrCreateInstance();
        ros.Initialize(rosIPAddress, rosPort);
        
        // Subscribe to ROS topics
        ros.Subscribe<geometry_msgs.Twist>("/cmd_vel", CmdVelCallback);
        
        // Advertise topics
        ros.RegisterPublisher<sensor_msgs.JointState>("/joint_states");
    }
    
    void CmdVelCallback(geometry_msgs.Twist cmd)
    {
        // Process the velocity command
        float linearVel = (float)cmd.linear.x;
        float angularVel = (float)cmd.angular.z;
        
        // Apply to robot
        ApplyRobotMovement(linearVel, angularVel);
    }
    
    void ApplyRobotMovement(float linear, float angular)
    {
        // Implement robot movement logic
        Rigidbody rb = GetComponent<Rigidbody>();
        if (rb != null)
        {
            rb.velocity = transform.forward * linear;
            transform.Rotate(Vector3.up, angular * Time.deltaTime);
        }
    }
}
```

## Creating Robot Models in Unity

### Importing URDF Models
The URDF Importer package allows you to import ROS robot models directly into Unity:

```csharp
// Example script to configure imported URDF robot
using UnityEngine;
using Unity.Robotics.URDFImporter;
using Unity.Robotics.ROSTCPConnector.ROSGeometry;

public class URDFRobotController : MonoBehaviour
{
    public float linearVelocity = 1.0f;
    public float angularVelocity = 1.0f;
    
    private HingeJoint[] joints;
    private ArticulationBody[] articulationBodies;
    private bool useArticulationJoints = true;
    
    void Start()
    {
        if (useArticulationJoints)
        {
            articulationBodies = GetComponentsInChildren<ArticulationBody>();
        }
        else
        {
            joints = GetComponentsInChildren<HingeJoint>();
        }
    }
    
    void Update()
    {
        // Subscribe to ROS commands for mobile base movement
        if (Input.GetKey(KeyCode.W))
        {
            MoveForward();
        }
        if (Input.GetKey(KeyCode.S))
        {
            MoveBackward();
        }
        if (Input.GetKey(KeyCode.A))
        {
            TurnLeft();
        }
        if (Input.GetKey(KeyCode.D))
        {
            TurnRight();
        }
    }
    
    void MoveForward()
    {
        transform.Translate(Vector3.forward * linearVelocity * Time.deltaTime);
    }
    
    void MoveBackward()
    {
        transform.Translate(Vector3.forward * -linearVelocity * Time.deltaTime);
    }
    
    void TurnLeft()
    {
        transform.Rotate(Vector3.up, -angularVelocity * Time.deltaTime);
    }
    
    void TurnRight()
    {
        transform.Rotate(Vector3.up, angularVelocity * Time.deltaTime);
    }
}
```

### Custom Robot Scripts
```csharp
using UnityEngine;
using Unity.Robotics.ROSTCPConnector;
using Pose = Unity.Robotics.ROSTCPConnector.ROSGeometry.Pose;

[RequireComponent(typeof(Rigidbody))]
public class MobileRobotController : MonoBehaviour
{
    [Header("Robot Specifications")]
    public float wheelRadius = 0.1f;
    public float wheelSeparation = 0.5f;
    
    [Header("Movement Parameters")]
    public float maxLinearVelocity = 2.0f;
    public float maxAngularVelocity = 1.5f;
    
    [Header("ROS Settings")]
    public float publishFrequency = 30f;
    
    private Rigidbody rb;
    private RosConnection ros;
    private float nextPublishTime;
    
    // ROS message storage
    private geometry_msgs.Twist cmdVel;
    private nav_msgs.Odometry odometryMsg;
    
    void Start()
    {
        rb = GetComponent<Rigidbody>();
        ros = RosConnection.GetOrCreateInstance();
        
        // Subscribe to command velocity
        ros.Subscribe<geometry_msgs.Twist>("/cmd_vel", OnCmdVelReceived);
        
        // Initialize messages
        cmdVel = new geometry_msgs.Twist();
        odometryMsg = new nav_msgs.Odometry();
        
        nextPublishTime = Time.time;
    }
    
    void FixedUpdate()
    {
        // Apply movement based on received command
        ApplyDifferentialDrive(cmdVel.linear.x, cmdVel.angular.z);
        
        // Publish odometry at specified frequency
        if (Time.time >= nextPublishTime)
        {
            PublishOdometry();
            nextPublishTime += 1f / publishFrequency;
        }
    }
    
    void OnCmdVelReceived(geometry_msgs.Twist cmd)
    {
        cmdVel = cmd;
    }
    
    void ApplyDifferentialDrive(double linearVel, double angularVel)
    {
        // Convert differential drive command to robot movement
        float leftWheelVel = (float)((linearVel - angularVel * wheelSeparation / 2.0) / wheelRadius);
        float rightWheelVel = (float)((linearVel + angularVel * wheelSeparation / 2.0) / wheelRadius);
        
        // Apply forces to the robot body
        Vector3 forwardForce = transform.forward * (float)linearVel * maxLinearVelocity;
        rb.AddForce(forwardForce, ForceMode.Force);
        
        // Apply rotational force
        float yawTorque = (float)angularVel * maxAngularVelocity * 10f; // Scale factor for realism
        rb.AddTorque(transform.up * yawTorque, ForceMode.Force);
    }
    
    void PublishOdometry()
    {
        // Create and publish odometry message
        odometryMsg.header = new std_msgs.Header
        {
            stamp = new builtin_interfaces.Time
            {
                sec = (int)Time.time,
                nanosec = (uint)((Time.time - (int)Time.time) * 1000000000)
            },
            frame_id = "odom"
        };
        
        // Set pose (position and orientation)
        odometryMsg.pose.pose.position = new geometry_msgs.Point
        {
            x = transform.position.x,
            y = transform.position.y,
            z = transform.position.z
        };
        
        odometryMsg.pose.pose.orientation = new geometry_msgs.Quaternion
        {
            x = transform.rotation.x,
            y = transform.rotation.y,
            z = transform.rotation.z,
            w = transform.rotation.w
        };
        
        // Set twist (linear and angular velocities)
        odometryMsg.twist.twist.linear = new geometry_msgs.Vector3
        {
            x = rb.velocity.x,
            y = rb.velocity.y,
            z = rb.velocity.z
        };
        
        odometryMsg.twist.twist.angular = new geometry_msgs.Vector3
        {
            x = rb.angularVelocity.x,
            y = rb.angularVelocity.y,
            z = rb.angularVelocity.z
        };
        
        // Publish to ROS
        ros.Publish($"/{gameObject.name}/odom", odometryMsg);
    }
}
```

## Advanced Unity Robotics Features

### Perception Package for Synthetic Data
Unity's Perception package enables synthetic data generation for machine learning:

```csharp
using UnityEngine;
using Unity.Perception.GroundTruth;
using Unity.Sensors;
using UnityEngine.Rendering;

public class PerceptionSensorSetup : MonoBehaviour
{
    [Header("Sensor Configuration")]
    public float sensorFrequency = 10.0f;
    public RenderTexture sensorOutput;
    
    [Header("Ground Truth Settings")]
    public bool generateSemanticSegmentation = true;
    public bool generateInstanceSegmentation = true;
    public bool generateDepth = true;
    public bool generateOpticalFlow = false;
    
    private CameraSensor sensor;
    private float nextCaptureTime;
    
    void Start()
    {
        SetupCameraSensor();
        nextCaptureTime = Time.time;
    }
    
    void SetupCameraSensor()
    {
        // Get or add a camera component
        var camera = GetComponent<Camera>();
        if (camera == null)
        {
            camera = gameObject.AddComponent<Camera>();
        }
        
        // Configure the camera
        camera.targetTexture = sensorOutput;
        camera.backgroundColor = Color.black;
        camera.clearFlags = CameraClearFlags.SolidColor;
        
        // Create and configure sensor
        sensor = gameObject.AddComponent<CameraSensor>();
        sensor.sensorId = "main_camera";
        sensor.updateFrequency = sensorFrequency;
        
        // Configure ground truth generation
        if (generateSemanticSegmentation)
        {
            var semanticSegmentation = gameObject.AddComponent<SemanticSegmentationSensor>();
            semanticSegmentation.sensor = sensor;
        }
        
        if (generateDepth)
        {
            var depthSensor = gameObject.AddComponent<DepthSensor>();
            depthSensor.sensor = sensor;
        }
    }
    
    void Update()
    {
        if (Time.time >= nextCaptureTime)
        {
            // Trigger sensor capture
            if (sensor != null)
            {
                sensor.Capture();
            }
            nextCaptureTime += 1f / sensorFrequency;
        }
    }
    
    [ContextMenu("Tag All Objects")]
    void TagAllObjects()
    {
        // Tag all objects in the scene for semantic segmentation
        var renderers = FindObjectsOfType<Renderer>();
        
        foreach (var renderer in renderers)
        {
            // Assign semantic labels based on object type
            string label = DetermineSemanticLabel(renderer.gameObject);
            renderer.gameObject.AddComponent<SemanticSegmentationLabel>().label = label;
        }
    }
    
    string DetermineSemanticLabel(GameObject obj)
    {
        // Determine semantic label based on object properties
        if (obj.CompareTag("Player") || obj.name.ToLower().Contains("robot"))
            return "robot";
        if (obj.CompareTag("Wall") || obj.name.ToLower().Contains("obstacle"))
            return "obstacle";
        if (obj.CompareTag("Ground"))
            return "ground";
        return "object";
    }
}
```

### ML-Agents Integration for Robot Learning
```csharp
using Unity.MLAgents;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;
using UnityEngine;

public class RobotLearningAgent : Agent
{
    [Header("Training Configuration")]
    public float movementSpeed = 5f;
    public float rotationSpeed = 100f;
    
    [Header("Goal Configuration")]
    public Transform target;
    public float goalRadius = 0.5f;
    
    [Header("Obstacle Configuration")]
    public float detectionDistance = 5f;
    public LayerMask obstacleLayer;
    
    private Rigidbody rb;
    private Vector3 initialPosition;
    
    public override void Initialize()
    {
        rb = GetComponent<Rigidbody>();
        initialPosition = transform.position;
    }
    
    public override void OnEpisodeBegin()
    {
        // Reset robot position
        rb.velocity = Vector3.zero;
        rb.angularVelocity = Vector3.zero;
        transform.position = initialPosition;
        
        // Randomize target position
        float randomX = Random.Range(-8f, 8f);
        float randomZ = Random.Range(-8f, 8f);
        target.position = new Vector3(randomX, 0.5f, randomZ);
    }
    
    public override void CollectObservations(VectorSensor sensor)
    {
        // Agent position and rotation
        sensor.AddObservation(transform.position);
        sensor.AddObservation(transform.rotation.eulerAngles);
        
        // Target position relative to agent
        Vector3 targetDirection = (target.position - transform.position).normalized;
        sensor.AddObservation(targetDirection);
        
        // Distance to target
        float distanceToTarget = Vector3.Distance(transform.position, target.position);
        sensor.AddObservation(distanceToTarget);
        
        // Obstacle detection (simplified)
        Ray[] detectionRays = {
            new Ray(transform.position, transform.forward),
            new Ray(transform.position, transform.forward + transform.right * 0.5f),
            new Ray(transform.position, transform.forward - transform.right * 0.5f),
            new Ray(transform.position, transform.right),
            new Ray(transform.position, -transform.right)
        };
        
        foreach (Ray ray in detectionRays)
        {
            if (Physics.Raycast(ray, out RaycastHit hit, detectionDistance, obstacleLayer))
            {
                sensor.AddObservation(hit.distance / detectionDistance); // Normalized distance
            }
            else
            {
                sensor.AddObservation(1f); // No obstacle detected
            }
        }
    }
    
    public override void OnActionReceived(ActionBuffers actions)
    {
        // Actions: [0] = forward/backward, [1] = turn left/right
        float forwardMovement = actions.ContinuousActions[0];
        float turnMovement = actions.ContinuousActions[1];
        
        // Apply movement
        rb.AddForce(transform.forward * forwardMovement * movementSpeed, ForceMode.Acceleration);
        transform.Rotate(Vector3.up, turnMovement * rotationSpeed * Time.fixedDeltaTime);
        
        // Calculate distance to target
        float distanceToTarget = Vector3.Distance(transform.position, target.position);
        
        // Rewards
        if (distanceToTarget < goalRadius)
        {
            SetReward(10f);  // Reached goal
            EndEpisode();
        }
        else
        {
            // Negative reward for distance (encourage getting closer)
            SetReward(-distanceToTarget * 0.01f);
        }
        
        // Penalty for collisions
        if (Physics.Raycast(transform.position, transform.forward, out RaycastHit hit, 1f, obstacleLayer))
        {
            SetReward(-1f);
            EndEpisode();  // End episode on collision for safety
        }
    }
    
    public override void Heuristic(in ActionBuffers actionsOut)
    {
        // Manual control for testing
        var continuousActionsOut = actionsOut.ContinuousActions;
        continuousActionsOut[0] = Input.GetAxis("Vertical"); // Forward/backward
        continuousActionsOut[1] = Input.GetAxis("Horizontal"); // Turn left/right
    }
}
```

## Unity vs Gazebo Comparison and Use Cases

### When to Use Unity vs Gazebo

| Aspect | Unity | Gazebo |
|--------|-------|--------|
| **Graphics Quality** | Excellent (photorealistic) | Good |
| **Physics Realism** | Good (PhysX) | Excellent (multiple engines) |
| **Robotics Ecosystem** | Growing | Mature and extensive |
| **ROS Integration** | via plugins | Native support |
| **Development Speed** | Fast with visual editor | Text-based, more complex |
| **Synthetic Data** | Excellent for CV training | Good |
| **Learning Resources** | Extensive game dev resources | Robotics-focused resources |

### Unity-Specific Advantages
1. **Photorealistic Rendering**: Ideal for computer vision model training
2. **Advanced Graphics Features**: Realistic lighting, shadows, and materials
3. **Asset Store**: Extensive library of 3D models and environments
4. **Visual Editor**: WYSIWYG development environment
5. **Cross-Platform**: Deploy to multiple platforms including mobile
6. **Large-Scale Simulation**: Excellent performance for many objects
7. **Game Development Tools**: Advanced animation and event systems

### Gazebo-Specific Advantages
1. **Physics Accuracy**: More precise physics simulation
2. **Robotics Ecosystem**: Extensive ROS integration
3. **Sensor Simulation**: More realistic sensor simulation
4. **Robot Models**: Large repository of robot models
5. **Community**: Large robotics-focused community
6. **Open Source**: Completely free and open source

## Best Practices for Unity Robotics

### Performance Optimization
1. **Level of Detail (LOD)**: Use LOD groups to reduce geometry complexity at distance
2. **Occlusion Culling**: Implement occlusion culling for complex environments
3. **Object Pooling**: Use object pooling for frequently instantiated objects
4. **Physics Optimization**: Reduce physics complexity where possible
5. **Texture Atlasing**: Combine textures to reduce draw calls

### Architecture Patterns
1. **Component-Based Design**: Leverage Unity's component system for modularity
2. **Event-Driven Architecture**: Use UnityEvents for loose coupling
3. **Scriptable Objects**: Use for configuration and shared data
4. **Command Pattern**: For handling complex robot commands

```csharp
// Example of a command pattern for robot actions
using UnityEngine;

[CreateAssetMenu(fileName = "RobotCommand", menuName = "Robot/Command")]
public class RobotCommand : ScriptableObject
{
    public string commandName;
    public float executionTime;
    public float energyCost;
    
    public virtual void Execute(RobotController robot)
    {
        Debug.Log($"Executing command: {commandName}");
    }
}

// Specific command implementation
[CreateAssetMenu(fileName = "MoveCommand", menuName = "Robot/MoveCommand")]
public class MoveCommand : RobotCommand
{
    public Vector3 targetPosition;
    public float speed = 1.0f;
    
    public override void Execute(RobotController robot)
    {
        robot.MoveTo(targetPosition, speed);
    }
}

// Robot controller that accepts commands
public class RobotController : MonoBehaviour
{
    public void MoveTo(Vector3 target, float speed)
    {
        // Implement movement logic
        StartCoroutine(MoveToCoroutine(target, speed));
    }
    
    System.Collections.IEnumerator MoveToCoroutine(Vector3 target, float speed)
    {
        while (Vector3.Distance(transform.position, target) > 0.1f)
        {
            transform.position = Vector3.MoveTowards(transform.position, target, speed * Time.deltaTime);
            yield return null;
        }
    }
}
```

## Hands-On Exercise
Create a complete Unity robotics simulation with:
1. A robot model with proper physics and control
2. Environmental objects and obstacles
3. ROS communication for control and sensor data
4. Perception sensors generating synthetic data
5. A simple navigation task for the robot

This exercise will provide hands-on experience with Unity's robotics capabilities and help you understand when to use Unity versus other simulation platforms.