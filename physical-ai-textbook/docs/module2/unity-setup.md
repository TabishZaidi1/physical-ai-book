# Unity Robotics Setup and Configuration

## Overview
This section provides a comprehensive guide to setting up Unity for robotics applications, including installation of necessary packages, configuration of ROS communication, and creation of robot models. Unity's powerful graphics and physics engines make it ideal for creating realistic simulations for robotics development.

## Installing Unity for Robotics

### Unity Hub and Unity Installation
1. Download and install Unity Hub from the Unity website
2. Install Unity 2021.3 LTS or later (recommended for robotics)
3. During installation, ensure you select:
   - **Linux Build Support** (if targeting Linux ROS systems)
   - **Visual Studio Tools for Unity** (for C# development)
   - **Android Build Support** (if targeting mobile robots)

### Essential Unity Packages for Robotics

#### 1. ROS TCP Connector
The ROS TCP Connector is essential for communication between Unity and ROS/ROS 2:

```bash
# Install via Package Manager:
# Window → Package Manager → + → Add package from git URL
# Add: https://github.com/Unity-Technologies/ROS-TCP-Connector.git#upm
```

#### 2. URDF Importer
The URDF Importer allows you to import ROS robot models directly into Unity:

```bash
# Install: https://github.com/Unity-Technologies/URDF-Importer.git#upm
```

#### 3. Perception Package
The Perception package enables synthetic data generation for AI training:

```bash
# Install: https://github.com/Unity-Technologies/com.unity.perception.git#upm
```

#### 4. ML-Agents
Unity's machine learning framework for training intelligent agents:

```bash
# Install: com.unity.ml-agents
```

### Alternative Installation Methods
```csharp
// Manual package installation in Packages/manifest.json:
{
  "dependencies": {
    "com.unity.robotics.ros-tcp-connector": "https://github.com/Unity-Technologies/ROS-TCP-Connector.git#upm",
    "com.unity.robotics.urdf-importer": "https://github.com/Unity-Technologies/URDF-Importer.git#upm",
    "com.unity.perception": "https://github.com/Unity-Technologies/com.unity.perception.git#upm",
    "com.unity.ml-agents": "2.3.0-exp.1"
  }
}
```

## Basic ROS Communication Setup

### Configuring ROS TCP Connection
```csharp
using UnityEngine;
using Unity.Robotics.ROSTCPConnector;

public class RobotROSConnection : MonoBehaviour
{
    [Header("ROS Connection Settings")]
    [Tooltip("IP address of ROS master")]
    public string rosIPAddress = "127.0.0.1";
    
    [Tooltip("Port number for ROS connection")]
    public int rosPort = 10000;
    
    [Header("Connection Status")]
    [SerializeField] private bool isConnected = false;
    
    private RosConnection ros;
    
    void Start()
    {
        // Ensure only one ROS connection exists
        ros = RosConnection.GetOrCreateInstance();
        ros.OnConnected += OnConnected;
        ros.OnDisconnected += OnDisconnected;
        
        // Initialize connection
        ConnectToRos();
    }
    
    public void ConnectToRos()
    {
        try
        {
            ros.Initialize(rosIPAddress, rosPort);
            Debug.Log($"Connecting to ROS at {rosIPAddress}:{rosPort}");
        }
        catch (System.Exception e)
        {
            Debug.LogError($"Failed to connect to ROS: {e.Message}");
        }
    }
    
    public void DisconnectFromRos()
    {
        if (ros != null)
        {
            ros.OnConnected -= OnConnected;
            ros.OnDisconnected -= OnDisconnected;
            ros.Disconnect();
        }
    }
    
    private void OnConnected()
    {
        isConnected = true;
        Debug.Log("Successfully connected to ROS!");
        
        // Subscribe to topics after connection
        SubscribeToTopics();
    }
    
    private void OnDisconnected()
    {
        isConnected = false;
        Debug.LogWarning("Disconnected from ROS");
    }
    
    private void SubscribeToTopics()
    {
        // Subscribe to velocity commands
        ros.Subscribe<geometry_msgs.Twist>("/cmd_vel", ProcessVelocityCommand);
        
        // Subscribe to other topics as needed
        ros.Subscribe<sensor_msgs.JointState>("/joint_states", ProcessJointStates);
    }
    
    private void ProcessVelocityCommand(geometry_msgs.Twist cmd)
    {
        // Handle velocity command
        float linearVel = (float)cmd.linear.x;
        float angularVel = (float)cmd.angular.z;
        
        Debug.Log($"Received velocity command: linear={linearVel}, angular={angularVel}");
        
        // Pass to robot controller
        var robotController = GetComponent<RobotController>();
        if (robotController != null)
        {
            robotController.SetVelocity(linearVel, angularVel);
        }
    }
    
    private void ProcessJointStates(sensor_msgs.JointState jointStates)
    {
        // Process joint state messages
        if (jointStates.name.Count > 0 && jointStates.position.Count > 0)
        {
            // Update robot joint positions
            UpdateRobotJoints(jointStates);
        }
    }
    
    private void UpdateRobotJoints(sensor_msgs.JointState jointStates)
    {
        // Implementation for updating robot joints
        // This would typically involve finding joint objects by name and setting their positions
    }
    
    void OnDestroy()
    {
        DisconnectFromRos();
    }
}
```

### Publisher Implementation
```csharp
using Unity.Robotics.ROSTCPConnector;
using System.Collections;
using UnityEngine;

public class RobotPublisher : MonoBehaviour
{
    private RosConnection ros;
    private MessageEncoder<sensor_msgs.JointState> jointStateMsgEncoder;
    private MessageEncoder<nav_msgs.Odometry> odometryMsgEncoder;
    
    [Header("Publishing Settings")]
    public float publishFrequency = 30.0f;
    private float nextPublishTime;
    
    void Start()
    {
        ros = RosConnection.GetOrCreateInstance();
        
        // Initialize message encoders
        jointStateMsgEncoder = new MessageEncoder<sensor_msgs.JointState>();
        odometryMsgEncoder = new MessageEncoder<nav_msgs.Odometry>();
        
        nextPublishTime = Time.time;
    }
    
    void Update()
    {
        if (Time.time >= nextPublishTime)
        {
            PublishRobotData();
            nextPublishTime += 1.0f / publishFrequency;
        }
    }
    
    private void PublishRobotData()
    {
        // Publish joint states
        PublishJointStates();
        
        // Publish odometry
        PublishOdometry();
        
        // Publish other sensor data
        PublishSensorData();
    }
    
    private void PublishJointStates()
    {
        var jointStateMsg = new sensor_msgs.JointState();
        jointStateMsg.header = new std_msgs.Header
        {
            stamp = new builtin_interfaces.Time
            {
                sec = (int)Time.time,
                nanosec = (uint)((Time.time - (int)Time.time) * 1e9)
            },
            frame_id = "base_link"
        };
        
        // Set joint names and positions
        jointStateMsg.name = new System.Collections.Generic.List<string> { "joint1", "joint2", "joint3" };
        jointStateMsg.position = new System.Collections.Generic.List<double> { 0.1, 0.2, 0.3 };
        
        ros.Publish("/joint_states", jointStateMsg);
    }
    
    private void PublishOdometry()
    {
        var odomMsg = new nav_msgs.Odometry();
        odomMsg.header = new std_msgs.Header
        {
            stamp = new builtin_interfaces.Time
            {
                sec = (int)Time.time,
                nanosec = (uint)((Time.time - (int)Time.time) * 1e9)
            },
            frame_id = "odom"
        };
        odomMsg.child_frame_id = "base_link";
        
        // Set position and orientation
        odomMsg.pose.pose.position = new geometry_msgs.Point
        {
            x = transform.position.x,
            y = transform.position.y,
            z = transform.position.z
        };
        
        odomMsg.pose.pose.orientation = new geometry_msgs.Quaternion
        {
            x = transform.rotation.x,
            y = transform.rotation.y,
            z = transform.rotation.z,
            w = transform.rotation.w
        };
        
        ros.Publish("/odom", odomMsg);
    }
    
    private void PublishSensorData()
    {
        // Publish other sensor data like IMU, camera, etc.
        // Implementation depends on specific sensors
    }
}
```

## Robot Model Creation in Unity

### Importing URDF Models
```csharp
using UnityEngine;
using Unity.Robotics.UrdfImporter;

public class RobotSetup : MonoBehaviour
{
    [Header("URDF Import Settings")]
    public string urdfPath = "Assets/Robots/my_robot.urdf";
    public bool useArticulationBodies = true;
    
    [Header("Robot Configuration")]
    public float wheelRadius = 0.1f;
    public float wheelSeparation = 0.5f;
    
    private GameObject robotModel;
    
    void Start()
    {
        if (!string.IsNullOrEmpty(urdfPath))
        {
            ImportUrdfModel();
        }
        else
        {
            // Create robot model programmatically if no URDF
            CreateBasicRobotModel();
        }
    }
    
    private void ImportUrdfModel()
    {
        try
        {
            // Import URDF using URDF Importer
            robotModel = UrdfRobotExtensions.InstantiateRobot(urdfPath);
            robotModel.transform.SetParent(transform);
            robotModel.transform.localPosition = Vector3.zero;
            
            Debug.Log($"Successfully imported URDF: {urdfPath}");
            
            ConfigureRobotJoints();
        }
        catch (System.Exception e)
        {
            Debug.LogError($"Failed to import URDF: {e.Message}");
            CreateBasicRobotModel(); // Fallback to basic model
        }
    }
    
    private void CreateBasicRobotModel()
    {
        // Create a simple differential drive robot
        CreateRobotChassis();
        CreateWheels();
        
        Debug.Log("Created basic robot model");
    }
    
    private void CreateRobotChassis()
    {
        GameObject chassis = GameObject.CreatePrimitive(PrimitiveType.Cube);
        chassis.name = "chassis";
        chassis.transform.SetParent(transform);
        chassis.transform.localScale = new Vector3(0.5f, 0.3f, 0.2f);
        chassis.transform.localPosition = Vector3.zero;
        
        // Add Rigidbody for physics
        Rigidbody rb = chassis.AddComponent<Rigidbody>();
        rb.mass = 5.0f;
        rb.inertiaTensor = new Vector3(0.1f, 0.1f, 0.2f);
        
        // Remove mesh collider and add box collider
        DestroyImmediate(chassis.GetComponent<BoxCollider>());
        chassis.AddComponent<BoxCollider>();
    }
    
    private void CreateWheels()
    {
        // Left wheel
        GameObject leftWheel = CreateWheel("left_wheel", new Vector3(0.1f, -0.15f, 0f));
        leftWheel.transform.Rotate(0, 0, 90);
        
        // Right wheel
        GameObject rightWheel = CreateWheel("right_wheel", new Vector3(0.1f, 0.15f, 0f));
        rightWheel.transform.Rotate(0, 0, 90);
    }
    
    private GameObject CreateWheel(string name, Vector3 position)
    {
        GameObject wheel = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
        wheel.name = name;
        wheel.transform.SetParent(transform);
        wheel.transform.localScale = new Vector3(wheelRadius, 0.05f, wheelRadius);
        wheel.transform.localPosition = position;
        
        // Add Rigidbody for the wheel
        Rigidbody rb = wheel.AddComponent<Rigidbody>();
        rb.mass = 0.5f;
        
        // Remove mesh collider and add proper collider
        DestroyImmediate(wheel.GetComponent<CapsuleCollider>());
        wheel.AddComponent<CylinderCollider>();
        
        return wheel;
    }
    
    private void ConfigureRobotJoints()
    {
        if (useArticulationBodies)
        {
            ConfigureArticulationJoints();
        }
        else
        {
            ConfigureHingeJoints();
        }
    }
    
    private void ConfigureArticulationJoints()
    {
        // Use ArticulationBody joints for more realistic physics
        ArticulationBody[] joints = GetComponentsInChildren<ArticulationBody>();
        
        foreach (ArticulationBody joint in joints)
        {
            // Configure joint limits and drive
            joint.linearXDrive = new ArticulationDrive { forceLimit = 100f };
            joint.linearYDrive = new ArticulationDrive { forceLimit = 100f };
            joint.linearZDrive = new ArticulationDrive { forceLimit = 100f };
            joint.slerpDrive = new ArticulationDrive { forceLimit = 100f };
        }
    }
    
    private void ConfigureHingeJoints()
    {
        // Use HingeJoint for simpler control
        HingeJoint[] joints = GetComponentsInChildren<HingeJoint>();
        
        foreach (HingeJoint joint in joints)
        {
            // Configure joint limits
            joint.useLimits = true;
            joint.limits = new JointLimits
            {
                min = -180f,
                max = 180f
            };
            
            // Configure motor
            joint.useMotor = true;
            joint.motor = new JointMotor
            {
                force = 10f,
                freeSpin = false
            };
        }
    }
}
```

### Advanced Robot Controller
```csharp
using UnityEngine;
using Unity.Robotics.ROSTCPConnector.ROSGeometry;

[RequireComponent(typeof(Rigidbody))]
public class AdvancedRobotController : MonoBehaviour
{
    [Header("Differential Drive Configuration")]
    public float wheelRadius = 0.1f;
    public float wheelSeparation = 0.5f;
    public float maxLinearVelocity = 1.0f;
    public float maxAngularVelocity = 1.0f;
    
    [Header("Control Parameters")]
    public float linearKp = 1.0f;
    public float angularKp = 1.0f;
    public float accelerationLimit = 2.0f;
    
    [Header("Odometry")]
    public float publishFrequency = 50.0f;
    
    private Rigidbody rb;
    private Vector3 targetLinearVelocity = Vector3.zero;
    private Vector3 currentLinearVelocity = Vector3.zero;
    private float targetAngularVelocity = 0f;
    private float currentAngularVelocity = 0f;
    
    private Vector3 lastPosition;
    private Quaternion lastRotation;
    private float accumulatedDistance = 0f;
    
    void Start()
    {
        rb = GetComponent<Rigidbody>();
        lastPosition = transform.position;
        lastRotation = transform.rotation;
    }
    
    void FixedUpdate()
    {
        UpdateRobotMotion();
        UpdateOdometry();
    }
    
    public void SetTargetVelocity(float linear, float angular)
    {
        // Clamp velocities
        linear = Mathf.Clamp(linear, -maxLinearVelocity, maxLinearVelocity);
        angular = Mathf.Clamp(angular, -maxAngularVelocity, maxAngularVelocity);
        
        targetLinearVelocity = transform.forward * linear;
        targetAngularVelocity = angular;
    }
    
    private void UpdateRobotMotion()
    {
        // Apply acceleration limits
        Vector3 velocityChange = targetLinearVelocity - currentLinearVelocity;
        float maxChange = accelerationLimit * Time.fixedDeltaTime;
        
        if (velocityChange.magnitude > maxChange)
        {
            velocityChange = velocityChange.normalized * maxChange;
        }
        
        currentLinearVelocity += velocityChange;
        
        // Apply angular acceleration limit
        float angularChange = targetAngularVelocity - currentAngularVelocity;
        float maxAngularChange = accelerationLimit * Time.fixedDeltaTime;
        
        if (Mathf.Abs(angularChange) > maxAngularChange)
        {
            angularChange = Mathf.Sign(angularChange) * maxAngularChange;
        }
        
        currentAngularVelocity += angularChange;
        
        // Apply movement
        rb.velocity = currentLinearVelocity;
        rb.angularVelocity = new Vector3(0, currentAngularVelocity, 0);
    }
    
    private void UpdateOdometry()
    {
        // Calculate odometry based on movement
        Vector3 deltaPos = transform.position - lastPosition;
        accumulatedDistance += deltaPos.magnitude;
        lastPosition = transform.position;
        
        // Calculate rotation delta
        float angle = Quaternion.Angle(lastRotation, transform.rotation);
        lastRotation = transform.rotation;
        
        // Publish odometry at specified frequency (handled by publisher component)
    }
    
    // Visualization for debugging
    void OnDrawGizmosSelected()
    {
        if (rb != null)
        {
            Gizmos.color = Color.red;
            Gizmos.DrawRay(transform.position, rb.velocity * 2f);
            
            Gizmos.color = Color.blue;
            Gizmos.DrawRay(transform.position, transform.forward * 0.5f);
        }
    }
}
```

## Environment and Scene Setup

### Creating Robotics Simulation Environments
```csharp
using UnityEngine;

public class RoboticsEnvironment : MonoBehaviour
{
    [Header("Environment Configuration")]
    public Material floorMaterial;
    public GameObject[] obstacles;
    public Light[] sceneLights;
    
    [Header("Navigation Mesh")]
    public bool generateNavMesh = true;
    
    [Header("Physics Configuration")]
    public float physicsTimeScale = 1.0f;
    public int solverIterations = 6;
    public float bounceThreshold = 2.0f;
    
    void Start()
    {
        SetupEnvironment();
        ConfigurePhysics();
        SetupNavigation();
    }
    
    private void SetupEnvironment()
    {
        // Configure floor
        GameObject floor = GameObject.CreatePrimitive(PrimitiveType.Plane);
        floor.name = "Environment_Floor";
        floor.transform.SetParent(transform);
        floor.transform.localScale = new Vector3(10, 1, 10);  // 10x10 meter floor
        
        if (floorMaterial != null)
        {
            floor.GetComponent<Renderer>().material = floorMaterial;
        }
        
        // Add obstacles if specified
        foreach (GameObject obstaclePrefab in obstacles)
        {
            if (obstaclePrefab != null)
            {
                SpawnRandomObstacle(obstaclePrefab);
            }
        }
        
        // Configure lighting
        SetupLighting();
    }
    
    private void SpawnRandomObstacle(GameObject obstaclePrefab)
    {
        // Random position within floor bounds
        float x = Random.Range(-4.5f, 4.5f);
        float z = Random.Range(-4.5f, 4.5f);
        
        Vector3 position = new Vector3(x, 0.5f, z);
        GameObject obstacle = Instantiate(obstaclePrefab, position, Quaternion.identity);
        obstacle.transform.SetParent(transform);
    }
    
    private void SetupLighting()
    {
        // Create main directional light
        Light mainLight = new GameObject("Main Light").AddComponent<Light>();
        mainLight.type = LightType.Directional;
        mainLight.transform.SetParent(transform);
        mainLight.transform.rotation = Quaternion.Euler(50, -30, 0);
        mainLight.intensity = 1.0f;
        mainLight.color = Color.white;
        mainLight.shadows = LightShadows.Soft;
        
        // Add additional lights if needed
        foreach (Light light in sceneLights)
        {
            if (light != null)
            {
                light.transform.SetParent(transform);
            }
        }
    }
    
    private void ConfigurePhysics()
    {
        // Set physics parameters
        Physics.defaultSolverIterations = solverIterations;
        Physics.bounceThreshold = bounceThreshold;
        Physics.sleepThreshold = 0.001f;
        Physics.defaultContactOffset = 0.01f;
        
        // Time scaling for physics simulation
        Time.timeScale = physicsTimeScale;
    }
    
    private void SetupNavigation()
    {
        if (generateNavMesh)
        {
            // This would typically involve Unity's NavMesh system
            // For robotics, we might implement custom pathfinding
            GenerateNavigationData();
        }
    }
    
    private void GenerateNavigationData()
    {
        // Custom navigation mesh generation for robotics
        // This is a simplified example - real implementation would be more complex
        Debug.Log("Generating navigation data for robotics environment");
    }
    
    [ContextMenu("Add Random Obstacles")]
    void AddRandomObstacles()
    {
        int obstacleCount = 10;
        
        for (int i = 0; i < obstacleCount; i++)
        {
            GameObject obstacle = GameObject.CreatePrimitive(PrimitiveType.Cube);
            obstacle.name = $"Obstacle_{i}";
            
            float x = Random.Range(-4.5f, 4.5f);
            float z = Random.Range(-4.5f, 4.5f);
            float y = 0.5f;
            
            obstacle.transform.position = new Vector3(x, y, z);
            obstacle.transform.localScale = new Vector3(
                Random.Range(0.2f, 0.8f),
                Random.Range(0.5f, 2.0f),
                Random.Range(0.2f, 0.8f)
            );
            
            // Add random color
            Renderer rend = obstacle.GetComponent<Renderer>();
            rend.material = new Material(Shader.Find("Standard"));
            rend.material.color = Random.ColorHSV(0f, 1f, 0.5f, 1f, 0.5f, 1f);
        }
    }
}
```

## Perception System Configuration

### Setting up the Perception System for Data Generation
```csharp
using UnityEngine;
using Unity.Perception.GroundTruth;
using UnityEngine.Rendering;
using System.Collections.Generic;

public class PerceptionSystemSetup : MonoBehaviour
{
    [Header("Camera Configuration")]
    public int resolutionWidth = 640;
    public int resolutionHeight = 480;
    public float fieldOfView = 60f;
    public float nearClip = 0.1f;
    public float farClip = 100f;
    
    [Header("Ground Truth Configuration")]
    public bool enableSemanticSegmentation = true;
    public bool enableInstanceSegmentation = true;
    public bool enableDepth = true;
    public bool enableBoundingBoxes = true;
    public bool enableOpticalFlow = false;
    
    [Header("Dataset Recording")]
    public bool recordDataset = false;
    public string datasetPath = "D:/RoboticsDatasets";
    public int framesPerSecond = 30;
    
    private Camera perceptionCamera;
    private List<GameObject> labeledObjects = new List<GameObject>();
    
    void Start()
    {
        SetupPerceptionCamera();
        ConfigureGroundTruth();
        SetupObjectLabeling();
        
        if (recordDataset)
        {
            SetupDatasetRecording();
        }
    }
    
    private void SetupPerceptionCamera()
    {
        // Create perception camera
        GameObject cameraObject = new GameObject("Perception Camera");
        cameraObject.transform.SetParent(transform);
        cameraObject.transform.localPosition = new Vector3(0, 1.5f, 0);  // 1.5 meters high
        cameraObject.transform.localRotation = Quaternion.Euler(0, 0, 0);
        
        perceptionCamera = cameraObject.AddComponent<Camera>();
        perceptionCamera.fieldOfView = fieldOfView;
        perceptionCamera.nearClipPlane = nearClip;
        perceptionCamera.farClipPlane = farClip;
        
        // Configure render texture for the camera
        RenderTexture renderTexture = new RenderTexture(resolutionWidth, resolutionHeight, 24);
        perceptionCamera.targetTexture = renderTexture;
    }
    
    private void ConfigureGroundTruth()
    {
        if (enableSemanticSegmentation)
        {
            var semanticSensor = perceptionCamera.gameObject.AddComponent<SemanticSegmentationSensor>();
            semanticSensor.sensor = perceptionCamera.GetComponent<CameraSensor>();
        }
        
        if (enableDepth)
        {
            var depthSensor = perceptionCamera.gameObject.AddComponent<DepthSensor>();
            depthSensor.sensor = perceptionCamera.GetComponent<CameraSensor>();
        }
        
        if (enableBoundingBoxes)
        {
            var bboxSensor = perceptionCamera.gameObject.AddComponent<BoundingBox2DLabeler>();
            bboxSensor.sensor = perceptionCamera.GetComponent<CameraSensor>();
        }
    }
    
    private void SetupObjectLabeling()
    {
        // Find all objects in the scene that should be labeled
        GameObject[] allObjects = FindObjectsOfType<GameObject>();
        
        foreach (GameObject obj in allObjects)
        {
            if (ShouldLabelObject(obj))
            {
                string label = DetermineLabel(obj);
                
                var labelComponent = obj.AddComponent<SemanticSegmentationLabel>();
                labelComponent.label = label;
                
                labeledObjects.Add(obj);
            }
        }
    }
    
    private bool ShouldLabelObject(GameObject obj)
    {
        // Define criteria for what objects should be labeled
        // This could be based on tags, layers, or other properties
        return obj.CompareTag("Obstacle") || 
               obj.CompareTag("Robot") || 
               obj.CompareTag("Goal") || 
               obj.layer == LayerMask.NameToLayer("Environment");
    }
    
    private string DetermineLabel(GameObject obj)
    {
        if (obj.CompareTag("Robot"))
            return "robot";
        else if (obj.CompareTag("Obstacle"))
            return "obstacle";
        else if (obj.CompareTag("Goal"))
            return "goal";
        else if (obj.layer == LayerMask.NameToLayer("Environment"))
            return "environment";
        else
            return "object";
    }
    
    private void SetupDatasetRecording()
    {
        // Configure dataset recorder
        var datasetCapture = gameObject.AddComponent<DatasetCapture>();
        datasetCapture.outputDirectory = datasetPath;
        datasetCapture.captureFrequency = framesPerSecond;
        
        Debug.Log($"Dataset recording configured at: {datasetPath}");
    }
    
    void Update()
    {
        if (Input.GetKeyDown(KeyCode.Space))
        {
            TriggerManualCapture();
        }
    }
    
    private void TriggerManualCapture()
    {
        // Manually trigger a capture
        // This would typically be done by the perception system automatically
        Debug.Log("Manual capture triggered");
    }
}
```

## Performance Optimization

### Optimizing Unity for Robotics Simulations

```csharp
using UnityEngine;
using System.Collections.Generic;

public class PerformanceOptimizer : MonoBehaviour
{
    [Header("Physics Optimization")]
    public int fixedTimestep = 50;  // Physics update rate (Hz)
    public float maxAngularVelocity = 50f;
    
    [Header("Graphics Optimization")]
    public bool useOcclusionCulling = true;
    public int lodBias = 1;
    public float shadowDistance = 50f;
    
    [Header("Simulation Optimization")]
    public bool enableAdaptiveSimulation = true;
    public int maxSubsteps = 4;
    
    void Start()
    {
        OptimizeGraphics();
        OptimizePhysics();
        OptimizeSimulation();
    }
    
    private void OptimizeGraphics()
    {
        // Set graphics quality
        QualitySettings.lodBias = lodBias;
        QualitySettings.shadowDistance = shadowDistance;
        
        // Enable occlusion culling if requested
        if (useOcclusionCulling)
        {
            // Note: Occlusion culling needs to be baked in the editor
            // This option just enables the runtime system
            Camera.main.layerCullDistances = new float[32];
        }
        
        // Disable unnecessary rendering features
        RenderSettings.fog = false;
        DynamicGI.enabled = false;
    }
    
    private void OptimizePhysics()
    {
        // Set physics parameters for robotics simulation
        Time.fixedDeltaTime = 1.0f / fixedTimestep;
        Physics.defaultMaxAngularVelocity = maxAngularVelocity;
        Physics.sleepThreshold = 0.001f;
        Physics.defaultSolverIterations = 6;
    }
    
    private void OptimizeSimulation()
    {
        if (enableAdaptiveSimulation)
        {
            EnableAdaptiveSimulation();
        }
        
        // Optimize mesh colliders
        OptimizeMeshColliders();
    }
    
    private void EnableAdaptiveSimulation()
    {
        // Enable Unity's adaptive simulation features
        Physics.autoSimulation = true;
        Physics.autoSyncTransforms = true;
        
        // Set up performance monitoring
        StartCoroutine(MonitorPerformance());
    }
    
    private void OptimizeMeshColliders()
    {
        // Find all mesh colliders and optimize them
        MeshCollider[] meshColliders = FindObjectsOfType<MeshCollider>();
        
        foreach (MeshCollider mc in meshColliders)
        {
            // For robotics applications, consider using primitive colliders
            // when possible for better performance
            if (mc.sharedMesh != null)
            {
                mc.convex = true;  // Use convex collision for better performance
            }
        }
    }
    
    private System.Collections.IEnumerator MonitorPerformance()
    {
        while (true)
        {
            float fps = 1.0f / Time.unscaledDeltaTime;
            float physicsTime = Time.fixedDeltaTime;
            
            // Log performance if below threshold
            if (fps < 30)
            {
                Debug.LogWarning($"Performance warning: {fps:F1} FPS");
            }
            
            yield return new WaitForSeconds(2f);  // Check every 2 seconds
        }
    }
    
    [ContextMenu("Log Performance Stats")]
    void LogPerformanceStats()
    {
        Debug.Log($"Current FPS: {1.0f / Time.unscaledDeltaTime:F1}");
        Debug.Log($"Fixed Timestep: {Time.fixedDeltaTime} ({1.0f / Time.fixedDeltaTime} Hz)");
        Debug.Log($"Physics Updates: {Physics.defaultSolverIterations} iterations");
        Debug.Log($"Unity Version: {Application.unityVersion}");
    }
}
```

## Best Practices and Troubleshooting

### Common Issues and Solutions

1. **ROS Connection Failures**
   - Ensure ROS master is running
   - Check IP addresses and ports
   - Verify firewall settings
   - Use `roscore` to start ROS master

2. **Physics Instability**
   - Check inertial properties of objects
   - Ensure proper mass values
   - Adjust solver iteration counts
   - Verify joint configuration

3. **Performance Issues**
   - Reduce polygon count of meshes
   - Use appropriate LOD systems
   - Optimize material properties
   - Consider using simpler collision shapes

### Project Structure Best Practices

```
UnityRoboticsProject/
├── Assets/
│   ├── Robots/           # Robot models and prefabs
│   ├── Environments/     # Scene environments
│   ├── Scripts/          # C# scripts
│   │   ├── ROS/          # ROS communication
│   │   ├── Control/      # Robot control
│   │   └── Perception/   # Perception systems
│   ├── Materials/        # Material assets
│   └── Resources/        # Config files
├── Packages/             # Unity packages
└── ProjectSettings/      # Unity settings
```

## Hands-On Exercise
Complete the following exercise to solidify your understanding:

1. Create a new Unity project with robotics packages installed
2. Import a simple URDF robot model or create one programmatically
3. Set up ROS TCP connection and test communication
4. Create a basic environment with obstacles
5. Implement robot control using ROS messages
6. Add a camera sensor and configure perception capabilities
7. Optimize the scene for performance

This exercise will give you practical experience with Unity robotics setup and configuration, preparing you for more complex robotics simulation scenarios.