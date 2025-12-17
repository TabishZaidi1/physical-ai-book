# Launch Files and Parameter Management in ROS 2

## Overview
Launch files in ROS 2 provide a declarative way to start multiple nodes with specific configurations, parameters, and runtime settings. This section covers how to create, configure, and manage launch files for complex robotic systems.

## Launch File Fundamentals

### Python Launch Files
Launch files are written in Python using the `launch` package and its extensions. They provide a flexible way to define complex launch scenarios.

```python
# example_launch.py
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration, TextSubstitution
from launch_ros.actions import Node

def generate_launch_description():
    # Declare launch arguments
    robot_namespace = LaunchConfiguration('robot_namespace', default='robot1')
    use_sim_time = LaunchConfiguration('use_sim_time', default='false')
    
    # Create nodes with parameters
    talker_node = Node(
        package='demo_nodes_cpp',
        executable='talker',
        name='talker_node',
        namespace=robot_namespace,
        parameters=[
            {'param_name': 'param_value'},
            {'use_sim_time': use_sim_time}
        ],
        remappings=[
            ('chatter', 'messages')
        ],
        arguments=['--ros-args', '--log-level', 'INFO']
    )
    
    listener_node = Node(
        package='demo_nodes_cpp',
        executable='listener',
        name='listener_node',
        namespace=robot_namespace,
        parameters=[
            {'use_sim_time': use_sim_time}
        ]
    )
    
    return LaunchDescription([
        # Declare launch arguments
        DeclareLaunchArgument(
            'robot_namespace',
            default_value='robot1',
            description='Namespace for the robot nodes'),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='false',
            description='Use simulation time'),
        
        # Add nodes to launch description
        talker_node,
        listener_node,
        
        # Log some information
        LogInfo(msg=['Launching robot namespace: ', robot_namespace])
    ])
```

### YAML Parameter Files
For complex parameter configurations, YAML files provide a cleaner approach:

```yaml
# config/robot_params.yaml
/**:
  ros__parameters:
    # Global parameters
    global_frame: "map"
    robot_base_frame: "base_link"
    transform_tolerance: 0.2
    use_sim_time: false

robot_controller:
  ros__parameters:
    # Controller-specific parameters
    linear_velocity_limit: 1.0
    angular_velocity_limit: 1.0
    acceleration_limit: 2.0
    deceleration_limit: 2.0
    update_frequency: 50.0
    
    # PID controller settings
    linear_pid:
      p: 1.0
      i: 0.1
      d: 0.05
    angular_pid:
      p: 2.0
      i: 0.2
      d: 0.1

lidar_driver:
  ros__parameters:
    # LIDAR-specific parameters
    scan_topic: "laser_scan"
    frame_id: "laser_link"
    range_min: 0.1
    range_max: 30.0
    angle_min: -2.36  # -135 degrees
    angle_max: 2.36   # 135 degrees
    angle_increment: 0.00872665  # 0.5 degrees
```

## Advanced Launch Features

### Conditional Launch Actions
Launch files can include conditional logic to control which components start:

```python
from launch import LaunchDescription, LaunchCondition
from launch.actions import IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

def generate_launch_description():
    # Launch arguments
    use_simulation = LaunchConfiguration('use_simulation', default='false')
    use_rviz = LaunchConfiguration('use_rviz', default='true')
    
    # Conditional node launch
    rviz_node = Node(
        condition=LaunchCondition(use_rviz),
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', [FindPackageShare('my_robot_pkg'), '/rviz/config.rviz']]
    )
    
    # Conditional include launch file
    simulation_launch = IncludeLaunchDescription(
        condition=LaunchCondition(use_simulation),
        PythonLaunchDescriptionSource([
            FindPackageShare('gazebo_ros'), '/launch/gazebo.launch.py'
        ])
    )
    
    return LaunchDescription([
        DeclareLaunchArgument('use_simulation', default_value='false'),
        DeclareLaunchArgument('use_rviz', default_value='true'),
        simulation_launch,
        rviz_node,
    ])
```

### Launch Substitutions and Commands
Launch files can use substitutions to dynamically configure nodes:

```python
from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction
from launch.substitutions import PathJoinSubstitution, TextSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    # Path substitution
    config_path = PathJoinSubstitution([
        FindPackageShare('my_robot_pkg'),
        'config',
        'navigation.yaml'
    ])
    
    # Execute a process (e.g., start a data logger)
    log_process = ExecuteProcess(
        cmd=['ros2', 'bag', 'record', '/odom', '/cmd_vel', '-o', 'robot_bag'],
        output='screen'
    )
    
    # Node with path substitution
    nav_node = Node(
        package='nav2_bringup',
        executable='nav2_launch.py',
        parameters=[config_path],
        arguments=['--ros-args', '--log-level', 'INFO']
    )
    
    # Timer to start the logger after other nodes are running
    delayed_logger = TimerAction(
        period=5.0,  # Start after 5 seconds
        actions=[log_process]
    )
    
    return LaunchDescription([
        nav_node,
        delayed_logger
    ])
```

## Parameter Management Strategies

### Loading Parameters from Files
```python
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile

def generate_launch_description():
    # Get parameter file path from launch arguments
    params_file = LaunchConfiguration('params_file')
    
    robot_controller = Node(
        package='my_robot_pkg',
        executable='robot_controller',
        parameters=[
            # Load from file
            params_file,
            # Override specific parameters
            {'use_sim_time': True},
            {'robot_name': 'turtlebot4'}
        ]
    )
    
    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file',
            default_value=[FindPackageShare('my_robot_pkg'), '/config/robot.yaml'],
            description='Path to parameters file'),
        robot_controller
    ])
```

### Parameter Validation and Defaults
```python
import yaml
from launch import LaunchDescription
from launch.actions import OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def validate_and_launch(context):
    # Access launch configurations
    robot_type = LaunchConfiguration('robot_type').perform(context)
    
    # Validate robot type
    valid_robots = ['turtlebot4', 'pioneer3at', 'husky']
    if robot_type not in valid_robots:
        raise RuntimeError(f'Invalid robot type: {robot_type}. Valid options: {valid_robots}')
    
    # Load robot-specific configuration
    config_file = f'config/{robot_type}_config.yaml'
    with open(config_file, 'r') as f:
        robot_config = yaml.safe_load(f)
    
    # Create node with robot-specific parameters
    robot_node = Node(
        package='my_robot_pkg',
        executable='robot_driver',
        parameters=[robot_config],
        arguments=['--robot-type', robot_type]
    )
    
    return [robot_node]

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'robot_type',
            default_value='turtlebot4',
            description='Type of robot to launch'),
        OpaqueFunction(function=validate_and_launch)
    ])
```

## Complex Launch Scenarios

### Multi-Robot Launch
```python
from launch import LaunchDescription
from launch.actions import GroupAction, SetParameter
from launch_ros.actions import Node, PushRosNamespace

def generate_launch_description():
    # Create multiple robot groups
    robot_groups = []
    
    for i in range(3):  # Create 3 robots
        robot_name = f'robot_{i}'
        
        # Group with namespace and parameters
        robot_group = GroupAction(
            actions=[
                PushRosNamespace(robot_name),
                
                # Set global parameters for this robot
                SetParameter(name='use_sim_time', value=True),
                
                # Robot-specific nodes
                Node(
                    package='my_robot_pkg',
                    executable='robot_driver',
                    name='driver',
                    parameters=[{
                        'robot_name': robot_name,
                        'robot_id': i,
                        'initial_pose': {'x': i * 2.0, 'y': 0.0, 'theta': 0.0}
                    }]
                ),
                
                Node(
                    package='navigation2',
                    executable='nav2_bringup',
                    name='navigator',
                    parameters=[{
                        'use_sim_time': True,
                        'robot_base_frame': 'base_link',
                        'global_frame': 'map'
                    }]
                ),
            ]
        )
        
        robot_groups.append(robot_group)
    
    return LaunchDescription(robot_groups)
```

### Launch File Inclusion
```python
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    # Set environment variables
    set_gazebo_model_path = SetEnvironmentVariable(
        name='GAZEBO_MODEL_PATH',
        value=[FindPackageShare('my_robot_pkg'), '/models']
    )
    
    # Include other launch files
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            FindPackageShare('gazebo_ros'),
            '/launch/gazebo.launch.py'
        ]),
        launch_arguments={
            'world': [FindPackageShare('my_robot_pkg'), '/worlds/simple.world'],
            'verbose': 'true'
        }.items()
    )
    
    robot_spawn_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            FindPackageShare('my_robot_pkg'),
            '/launch/spawn_robot.launch.py'
        ]),
        launch_arguments={
            'robot_name': 'turtlebot4',
            'x': '0.0',
            'y': '0.0',
            'z': '0.1'
        }.items()
    )
    
    # Navigation launch
    navigation_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            FindPackageShare('nav2_bringup'),
            '/launch/navigation_launch.py'
        ]),
        launch_arguments={
            'use_sim_time': 'true'
        }.items()
    )
    
    return LaunchDescription([
        set_gazebo_model_path,
        gazebo_launch,
        robot_spawn_launch,
        navigation_launch
    ])
```

## Best Practices for Launch Files

### Organize Launch Files by Functionality
```
launch/
├── robot_bringup.launch.py      # Core robot functionality
├── navigation.launch.py         # Navigation stack
├── perception.launch.py         # Perception stack
├── simulation.launch.py         # Simulation-specific launch
├── multi_robot.launch.py        # Multi-robot setup
└── demo.launch.py              # Demonstration setup
```

### Reusable Launch Fragments
```python
# launch/fragments/robot_driver.py
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    # Common launch arguments
    robot_name = LaunchConfiguration('robot_name')
    config_file = LaunchConfiguration('config_file')
    
    robot_driver = Node(
        package='my_robot_pkg',
        executable='robot_driver',
        name=[robot_name, '_driver'],
        parameters=[config_file],
        namespace=robot_name
    )
    
    return LaunchDescription([
        DeclareLaunchArgument('robot_name', description='Name of the robot'),
        DeclareLaunchArgument('config_file', description='Path to config file'),
        robot_driver
    ])

# Use the fragment in other launch files
# main_launch.py
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource

def generate_launch_description():
    robot1_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(['path/to/robot_driver.py']),
        launch_arguments={
            'robot_name': 'robot1',
            'config_file': 'config/robot1.yaml'
        }.items()
    )
    
    return LaunchDescription([robot1_launch])
```

## Parameter Best Practices

### Use Hierarchical Parameter Organization
```yaml
# config/complete_robot_config.yaml
/**:
  ros__parameters:
    use_sim_time: false
    global_frame: "map"

robot1/**:
  ros__parameters:
    robot_namespace: "robot1"
    base_frame: "robot1/base_link"

robot1/robot_state_publisher:
  ros__parameters:
    publish_frequency: 50.0
    use_tf_static: true

robot1/joint_state_publisher:
  ros__parameters:
    rate: 50
    use_gui: false

robot1/controller_manager:
  ros__parameters:
    update_rate: 100
    use_sim_time: true
```

### Parameter Validation and Type Safety
```python
# Use parameter descriptors for validation
from rcl_interfaces.msg import ParameterDescriptor, IntegerRange, FloatingPointRange

class ParameterValidatedNode(Node):
    def __init__(self):
        super().__init__('parameter_validated_node')
        
        # Define parameter with descriptor
        velocity_descriptor = ParameterDescriptor(
            description='Maximum linear velocity',
            floating_range=[FloatingPointRange(from_value=0.0, to_value=5.0, step=0.1)]
        )
        
        self.declare_parameter(
            'max_linear_velocity', 
            1.0, 
            descriptor=velocity_descriptor
        )
```

## Hands-On Exercise
Create a complete launch system that includes:
1. A main launch file that orchestrates robot startup
2. Separate launch fragments for different subsystems
3. Parameter files for different robot configurations
4. Conditional launching based on command-line arguments
5. Multi-robot configuration with namespaces