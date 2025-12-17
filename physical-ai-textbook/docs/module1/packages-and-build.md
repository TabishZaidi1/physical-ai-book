# Creating and Building ROS 2 Packages

## Overview
This section provides a comprehensive guide to creating, structuring, and building ROS 2 packages. Packages are the fundamental building blocks of ROS 2 applications, containing nodes, libraries, and other resources.

## Package Structure and Organization

### Standard Package Layout
A well-structured ROS 2 package follows this organization:

```
my_robot_package/
├── CMakeLists.txt              # Build configuration for C++
├── package.xml                 # Package metadata and dependencies
├── src/                        # Source code
│   ├── publisher_node.cpp
│   ├── subscriber_node.cpp
│   └── utilities.cpp
├── include/my_robot_package/   # Header files
│   ├── publisher_node.hpp
│   └── utilities.hpp
├── launch/                     # Launch files
│   ├── robot.launch.py
│   └── navigation.launch.py
├── config/                     # Configuration files
│   ├── params.yaml
│   └── robot_config.yaml
├── test/                       # Unit tests
│   ├── test_publisher.cpp
│   └── test_subscriber.cpp
├── msg/                        # Custom message definitions
│   ├── RobotStatus.msg
│   └── SensorData.msg
├── srv/                        # Custom service definitions
│   └── NavigationGoal.srv
└── scripts/                    # Python scripts
    └── setup_env.py
```

### Creating a New Package
```bash
# For C++ packages
ros2 pkg create --build-type ament_cmake my_robot_package

# For Python packages
ros2 pkg create --build-type ament_python my_robot_package

# For mixed packages (both C++ and Python)
ros2 pkg create --build-type ament_cmake --dependencies rclcpp rclpy std_msgs my_robot_package
```

## Detailed Package Configuration Files

### Package.xml: Metadata and Dependencies
```xml
<?xml version="1.0"?>
<?xml-model href="http://download.ros.org/schema/package_format3.xsd" schematypens="http://www.w3.org/2001/XMLSchema"?>
<package format="3">
  <name>my_robot_package</name>
  <version>0.1.0</version>
  <description>A comprehensive robot control package</description>
  <maintainer email="maintainer@robotics.org">Robotics Team</maintainer>
  <license>Apache License 2.0</license>

  <buildtool_depend>ament_cmake</buildtool_depend>
  <buildtool_depend>rosidl_default_generators</buildtool_depend>

  <depend>rclcpp</depend>
  <depend>rclpy</depend>
  <depend>std_msgs</depend>
  <depend>sensor_msgs</depend>
  <depend>geometry_msgs</depend>
  <depend>nav_msgs</depend>
  
  <exec_depend>rosidl_default_runtime</exec_depend>
  
  <test_depend>ament_lint_auto</test_depend>
  <test_depend>ament_lint_common</test_depend>

  <member_of_group>rosidl_interface_packages</member_of_group>

  <export>
    <build_type>ament_cmake</build_type>
  </export>
</package>
```

### CMakeLists.txt: Build Configuration
```cmake
cmake_minimum_required(VERSION 3.8)
project(my_robot_package)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclpy REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

# Define custom messages and services
set(msg_files
  "msg/RobotStatus.msg"
  "msg/SensorData.msg"
)

set(srv_files
  "srv/NavigationGoal.srv"
)

rosidl_generate_interfaces(${PROJECT_NAME}
  ${msg_files}
  ${srv_files}
  DEPENDENCIES std_msgs sensor_msgs geometry_msgs
)

# Build the publisher node
add_executable(publisher_node src/publisher_node.cpp)
ament_target_dependencies(publisher_node 
  rclcpp 
  std_msgs 
  ${PROJECT_NAME}
)

# Install targets
install(TARGETS
  publisher_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  launch
  config
  DESTINATION share/${PROJECT_NAME}/
)

ament_package()
```

## Creating Nodes in Different Languages

### Python Node with Parameters
```python
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import Twist

class RobotController(Node):
    def __init__(self):
        super().__init__('robot_controller')
        
        # Declare parameters
        self.declare_parameter('linear_speed', 0.5)
        self.declare_parameter('angular_speed', 0.5)
        self.declare_parameter('robot_name', 'turtlebot')
        
        # Get parameter values
        self.linear_speed = self.get_parameter('linear_speed').value
        self.angular_speed = self.get_parameter('angular_speed').value
        self.robot_name = self.get_parameter('robot_name').value
        
        # Create publisher
        self.cmd_vel_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        
        # Create subscriber
        self.status_sub = self.create_subscription(
            String,
            'robot_status',
            self.status_callback,
            10
        )
        
        # Create timer for control loop
        self.timer = self.create_timer(0.1, self.control_loop)
        
        self.get_logger().info(f'Robot controller for {self.robot_name} initialized')
    
    def status_callback(self, msg):
        self.get_logger().info(f'Status from {self.robot_name}: {msg.data}')
    
    def control_loop(self):
        # Implement control logic here
        cmd = Twist()
        # Example: simple movement control
        cmd.linear.x = self.linear_speed
        cmd.angular.z = self.angular_speed
        self.cmd_vel_pub.publish(cmd)

def main(args=None):
    rclpy.init(args=args)
    node = RobotController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
```

### C++ Node with Parameter Handling
```cpp
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"
#include "geometry_msgs/msg/twist.hpp"

class RobotController : public rclcpp::Node
{
public:
    RobotController() : Node("robot_controller_cpp")
    {
        // Declare parameters
        this->declare_parameter("linear_speed", 0.5);
        this->declare_parameter("angular_speed", 0.5);
        this->declare_parameter("robot_name", "default_robot");
        
        // Get parameter values
        this->get_parameter("linear_speed", linear_speed_);
        this->get_parameter("angular_speed", angular_speed_);
        this->get_parameter("robot_name", robot_name_);
        
        // Create publisher and subscriber
        cmd_vel_pub_ = this->create_publisher<geometry_msgs::msg::Twist>("cmd_vel", 10);
        status_sub_ = this->create_subscription<std_msgs::msg::String>(
            "robot_status", 10,
            std::bind(&RobotController::status_callback, this, std::placeholders::_1)
        );
        
        // Create timer
        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(100),
            std::bind(&RobotController::control_loop, this)
        );
        
        RCLCPP_INFO(this->get_logger(), "C++ robot controller for %s initialized", 
                   robot_name_.c_str());
    }

private:
    void status_callback(const std_msgs::msg::String::SharedPtr msg)
    {
        RCLCPP_INFO(this->get_logger(), "Status from %s: %s", 
                   robot_name_.c_str(), msg->data.c_str());
    }
    
    void control_loop()
    {
        auto cmd_msg = geometry_msgs::msg::Twist();
        cmd_msg.linear.x = linear_speed_;
        cmd_msg.angular.z = angular_speed_;
        cmd_vel_pub_->publish(cmd_msg);
    }
    
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_vel_pub_;
    rclcpp::Subscription<std_msgs::msg::String>::SharedPtr status_sub_;
    rclcpp::TimerBase::SharedPtr timer_;
    
    double linear_speed_;
    double angular_speed_;
    std::string robot_name_;
};

int main(int argc, char * argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<RobotController>());
    rclcpp::shutdown();
    return 0;
}
```

## Building and Managing Packages

### Build Commands
```bash
# Build a specific package
colcon build --packages-select my_robot_package

# Build with specific options
colcon build --packages-select my_robot_package --cmake-args -DCMAKE_BUILD_TYPE=Release

# Build all packages
colcon build

# Build with parallel jobs
colcon build --parallel-workers 4
```

### Package Testing
```bash
# Run tests for a specific package
colcon test --packages-select my_robot_package
colcon test-result --all

# Run specific tests
ros2 run my_robot_package test_my_node
```

## Best Practices for Package Development

### Code Organization
1. Separate concerns into different nodes
2. Use common interfaces for similar functionality
3. Implement proper error handling
4. Follow ROS 2 naming conventions

### Performance Considerations
1. Use appropriate QoS settings
2. Optimize data structures for message passing
3. Consider computational complexity
4. Monitor resource usage

### Documentation Standards
1. Include detailed README files
2. Document all parameters
3. Provide usage examples
4. Include API documentation

## Hands-On Exercise
Create a complete ROS 2 package that includes:
1. A publisher node that sends sensor data
2. A subscriber node that processes this data
3. A service that can change the sensor's operating mode
4. Launch files to run the system
5. Comprehensive parameter configuration