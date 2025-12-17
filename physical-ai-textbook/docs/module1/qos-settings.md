# Quality of Service (QoS) Settings in ROS 2

## Overview
Quality of Service (QoS) settings in ROS 2 provide fine-grained control over communication behavior between nodes. These settings are crucial for ensuring reliable, predictable communication in robotic systems with diverse requirements.

## QoS Policies Explained

### Reliability Policy
Controls whether messages are delivered reliably or with best effort:

```cpp
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"

// Reliable delivery - messages will be resent if not received
auto reliable_qos = rclcpp::QoS(10);
reliable_qos.reliability(RMW_QOS_POLICY_RELIABILITY_RELIABLE);

// Best effort - no guarantee of delivery
auto best_effort_qos = rclcpp::QoS(10);
best_effort_qos.reliability(RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT);

// Publisher with reliable QoS
auto reliable_publisher = this->create_publisher<std_msgs::msg::String>(
    "reliable_topic", reliable_qos);

// Publisher with best effort QoS
auto best_effort_publisher = this->create_publisher<std_msgs::msg::String>(
    "best_effort_topic", best_effort_qos);
```

**Use Cases:**
- **Reliable**: Critical control messages, safety communications, configuration updates
- **Best Effort**: Sensor data (e.g., camera images, LIDAR scans), status updates where some loss is acceptable

### Durability Policy
Controls how messages are stored and delivered to late-joining subscribers:

```cpp
// Transient Local - store messages for late joiners
auto transient_qos = rclcpp::QoS(10);
transient_qos.durability(RMW_QOS_POLICY_DURABILITY_TRANSIENT_LOCAL);

// Volatile - no message storage
auto volatile_qos = rclcpp::QoS(10);
volatile_qos.durability(RMW_QOS_POLICY_DURABILITY_VOLATILE);

// Publisher with transient durability (good for configuration topics)
auto config_publisher = this->create_publisher<my_msgs::msg::Config>(
    "robot_config", transient_qos);

// Publisher with volatile durability (good for sensor data)
auto sensor_publisher = this->create_publisher<sensor_msgs::msg::LaserScan>(
    "laser_scan", volatile_qos);
```

**Use Cases:**
- **Transient Local**: Configuration parameters, maps, initial states
- **Volatile**: Continuous sensor data, real-time status

### History Policy
Determines how many messages to store in the queue:

```cpp
// Keep All - store all messages (memory intensive)
auto keep_all_qos = rclcpp::QoS(rclcpp::KeepAll());
keep_all_qos.reliability(RMW_QOS_POLICY_RELIABILITY_RELIABLE);

// Keep Last N messages (default behavior)
auto keep_last_qos = rclcpp::QoS(5);  // Keep last 5 messages
keep_last_qos.reliability(RMW_QOS_POLICY_RELIABILITY_BEST_EFFORT);
```

**Use Cases:**
- **Keep All**: Command queues where all commands must be processed
- **Keep Last**: State updates where only the most recent value matters

## Advanced QoS Settings

### Deadline Policy
Specify the maximum time between consecutive messages:

```cpp
// Messages should arrive within 1 second of each other
auto deadline_qos = rclcpp::QoS(10);
deadline_qos.deadline(std::chrono::seconds(1));

// For real-time control data
auto control_qos = rclcpp::QoS(5);
control_qos.deadline(std::chrono::milliseconds(100));  // 100ms deadline
```

### Lifespan Policy
Specify how long a message is valid after being sent:

```cpp
// Message expires after 2 seconds
auto lifespan_qos = rclcpp::QoS(10);
lifespan_qos.lifespan(std::chrono::seconds(2));
```

### Liveliness Policy
Define how to detect if a publisher is alive:

```cpp
auto liveliness_qos = rclcpp::QoS(10);
liveliness_qos.liveliness(RMW_QOS_POLICY_LIVELINESS_AUTOMATIC);
liveliness_qos.liveliness_lease_duration(std::chrono::seconds(1));
```

## Practical QoS Examples

### Sensor Data with Appropriate QoS

```python
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, LaserScan
from geometry_msgs.msg import Twist

class QoSDemoNode(Node):
    def __init__(self):
        super().__init__('qos_demo_node')
        
        # Camera image - best effort with keep last
        # Images are large, and we only care about the most recent one
        image_qos = rclpy.qos.QoSProfile(
            depth=5,  # Only keep the 5 most recent images
            reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT,
            durability=rclpy.qos.DurabilityPolicy.VOLATILE
        )
        self.image_pub = self.create_publisher(Image, 'camera/image_raw', image_qos)
        
        # LIDAR scan - reliable with keep last
        # Need all scan data for navigation, but only most recent scan matters
        lidar_qos = rclpy.qos.QoSProfile(
            depth=1,  # Only keep the most recent scan
            reliability=rclpy.qos.ReliabilityPolicy.RELIABLE,
            durability=rclpy.qos.DurabilityPolicy.VOLATILE
        )
        self.lidar_pub = self.create_publisher(LaserScan, 'laser_scan', lidar_qos)
        
        # Velocity commands - reliable with keep last
        # Must be reliable for safety, but only latest command matters
        cmd_qos = rclpy.qos.QoSProfile(
            depth=1,  # Only act on the most recent command
            reliability=rclpy.qos.ReliabilityPolicy.RELIABLE,
            durability=rclpy.qos.DurabilityPolicy.VOLATILE
        )
        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', cmd_qos)
```

### Configuration with Transient Local QoS

```cpp
#include "rclcpp/rclcpp.hpp"
#include "my_robot_msgs/msg/robot_config.hpp"

class ConfigManager : public rclcpp::Node
{
public:
    ConfigManager() : Node("config_manager")
    {
        // Configuration data should be stored and available to late-joining nodes
        auto config_qos = rclcpp::QoS(rclcpp::KeepLast(1));
        config_qos.reliability(RMW_QOS_POLICY_RELIABILITY_RELIABLE);
        config_qos.durability(RMW_QOS_POLICY_DURABILITY_TRANSIENT_LOCAL);
        
        config_publisher_ = this->create_publisher<my_robot_msgs::msg::RobotConfig>(
            "robot_configuration", config_qos);
            
        // Also create a subscription with matching QoS
        config_subscriber_ = this->create_subscription<my_robot_msgs::msg::RobotConfig>(
            "robot_configuration", config_qos,
            std::bind(&ConfigManager::config_callback, this, std::placeholders::_1));
    }

private:
    void config_callback(const my_robot_msgs::msg::RobotConfig::SharedPtr msg)
    {
        // Handle configuration updates
    }
    
    rclcpp::Publisher<my_robot_msgs::msg::RobotConfig>::SharedPtr config_publisher_;
    rclcpp::Subscription<my_robot_msgs::msg::RobotConfig>::SharedPtr config_subscriber_;
};
```

## Common QoS Combinations

| Use Case | Reliability | Durability | History | Depth | Best For |
|----------|-------------|------------|---------|-------|----------|
| Control Commands | Reliable | Volatile | Keep Last | 1 | Safety-critical commands |
| Sensor Data (Fast) | Best Effort | Volatile | Keep Last | 1-5 | Camera, LIDAR |
| Sensor Data (Slow) | Reliable | Volatile | Keep Last | 10 | IMU, GPS |
| Configuration | Reliable | Transient Local | Keep Last | 1 | Parameters, settings |
| Logging | Best Effort | Volatile | Keep All | Unlimited | Debugging |
| Waypoints/Goals | Reliable | Volatile | Keep All | 100+ | Navigation |

## Matching QoS Between Publishers and Subscribers

QoS policies must be compatible between publishers and subscribers for communication to occur:

```cpp
// If publisher uses reliable QoS, subscriber must be able to handle reliable
// If publisher uses best effort, subscriber can accept either
auto pub_qos = rclcpp::QoS(10);
pub_qos.reliability(RMW_QOS_POLICY_RELIABILITY_RELIABLE);

auto sub_qos = rclcpp::QoS(10);
sub_qos.reliability(RMW_QOS_POLICY_RELIABILITY_RELIABLE);  // Match publisher

// This will work
auto publisher = node->create_publisher<String>("topic", pub_qos);
auto subscriber = node->create_subscription<String>("topic", sub_qos, callback);
```

## Performance Considerations

### Memory Usage
- Higher queue depths consume more memory
- Transient Local durability requires persistent storage
- Keep All history policy can consume unlimited memory over time

### Network Impact
- Reliable policies increase network traffic due to acknowledgments
- Best effort policies may lose messages during network congestion
- Proper QoS matching reduces resource waste

## Hands-On Exercise
Create a ROS 2 node that demonstrates different QoS profiles by sending the same data with different QoS settings and observing the differences in message delivery and timing. Analyze which QoS settings are most appropriate for different types of robotic data.