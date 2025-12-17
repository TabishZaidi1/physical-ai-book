# Chapter 1: Robotic Nervous System (ROS 2)

## Overview
This chapter introduces the Robot Operating System 2 (ROS 2) as the nervous system of modern robotic platforms. We'll explore ROS 2's architecture, communication patterns, and how it facilitates the integration of vision, language, and action systems in humanoid robotics.

## Learning Objectives
By the end of this chapter, students will be able to:
- Understand ROS 2 architecture and core concepts
- Create and manage ROS 2 nodes, topics, services, and actions
- Implement message passing between robotic components
- Build and execute simple ROS 2 packages
- Debug and monitor ROS 2-based robotic systems

## 1.1 Introduction to ROS 2 Architecture

### What is ROS 2?
ROS 2 (Robot Operating System 2) is not an actual operating system but a flexible framework for writing robotic software. It provides services designed for a heterogeneous computer cluster such as hardware abstraction, low-level device control, implementation of commonly-used functionality, message-passing between processes, and package management.

### Key Components:
```
┌─────────────────────────────────────────────────────────────┐
│                    ROS 2 Architecture                       │
├─────────────────────────────────────────────────────────────┤
│  Client Libraries  │  Middleware  │  Hardware Interface    │
│    (C++, Python)   │  (DDS)       │  (Drivers, Sensors)    │
└─────────────────────────────────────────────────────────────┘
```

### Distributed Architecture:
ROS 2 uses a distributed architecture where nodes can run on different machines. Each process in a ROS 2 system is called a node, and nodes communicate with each other through publish/subscribe messaging patterns, service calls, and action communications.

### DDS (Data Distribution Service):
ROS 2 uses DDS as its middleware, which handles the communication between nodes. DDS provides discovery, transport, and Quality of Service (QoS) settings for reliable communication in robotic systems.

## 1.2 Nodes, Topics, Services, and Actions

### Nodes:
A node is an executable that uses ROS 2 to communicate with other nodes. Nodes are typically organized into packages, which contain source code, configuration files, and other resources.

```cpp
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/string.hpp"

class MinimalPublisher : public rclcpp::Node
{
public:
    MinimalPublisher()
    : Node("minimal_publisher"), count_(0)
    {
        publisher_ = this->create_publisher<std_msgs::msg::String>(
            "topic", 10);
        timer_ = this->create_wall_timer(
            500ms, std::bind(&MinimalPublisher::timer_callback, this));
    }

private:
    void timer_callback()
    {
        auto message = std_msgs::msg::String();
        message.data = "Hello Robot! " + std::to_string(count_++);
        RCLCPP_INFO(this->get_logger(), "Publishing: '%s'", message.data.c_str());
        publisher_->publish(message);
    }
    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr publisher_;
    size_t count_;
};
```

### Topics:
Topics provide a unidirectional pub/sub communication model. Publishers send messages to topics, and subscribers receive messages from topics. Multiple publishers can send to the same topic, and multiple subscribers can listen to the same topic.

```python
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

class MinimalSubscriber(Node):

    def __init__(self):
        super().__init__('minimal_subscriber')
        self.subscription = self.create_subscription(
            String,
            'topic',
            self.listener_callback,
            10)
        self.subscription  # prevent unused variable warning

    def listener_callback(self, msg):
        self.get_logger().info('I heard: "%s"' % msg.data)

def main(args=None):
    rclpy.init(args=args)
    minimal_subscriber = MinimalSubscriber()
    rclpy.spin(minimal_subscriber)
    minimal_subscriber.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
```

### Services:
Services provide synchronous request/response communication. A client sends a request to a server, and the server returns a response. Services are ideal for actions that require confirmation or have a clear request/response pattern.

```python
from example_interfaces.srv import AddTwoInts
import rclpy
from rclpy.node import Node

class MinimalService(Node):

    def __init__(self):
        super().__init__('minimal_service')
        self.srv = self.create_service(AddTwoInts, 'add_two_ints', self.add_two_ints_callback)

    def add_two_ints_callback(self, request, response):
        response.sum = request.a + request.b
        self.get_logger().info('Incoming request\na: %d b: %d' % (request.a, request.b))

        return response

def main(args=None):
    rclpy.init(args=args)

    minimal_service = MinimalService()

    rclpy.spin(minimal_service)

    rclpy.shutdown()

if __name__ == '__main__':
    main()
```

### Actions:
Actions provide asynchronous communication for long-running tasks. They allow clients to send goals, receive feedback, and get results when the goal is completed.

```python
from rclpy.action import ActionServer
from rclpy.node import Node
from example_interfaces.action import Fibonacci

class FibonacciActionServer(Node):

    def __init__(self):
        super().__init__('fibonacci_action_server')
        self._action_server = ActionServer(
            self,
            Fibonacci,
            'fibonacci',
            self.execute_callback)

    def execute_callback(self, goal_handle):
        self.get_logger().info('Executing goal...')

        feedback_msg = Fibonacci.Feedback()
        feedback_msg.sequence = [0, 1]

        for i in range(1, goal_handle.request.order):
            if goal_handle.is_cancel_requested:
                goal_handle.canceled()
                self.get_logger().info('Goal canceled')
                return Fibonacci.Result()

            feedback_msg.sequence.append(
                feedback_msg.sequence[i] + feedback_msg.sequence[i-1])
            
            self.get_logger().info('Publishing feedback: {feedback_msg.sequence}')
            goal_handle.publish_feedback(feedback_msg)

        goal_handle.succeed()
        result = Fibonacci.Result()
        result.sequence = feedback_msg.sequence
        self.get_logger().info('Returning result: {result.sequence}')

        return result
```

## 1.3 Quality of Service (QoS) Settings

Quality of Service (QoS) profiles control how messages are handled in terms of reliability, durability, and liveliness. Different scenarios require different QoS configurations:

```python
import rclpy
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy, QoSDurabilityPolicy

def create_qos_profiles():
    # High reliability for critical data
    reliable_qos = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        history=QoSHistoryPolicy.KEEP_LAST,
        depth=10
    )
    
    # Best effort for sensor data where some loss is acceptable
    sensor_qos = QoSProfile(
        reliability=QoSReliabilityPolicy.BEST_EFFORT,
        history=QoSHistoryPolicy.KEEP_ALL
    )
    
    # Transient local for static data that needs to be available to late-joining nodes
    static_qos = QoSProfile(
        reliability=QoSReliabilityPolicy.RELIABLE,
        durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        history=QoSHistoryPolicy.KEEP_LAST,
        depth=1
    )
    
    return reliable_qos, sensor_qos, static_qos
```

## 1.4 Launch Files and Parameter Management

Launch files describe how to bring up a complex system using multiple ROS 2 nodes.

```python
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='my_robot_package',
            executable='publisher_node',
            name='publisher_node',
            parameters=[
                {'param_name': 'param_value'}
            ],
            remappings=[
                ('original_topic', 'remapped_topic')
            ]
        ),
        Node(
            package='my_robot_package',
            executable='subscriber_node',
            name='subscriber_node'
        )
    ])
```

## 1.5 ROS 2 for Complex Systems

### Package Structure
```
my_robot_package/
├── CMakeLists.txt
├── package.xml
├── src/
│   └── main.cpp
├── include/
│   └── my_robot_package/
│       └── my_header.h
├── launch/
│   └── my_launch_file.launch.py
└── config/
    └── params.yaml
```

### Creating a Package
```bash
ros2 pkg create --build-type ament_cmake my_robot_package
```

## 1.6 Hands-On Lab: Building a ROS 2 Package

### Lab Objective
Create a complete ROS 2 package that integrates vision, language processing, and action execution components.

### Exercise 1.1: Simple Publisher-Subscriber
Create a publisher node that publishes camera images and a subscriber node that processes these images to detect objects.

### Exercise 1.2: Service Implementation
Create a service that accepts natural language commands and returns a semantic parsing of the instruction.

### Exercise 1.3: Action Server
Implement an action server for complex manipulation tasks that provides feedback during execution.

### Complete Example: Vision-Language-Action Node

```python
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import numpy as np

class VisionLanguageActionNode(Node):
    """
    Example node that demonstrates VLA (Vision-Language-Action) integration
    """
    def __init__(self):
        super().__init__('vla_node')
        
        # Initialize CV bridge
        self.cv_bridge = CvBridge()
        
        # Subscriptions
        self.image_subscription = self.create_subscription(
            Image,
            'camera/image_raw',
            self.image_callback,
            10
        )
        
        self.command_subscription = self.create_subscription(
            String,
            'robot/command',
            self.command_callback,
            10
        )
        
        # Publishers
        self.action_publisher = self.create_publisher(
            Twist,
            'robot/cmd_vel',
            10
        )
        
        self.feedback_publisher = self.create_publisher(
            String,
            'robot/feedback',
            10
        )
        
        # Internal state
        self.latest_image = None
        self.bridge = CvBridge()
        
        # Vision processing (simplified)
        self.object_detector = self._initialize_object_detector()
        
        # Language understanding (simplified)
        self.command_interpreter = self._initialize_command_interpreter()

    def image_callback(self, msg):
        """Process incoming image"""
        try:
            # Convert ROS Image to OpenCV
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.latest_image = cv_image
            
            # Update internal state
            detected_objects = self.object_detector.detect(cv_image)
            
            # Process if we have a command pending
            if hasattr(self, 'pending_command'):
                self._process_vision_language_action(
                    detected_objects, 
                    self.pending_command
                )
                delattr(self, 'pending_command')
                
        except Exception as e:
            self.get_logger().error(f'Error processing image: {e}')

    def command_callback(self, msg):
        """Process incoming natural language command"""
        command = msg.data
        self.get_logger().info(f'Received command: {command}')
        
        # Parse command
        parsed_command = self.command_interpreter.parse_command(command)
        
        # If we have the latest image, process immediately
        if self.latest_image is not None:
            detected_objects = self.object_detector.detect(self.latest_image)
            self._process_vision_language_action(detected_objects, parsed_command)
        else:
            # Store for when image arrives
            self.pending_command = parsed_command

    def _process_vision_language_action(self, detected_objects, parsed_command):
        """Process combined vision and language to generate action"""
        
        # Example: "Go to the red cup"
        if parsed_command.get('action') == 'navigate_to' and 'object' in parsed_command:
            target_object = parsed_command['object']
            
            # Find object in detected objects
            for obj in detected_objects:
                if obj['class'] == target_object['class'] and obj['color'] == target_object['color']:
                    # Generate navigation command
                    action_msg = Twist()
                    action_msg.linear.x = 0.2  # Move forward
                    action_msg.angular.z = 0.1  # Turn toward object
                    
                    self.action_publisher.publish(action_msg)
                    
                    feedback_msg = String()
                    feedback_msg.data = f'Navigating to {target_object["color"]} {target_object["class"]}'
                    self.feedback_publisher.publish(feedback_msg)
                    
                    break

    def _initialize_object_detector(self):
        """Initialize object detection (simplified)"""
        class MockObjectDetector:
            def detect(self, image):
                # Simulate object detection
                height, width = image.shape[:2]
                return [
                    {
                        'class': 'cup',
                        'color': 'red',
                        'bbox': [width//2 - 50, height//2 - 50, width//2 + 50, height//2 + 50],
                        'confidence': 0.95
                    }
                ]
        return MockObjectDetector()

    def _initialize_command_interpreter(self):
        """Initialize command parsing (simplified)"""
        class MockCommandInterpreter:
            def parse_command(self, command):
                # Simple command parsing
                command_lower = command.lower()
                
                if 'go to' in command_lower or 'navigate to' in command_lower:
                    # Extract object
                    parts = command_lower.split()
                    obj_idx = -1
                    for i, part in enumerate(parts):
                        if part in ['cup', 'ball', 'box']:
                            obj_idx = i
                            break
                    
                    if obj_idx > 0:
                        color = parts[obj_idx-1] if obj_idx > 0 and parts[obj_idx-1] in ['red', 'blue', 'green'] else 'any'
                        obj_class = parts[obj_idx]
                        
                        return {
                            'action': 'navigate_to',
                            'object': {'class': obj_class, 'color': color}
                        }
                
                return {'action': 'unknown', 'object': {}}
        
        return MockCommandInterpreter()

def main(args=None):
    rclpy.init(args=args)
    
    vla_node = VisionLanguageActionNode()
    
    try:
        rclpy.spin(vla_node)
    except KeyboardInterrupt:
        pass
    finally:
        vla_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
```

## Summary
This chapter provided a foundational understanding of ROS 2, the communication backbone of modern robotic systems. The next chapter will build upon this foundation by exploring simulation environments that are essential for developing and testing VLA systems.