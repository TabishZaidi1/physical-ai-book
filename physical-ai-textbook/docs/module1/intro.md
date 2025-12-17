# Module 1: Robotic Nervous System (ROS 2)

## Overview
This module introduces the Robot Operating System (ROS 2), the middleware framework that serves as the nervous system connecting all components of a robot. ROS 2 provides the communication infrastructure, hardware abstraction, and device drivers necessary for coordinating complex robotic behaviors.

## Learning Objectives
By the end of this module, students will be able to:
- Understand ROS 2's architecture and core concepts
- Create and manage ROS 2 nodes, topics, services, and actions
- Implement message passing between robotic components
- Build and execute simple ROS 2 packages
- Debug and monitor ROS 2-based robotic systems

## Table of Contents
1. [Introduction to ROS 2 Architecture](#introduction-to-ros-2-architecture)
2. [Essential ROS 2 Concepts](#essential-ros-2-concepts)
3. [Creating and Building ROS 2 Packages](#creating-and-building-ros-2-packages)
4. [Quality of Service (QoS) Settings](#quality-of-service-qos-settings)
5. [Launch Files and Parameter Management](#launch-files-and-parameter-management)
6. [Hands-On Lab: Building a Simple Robot Controller](#hands-on-lab-building-a-simple-robot-controller)

## Introduction to ROS 2 Architecture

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

## Essential ROS 2 Concepts

### Nodes:
A node is an executable that uses ROS 2 to communicate with other nodes. Nodes are typically organized into packages, which contain source code, configuration files, and other resources.

```cpp
// Example: Simple ROS 2 Publisher Node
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
        message.data = "Hello, Robot! " + std::to_string(count_++);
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

### Services:
Services provide synchronous request/response communication. A client sends a request to a server, and the server returns a response. Services are ideal for actions that require confirmation or have a clear request/response pattern.

### Actions:
Actions provide asynchronous communication for long-running tasks. They allow clients to send goals, receive feedback, and get results when the goal is completed.

## Creating and Building ROS 2 Packages

### Package Structure:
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

### Creating a Package:
```bash
ros2 pkg create --build-type ament_cmake my_robot_package
```

### Package.xml Template:
```xml
<?xml version="1.0"?>
<?xml-model href="http://download.ros.org/schema/package_format3.xsd" schematypens="http://www.w3.org/2001/XMLSchema"?>
<package format="3">
  <name>my_robot_package</name>
  <version>0.0.0</version>
  <description>Example robot package</description>
  <maintainer email="author@example.com">Author</maintainer>
  <license>Apache License 2.0</license>

  <buildtool_depend>ament_cmake</buildtool_depend>

  <depend>rclcpp</depend>
  <depend>std_msgs</depend>

  <export>
    <build_type>ament_cmake</build_type>
  </export>
</package>
```

## Quality of Service (QoS) Settings

QoS profiles control how messages are handled in terms of reliability, durability, and liveliness. Different scenarios require different QoS configurations:

- **Reliability**: Best effort vs. Reliable delivery
- **Durability**: Volatile vs. Transient local
- **History**: Keep last vs. Keep all

```cpp
// Example QoS settings
rclcpp::QoS qos_profile(10);
qos_profile.reliability(RMW_QOS_POLICY_RELIABILITY_RELIABLE);
qos_profile.durability(RMW_QOS_POLICY_DURABILITY_TRANSIENT_LOCAL);
publisher_ = this->create_publisher<std_msgs::msg::String>(
    "important_topic", qos_profile);
```

## Launch Files and Parameter Management

Launch files describe how to bring up a complex system using multiple ROS 2 nodes.

```python
# launch/my_launch_file.launch.py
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

## Hands-On Lab: Building a Simple Robot Controller

### Lab Objective
Create a ROS 2 package with a publisher node that controls a robot's movement and a subscriber node that monitors the robot's position.

### Steps
1. Create a new ROS 2 package called `simple_robot_controller`
2. Create a publisher node that sends velocity commands to a topic called `/cmd_vel`
3. Create a subscriber node that listens to `/robot_pose` to monitor the robot's position
4. Use a launch file to start both nodes together
5. Visualize the robot's movement using RViz2

### Exercises
**Exercise 1.1**: Modify the publisher to accept user input for desired linear and angular velocities.

**Exercise 1.2**: Add a service to reset the robot to its starting position.

## Summary
This module provided a foundational understanding of ROS 2, the communication backbone of modern robotic systems. In the next module, we'll explore how to simulate robotic systems before deploying them in the real world.