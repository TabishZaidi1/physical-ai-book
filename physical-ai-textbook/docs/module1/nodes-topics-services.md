# Nodes, Topics, and Services in ROS 2

## Overview
This section explores the fundamental communication primitives in ROS 2: nodes, topics, and services. Understanding these concepts is essential for creating interconnected robotic systems that can coordinate complex behaviors.

## Nodes: The Basic Execution Unit

### Node Creation and Management
In ROS 2, a node is the basic unit of execution that can communicate with other nodes. Every ROS 2 program contains at least one node.

#### Python Node Creation:
```python
import rclpy
from rclpy.node import Node

class MyNode(Node):
    def __init__(self):
        super().__init__('my_node_name')
        # Node initialization code goes here
        self.get_logger().info('Node has been initialized')

def main(args=None):
    rclpy.init(args=args)
    node = MyNode()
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

#### C++ Node Creation:
```cpp
#include "rclcpp/rclcpp.hpp"

class MyNode : public rclcpp::Node
{
public:
    MyNode() : Node("my_node_name")
    {
        RCLCPP_INFO(this->get_logger(), "Node has been initialized");
    }
};

int main(int argc, char * argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<MyNode>());
    rclcpp::shutdown();
    return 0;
}
```

### Node Parameters
Nodes can have configurable parameters that can be set at runtime:

```python
class ParameterNode(Node):
    def __init__(self):
        super().__init__('parameter_node')
        
        # Declare parameters with default values
        self.declare_parameter('robot_name', 'default_robot')
        self.declare_parameter('max_speed', 1.0)
        self.declare_parameter('safety_distance', 0.5)
        
        # Get parameter values
        self.robot_name = self.get_parameter('robot_name').value
        self.max_speed = self.get_parameter('max_speed').value
        self.safety_distance = self.get_parameter('safety_distance').value
```

## Topics: Publish-Subscribe Communication

### Publisher Implementation
```python
import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Int32

class PublisherNode(Node):
    def __init__(self):
        super().__init__('publisher_node')
        
        # Create a publisher
        self.publisher = self.create_publisher(
            String, 
            'topic_name', 
            10  # QoS history depth
        )
        
        # Create a timer to publish messages periodically
        self.timer = self.create_timer(0.5, self.timer_callback)
        self.counter = 0
    
    def timer_callback(self):
        msg = String()
        msg.data = f'Hello, Robot! Count: {self.counter}'
        self.publisher.publish(msg)
        self.counter += 1
```

### Subscriber Implementation
```python
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

class SubscriberNode(Node):
    def __init__(self):
        super().__init__('subscriber_node')
        
        # Create a subscriber
        self.subscription = self.create_subscription(
            String,
            'topic_name',
            self.listener_callback,
            10  # QoS history depth
        )
        self.subscription  # Prevent unused variable warning
    
    def listener_callback(self, msg):
        self.get_logger().info(f'I heard: {msg.data}')
```

### Complex Message Types
ROS 2 supports complex message types beyond the standard ones:

```python
# Custom message: geometry_msgs/msg/Pose.msg
# float64 x
# float64 y
# float64 z
# float64 rotation_x
# float64 rotation_y
# float64 rotation_z

from geometry_msgs.msg import Pose

class PosePublisher(Node):
    def __init__(self):
        super().__init__('pose_publisher')
        self.publisher = self.create_publisher(Pose, 'robot_pose', 10)
        
    def publish_pose(self, x, y, z):
        msg = Pose()
        msg.position.x = x
        msg.position.y = y
        msg.position.z = z
        # Set orientation values as needed
        self.publisher.publish(msg)
```

## Services: Request-Response Communication

### Service Server
```python
from example_interfaces.srv import AddTwoInts
import rclpy
from rclpy.node import Node

class ServiceServer(Node):
    def __init__(self):
        super().__init__('service_server')
        
        # Create a service server
        self.srv = self.create_service(
            AddTwoInts, 
            'add_two_ints', 
            self.add_two_ints_callback
        )
    
    def add_two_ints_callback(self, request, response):
        response.sum = request.a + request.b
        self.get_logger().info(f'Returning {request.a} + {request.b} = {response.sum}')
        return response
```

### Service Client
```python
from example_interfaces.srv import AddTwoInts
import rclpy
from rclpy.node import Node

class ServiceClient(Node):
    def __init__(self):
        super().__init__('service_client')
        
        # Create a service client
        self.cli = self.create_client(AddTwoInts, 'add_two_ints')
        
        # Wait for service to be available
        while not self.cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Service not available, waiting again...')
        
        self.req = AddTwoInts.Request()
    
    def send_request(self, a, b):
        self.req.a = a
        self.req.b = b
        self.future = self.cli.call_async(self.req)
        rclpy.spin_until_future_complete(self, self.future)
        return self.future.result()
```

## Advanced Communication Patterns

### Composition: Multiple Nodes in One Process
```python
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
import rclpy

class ComposedNode(Node):
    def __init__(self):
        super().__init__('composed_node')
        
        # Create multiple publishers/subscribers in one node
        self.pub = self.create_publisher(String, 'composed_topic', 10)
        self.sub = self.create_subscription(
            String, 
            'input_topic', 
            self.callback, 
            10
        )
    
    def callback(self, msg):
        # Process input and publish result
        result_msg = String()
        result_msg.data = f"Processed: {msg.data}"
        self.pub.publish(result_msg)

def main():
    rclpy.init()
    node = ComposedNode()
    
    # Use multi-threaded executor to handle multiple callbacks
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    executor.spin()
    
    node.destroy_node()
    rclpy.shutdown()
```

### Lifecycle Nodes
Lifecycle nodes provide better control over the startup and teardown of complex systems:

```python
from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import GetState
from rclpy_lifecycle import LifecycleNode
from rclpy_lifecycle import LifecycleState

class LifecycleManager(LifecycleNode):
    def __init__(self):
        super().__init__('lifecycle_manager')
        
    def on_configure(self, state: LifecycleState):
        self.get_logger().info(f'Configuring node: {state.id}')
        return Transition(Transition.TRANSITION_CONFIGURED)
    
    def on_activate(self, state: LifecycleState):
        self.get_logger().info(f'Activating node: {state.id}')
        return Transition(Transition.TRANSITION_ACTIVE)
    
    def on_deactivate(self, state: LifecycleState):
        self.get_logger().info(f'Deactivating node: {state.id}')
        return Transition(Transition.TRANSITION_INACTIVE)
    
    def on_cleanup(self, state: LifecycleState):
        self.get_logger().info(f'Cleaning up node: {state.id}')
        return Transition(Transition.TRANSITION_UNCONFIGURED)
```

## Hands-On Exercise
Create a simple navigation system using a publisher that sends velocity commands, a subscriber that monitors robot status, and a service that allows changing navigation modes (e.g., autonomous vs. manual control).