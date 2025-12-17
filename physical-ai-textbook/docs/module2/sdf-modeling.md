# SDF Modeling for Gazebo Simulation

## Overview
SDF (Simulation Description Format) is the XML-based format used by Gazebo to describe robot models, environments, and simulation parameters. This section provides comprehensive guidance on creating effective SDF models for robotics simulation.

## SDF Fundamentals

### SDF Structure and Hierarchy
SDF follows a hierarchical structure with clear relationships between elements:

```xml
<sdf version="1.6">
  <world name="my_world">
    <!-- World-level elements -->
    <model name="robot1">
      <!-- Model-level elements -->
      <link name="base_link">
        <!-- Link-level elements -->
        <collision name="collision">
          <!-- Collision-level elements -->
        </collision>
        <visual name="visual">
          <!-- Visual-level elements -->
        </visual>
        <sensor name="sensor1" type="camera">
          <!-- Sensor-level elements -->
        </sensor>
      </link>
      <joint name="joint1" type="revolute">
        <!-- Joint-level elements -->
      </joint>
    </model>
  </world>
</sdf>
```

### Basic SDF Model Structure
Here's a complete example of a wheeled robot model:

```xml
<?xml version="1.0" ?>
<sdf version="1.6">
  <model name="simple_diff_drive">
    <!-- Model pose (optional) -->
    <pose>0 0 0.1 0 0 0</pose>
    
    <!-- Base link -->
    <link name="chassis">
      <!-- Inertial properties -->
      <inertial>
        <mass>5.0</mass>
        <inertia>
          <ixx>0.1</ixx>
          <ixy>0</ixy>
          <ixz>0</ixz>
          <iyy>0.1</iyy>
          <iyz>0</iyz>
          <izz>0.2</izz>
        </inertia>
      </inertial>
      
      <!-- Visual properties -->
      <visual name="chassis_visual">
        <geometry>
          <box><size>0.5 0.3 0.15</size></box>
        </geometry>
        <material>
          <ambient>0.8 0.8 0.8 1</ambient>
          <diffuse>0.8 0.8 0.8 1</diffuse>
        </material>
      </visual>
      
      <!-- Collision properties -->
      <collision name="chassis_collision">
        <geometry>
          <box><size>0.5 0.3 0.15</size></box>
        </geometry>
      </collision>
    </link>
    
    <!-- Left wheel -->
    <link name="left_wheel">
      <inertial>
        <mass>0.5</mass>
        <inertia>
          <ixx>0.01</ixx>
          <ixy>0</ixy>
          <ixz>0</ixz>
          <iyy>0.01</iyy>
          <iyz>0</iyz>
          <izz>0.005</izz>
        </inertia>
      </inertial>
      
      <visual name="left_wheel_visual">
        <geometry>
          <cylinder><radius>0.1</radius><length>0.05</length></cylinder>
        </geometry>
        <material>
          <ambient>0.2 0.2 0.2 1</ambient>
          <diffuse>0.2 0.2 0.2 1</diffuse>
        </material>
      </visual>
      
      <collision name="left_wheel_collision">
        <geometry>
          <cylinder><radius>0.1</radius><length>0.05</length></cylinder>
        </geometry>
      </collision>
    </link>
    
    <!-- Right wheel -->
    <link name="right_wheel">
      <inertial>
        <mass>0.5</mass>
        <inertia>
          <ixx>0.01</ixx>
          <ixy>0</ixy>
          <ixz>0</ixz>
          <iyy>0.01</iyy>
          <iyz>0</iyz>
          <izz>0.005</izz>
        </inertia>
      </inertial>
      
      <visual name="right_wheel_visual">
        <geometry>
          <cylinder><radius>0.1</radius><length>0.05</length></cylinder>
        </geometry>
        <material>
          <ambient>0.2 0.2 0.2 1</ambient>
          <diffuse>0.2 0.2 0.2 1</diffuse>
        </material>
      </visual>
      
      <collision name="right_wheel_collision">
        <geometry>
          <cylinder><radius>0.1</radius><length>0.05</length></cylinder>
        </geometry>
      </collision>
    </link>
    
    <!-- Joints connecting links -->
    <joint name="left_wheel_hinge" type="revolute">
      <parent>chassis</parent>
      <child>left_wheel</child>
      <pose>0.15 0.2 0 0 0 0</pose>
      <axis>
        <xyz>0 1 0</xyz>
        <limit>
          <lower>-1000</lower>
          <upper>1000</upper>
          <effort>10</effort>
          <velocity>10</velocity>
        </limit>
      </axis>
    </joint>
    
    <joint name="right_wheel_hinge" type="revolute">
      <parent>chassis</parent>
      <child>right_wheel</child>
      <pose>0.15 -0.2 0 0 0 0</pose>
      <axis>
        <xyz>0 1 0</xyz>
        <limit>
          <lower>-1000</lower>
          <upper>1000</upper>
          <effort>10</effort>
          <velocity>10</velocity>
        </limit>
      </axis>
    </joint>
  </model>
</sdf>
```

## Advanced SDF Features

### Sensor Modeling
SDF supports various sensor types with realistic parameters:

```xml
<!-- Camera sensor with realistic settings -->
<sensor name="front_camera" type="camera">
  <always_on>1</always_on>
  <update_rate>30</update_rate>
  <pose>0.2 0 0.1 0 0 0</pose>  <!-- Position forward and up -->
  <camera name="front_cam">
    <horizontal_fov>1.3962634015954636</horizontal_fov> <!-- 80 degrees -->
    <image>
      <width>640</width>
      <height>480</height>
      <format>R8G8B8</format>
    </image>
    <clip>
      <near>0.1</near>
      <far>30.0</far>
    </clip>
    <noise>
      <type>gaussian</type>
      <mean>0.0</mean>
      <stddev>0.007</stddev>
    </noise>
  </camera>
  <plugin filename="libgazebo_ros_camera.so" name="camera_controller">
    <ros>
      <namespace>camera</namespace>
      <remapping>~/image_raw:=image</remapping>
    </ros>
    <camera_name>front_camera</camera_name>
    <image_topic_name>image</image_topic_name>
    <camera_info_topic_name>camera_info</camera_info_topic_name>
    <frame_name>front_camera_frame</frame_name>
  </plugin>
</sensor>

<!-- LIDAR sensor -->
<sensor name="hokuyo" type="ray">
  <pose>0.15 0 0.2 0 0 0</pose>
  <ray>
    <scan>
      <horizontal>
        <samples>720</samples>
        <resolution>1</resolution>
        <min_angle>-1.570796</min_angle>  <!-- -90 degrees -->
        <max_angle>1.570796</max_angle>    <!-- 90 degrees -->
      </horizontal>
    </scan>
    <range>
      <min>0.10</min>
      <max>30.0</max>
      <resolution>0.01</resolution>
    </range>
  </ray>
  <plugin filename="libgazebo_ros_laser.so" name="laser_controller">
    <ros>
      <namespace>laser</namespace>
      <remapping>~/out:=scan</remapping>
    </ros>
    <frame_name>hokuyo_frame</frame_name>
  </plugin>
</sensor>

<!-- IMU sensor -->
<sensor name="imu" type="imu">
  <always_on>1</always_on>
  <update_rate>100</update_rate>
  <pose>0 0 0.1 0 0 0</pose>
  <imu>
    <angular_velocity>
      <x>
        <noise type="gaussian">
          <mean>0.0</mean>
          <stddev>2e-4</stddev>
        </noise>
      </x>
      <y>
        <noise type="gaussian">
          <mean>0.0</mean>
          <stddev>2e-4</stddev>
        </noise>
      </y>
      <z>
        <noise type="gaussian">
          <mean>0.0</mean>
          <stddev>2e-4</stddev>
        </noise>
      </z>
    </angular_velocity>
    <linear_acceleration>
      <x>
        <noise type="gaussian">
          <mean>0.0</mean>
          <stddev>1.7e-2</stddev>
        </noise>
      </x>
      <y>
        <noise type="gaussian">
          <mean>0.0</mean>
          <stddev>1.7e-2</stddev>
        </noise>
      </y>
      <z>
        <noise type="gaussian">
          <mean>0.0</mean>
          <stddev>1.7e-2</stddev>
        </noise>
      </z>
    </linear_acceleration>
  </imu>
</sensor>
```

### Joint Types and Actuation
Different joint types serve different purposes in robotic models:

```xml
<!-- Revolute joint (rotational) -->
<joint name="rotational_joint" type="revolute">
  <parent>link1</parent>
  <child>link2</child>
  <axis>
    <xyz>0 0 1</xyz>
    <limit>
      <lower>-1.57</lower>  <!-- -90 degrees -->
      <upper>1.57</upper>   <!-- 90 degrees -->
      <effort>10</effort>
      <velocity>1</velocity>
    </limit>
  </axis>
  <dynamics>
    <damping>0.1</damping>
    <friction>0.0</friction>
  </dynamics>
</joint>

<!-- Prismatic joint (linear) -->
<joint name="linear_joint" type="prismatic">
  <parent>base_link</parent>
  <child>slider_link</child>
  <axis>
    <xyz>1 0 0</xyz>  <!-- Move along X-axis -->
    <limit>
      <lower>-0.5</lower>
      <upper>0.5</upper>
      <effort>50</effort>
      <velocity>0.5</velocity>
    </limit>
  </axis>
</joint>

<!-- Fixed joint (no movement) -->
<joint name="fixed_joint" type="fixed">
  <parent>base_link</parent>
  <child>sensor_mount</child>
</joint>

<!-- Continuous joint (unlimited rotation) -->
<joint name="continuous_joint" type="continuous">
  <parent>chassis</parent>
  <child>rotary_sensor</child>
  <axis>
    <xyz>0 0 1</xyz>
    <limit>
      <effort>5</effort>
      <velocity>2</velocity>
    </limit>
  </axis>
</joint>
```

### Material and Visual Properties
Advanced visual modeling for realistic rendering:

```xml
<!-- Complex material with PBR properties -->
<visual name="pbr_material_visual">
  <geometry>
    <mesh><uri>model://my_robot/meshes/part.dae</uri></mesh>
  </geometry>
  <material>
    <script>
      <uri>file://media/materials/scripts/gazebo.material</uri>
      <name>Gazebo/Grey</name>
    </script>
    <!-- PBR material definition -->
    <pbr>
      <metal>
        <albedo_map>model://my_robot/materials/textures/albedo.png</albedo_map>
        <normal_map>model://my_robot/materials/textures/normal.png</normal_map>
        <metalness_map>model://my_robot/materials/textures/metalness.png</metalness_map>
        <roughness_map>model://my_robot/materials/textures/roughness.png</roughness_map>
      </metal>
    </pbr>
  </material>
</visual>

<!-- Transparent visual -->
<visual name="transparent_visual">
  <geometry>
    <box><size>0.1 0.1 0.1</size></box>
  </geometry>
  <material>
    <ambient>0 0 1 0.5</ambient>  <!-- Blue with 50% transparency -->
    <diffuse>0 0 1 0.5</diffuse>
    <specular>0.5 0.5 1 0.5</specular>
  </material>
</visual>
```

## Physics Configuration and Optimization

### Inertial Properties
Accurate inertial properties are crucial for realistic physics simulation:

```xml
<!-- Properly configured inertial properties -->
<link name="accurate_link">
  <!-- For a box-shaped object -->
  <inertial>
    <mass>2.0</mass>
    <!-- Calculate moments of inertia for box: Ixx=1/12*m*(h²+d²) -->
    <inertia>
      <ixx>0.0417</ixx>  <!-- 1/12 * 2.0 * (0.3² + 0.2²) -->
      <ixy>0</ixy>
      <ixz>0</ixz>
      <iyy>0.0833</iyy>  <!-- 1/12 * 2.0 * (0.4² + 0.2²) -->
      <iyz>0</iyz>
      <izz>0.125</izz>   <!-- 1/12 * 2.0 * (0.4² + 0.3²) -->
    </inertia>
  </inertial>
</link>

<!-- For a cylinder -->
<link name="cylinder_link">
  <inertial>
    <mass>0.5</mass>
    <inertia>
      <ixx>0.0025</ixx>  <!-- 1/4*m*r² + 1/12*m*h² for cylinder -->
      <ixy>0</ixy>
      <ixz>0</ixz>
      <iyy>0.0025</iyy>
      <iyz>0</iyz>
      <izz>0.00125</izz> <!-- 1/2*m*r² -->
    </inertia>
  </inertial>
</link>
```

### Collision Optimization
Efficient collision geometry for performance:

```xml
<!-- Use simple collision shapes when possible -->
<link name="optimized_link">
  <!-- Visual can be complex -->
  <visual name="complex_visual">
    <geometry>
      <mesh><uri>model://robot/meshes/complex_shape.stl</uri></mesh>
    </geometry>
  </visual>
  
  <!-- But collision can be simplified -->
  <collision name="simplified_collision">
    <geometry>
      <!-- Use bounding box instead of complex mesh -->
      <box><size>0.5 0.3 0.2</size></box>
    </geometry>
    <!-- Add surface properties -->
    <surface>
      <friction>
        <ode>
          <mu>0.5</mu>
          <mu2>0.5</mu2>
        </ode>
        <torsion>
          <coefficient>0.1</coefficient>
        </torsion>
      </friction>
      <bounce>
        <restitution_coefficient>0.1</restitution_coefficient>
        <threshold>1.0</threshold>
      </bounce>
      <contact>
        <ode>
          <soft_cfm>0</soft_cfm>
          <soft_erp>0.2</soft_erp>
          <kp>1e+10</kp>
          <kd>1</kd>
          <max_vel>1</max_vel>
          <min_depth>0.001</min_depth>
        </ode>
      </contact>
    </surface>
  </collision>
</link>
```

## Advanced Modeling Techniques

### Model Composition and Includes
Reuse and organize complex models:

```xml
<!-- Parent model that includes other models -->
<sdf version="1.6">
  <model name="complete_robot">
    <!-- Include a pre-built model -->
    <include>
      <uri>model://wheel_model</uri>
      <name>left_front_wheel</name>
      <pose>0.2 0.15 0 0 0 0</pose>
    </include>
    
    <include>
      <uri>model://wheel_model</uri>
      <name>right_front_wheel</name>
      <pose>0.2 -0.15 0 0 0 0</pose>
    </include>
    
    <!-- Include sensor model -->
    <include>
      <uri>model://lidar_sensor</uri>
      <name>main_lidar</name>
      <pose>0 0 0.3 0 0 0</pose>
    </include>
    
    <!-- Add custom links -->
    <link name="custom_chassis">
      <!-- Chassis definition -->
    </link>
  </model>
</sdf>
```

### Plugins for Advanced Functionality
Extend model capabilities with plugins:

```xml
<!-- Control plugin for differential drive -->
<model name="diff_drive_robot">
  <!-- Links and joints defined above -->
  
  <!-- Add control plugin -->
  <plugin filename="libgazebo_ros_diff_drive.so" name="diff_drive_controller">
    <left_joint>left_wheel_hinge</left_joint>
    <right_joint>right_wheel_hinge</right_joint>
    <wheel_separation>0.3</wheel_separation>
    <wheel_diameter>0.2</wheel_diameter>
    <torque>5</torque>
    <commandTopic>cmd_vel</commandTopic>
    <odometryTopic>odom</odometryTopic>
    <odometryFrame>odom</odometryFrame>
    <robotBaseFrame>chassis</robotBaseFrame>
    <publishOdomTF>true</publishOdomTF>
    <publishWheelTF>true</publishWheelTF>
    <publishWheelJointState>true</publishWheelJointState>
  </plugin>
  
  <!-- Joint state publisher -->
  <plugin filename="libgazebo_ros_joint_state_publisher.so" name="joint_state_publisher">
    <joint_name>left_wheel_hinge, right_wheel_hinge</joint_name>
    <update_rate>30</update_rate>
    <topic>joint_states</topic>
  </plugin>
</model>
```

### SDF Macros and Reusability
Create reusable components:

```xml
<!-- SDF macro for creating wheels (this would typically be in a separate file) -->
<model name="wheel_macro">
  <link name="wheel">
    <inertial>
      <mass>{wheel_mass}</mass>
      <inertia>
        <ixx>{ixx}</ixx>
        <ixy>0</ixy>
        <ixz>0</ixz>
        <iyy>{iyy}</iyy>
        <iyz>0</iyz>
        <izz>{izz}</izz>
      </inertia>
    </inertial>
    <visual name="wheel_visual">
      <geometry>
        <cylinder><radius>{radius}</radius><length>{width}</length></cylinder>
      </geometry>
    </visual>
    <collision name="wheel_collision">
      <geometry>
        <cylinder><radius>{radius}</radius><length>{width}</length></cylinder>
      </geometry>
    </collision>
  </link>
</model>
```

## SDF Validation and Best Practices

### Model Validation Checklist
Before using an SDF model, validate it with these checks:

1. **Inertial Properties**: Verify masses and inertias are realistic
2. **Collision Geometry**: Ensure collision shapes match visual geometry appropriately
3. **Joint Limits**: Check that joint limits are properly defined
4. **Pose Relationships**: Verify that link poses are correctly positioned
5. **Plugin Configuration**: Ensure plugins are properly configured and will load

### Performance Optimization Tips
1. **Simplify Collision Geometry**: Use basic shapes where possible
2. **Reduce Mesh Complexity**: Use lower-poly meshes for collision
3. **Optimize Update Rates**: Set appropriate rates for sensors
4. **Use Spatial Hashing**: Enable collision acceleration structures
5. **Limit Joint Constraints**: Only add constraints that are necessary

### Debugging SDF Models
Common SDF debugging techniques:

```xml
<!-- Add debugging visualizations -->
<visual name="debug_visual" >
  <cast_shadows>false</cast_shadows>
  <geometry>
    <box><size>0.01 0.01 0.01</size></box>
  </geometry>
  <material>
    <ambient>1 0 0 1</ambient>
    <diffuse>1 0 0 1</diffuse>
  </material>
</visual>
```

## Converting Other Formats to SDF

### URDF to SDF Conversion
While Gazebo can load URDF directly, you can also convert to SDF:

```bash
# Convert URDF to SDF
gz sdf -p robot.urdf > robot.sdf

# Convert to specific SDF version
gz sdf -p --version 1.6 robot.urdf > robot.sdf
```

### Example URDF to SDF Equivalent

**URDF:**
```xml
<link name="base_link">
  <visual>
    <geometry>
      <box size="0.5 0.3 0.15"/>
    </geometry>
  </visual>
  <collision>
    <geometry>
      <box size="0.5 0.3 0.15"/>
    </geometry>
  </collision>
  <inertial>
    <mass value="5.0"/>
    <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.2"/>
  </inertial>
</link>
```

**SDF:**
```xml
<link name="base_link">
  <visual name="visual">
    <geometry>
      <box><size>0.5 0.3 0.15</size></box>
    </geometry>
  </visual>
  <collision name="collision">
    <geometry>
      <box><size>0.5 0.3 0.15</size></box>
    </geometry>
  </collision>
  <inertial>
    <mass>5.0</mass>
    <inertia>
      <ixx>0.1</ixx>
      <ixy>0</ixy>
      <ixz>0</ixz>
      <iyy>0.1</iyy>
      <iyz>0</iyz>
      <izz>0.2</izz>
    </inertia>
  </inertial>
</link>
```

## Hands-On Exercise
Create a complete SDF model of a simple mobile robot with:
1. A chassis with proper inertial properties
2. Four wheels with appropriate joints
3. At least two sensors (camera and LIDAR)
4. Proper material definitions
5. Control plugins for movement

Validate your model by loading it in Gazebo and testing its physics properties.