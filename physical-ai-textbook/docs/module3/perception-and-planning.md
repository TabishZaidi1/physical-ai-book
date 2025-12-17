# Perception and Planning with Isaac

## Overview
This section explores how NVIDIA Isaac integrates perception and planning systems to create intelligent robotic behaviors. We'll cover the integration of AI-powered perception with sophisticated planning algorithms to enable robots to interact intelligently with their environment.

## Perception-Planning Integration Architecture

### System Architecture Overview

The Isaac perception-planning system integrates multiple components to create intelligent robotic behavior:

```
┌─────────────────────────────────────────────────────────────┐
│                High-Level Planner                           │
│  (Task Planning, Path Planning, Motion Planning)           │
├─────────────────────────────────────────────────────────────┤
│                Perception-Planning Bridge                   │
│  (Sensor Fusion, State Estimation, Action Selection)       │
├─────────────────────────────────────────────────────────────┤
│            AI-Powered Perception System                     │
│  (Object Detection, Semantic Segmentation, Depth Est.)     │
├─────────────────────────────────────────────────────────────┤
│              Isaac ROS Integration                          │
│  (Sensors, Communication, Hardware Abstraction)            │
├─────────────────────────────────────────────────────────────┤
│              Robot Control System                           │
│  (Actuators, Motors, Feedback Control)                     │
└─────────────────────────────────────────────────────────────┘
```

### Key Integration Points

1. **Sensor Data Fusion**: Combining multiple sensor modalities
2. **State Estimation**: Maintaining accurate world state
3. **Action Selection**: Choosing appropriate actions based on perception
4. **Execution Monitoring**: Tracking plan execution and adapting as needed

## AI-Powered Perception Systems

### Object Detection and Recognition

```python
import torch
import numpy as np
from isaac_ros.object_detection import ObjectDetector
from geometry_msgs.msg import PoseArray, Point
from vision_msgs.msg import Detection2DArray, ObjectHypothesisWithPose

class IsaacObjectPerception:
    """AI-powered object perception system using Isaac ROS"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        
        # Initialize Isaac ROS object detection nodes
        self.detector = self._initialize_detector()
        
        # Object tracking and identification
        self.object_tracker = ObjectTracker(
            max_objects=config.get('max_tracked_objects', 50),
            tracking_threshold=config.get('tracking_threshold', 0.3)
        )
        
        # Semantic understanding
        self.semantic_interpreter = SemanticInterpreter()
    
    def _initialize_detector(self):
        """Initialize Isaac ROS object detection pipeline"""
        # Isaac ROS provides optimized detection models
        detector_config = {
            'model_path': self.config['model_path'],
            'input_shape': self.config['input_shape'],
            'confidence_threshold': self.config['confidence_threshold'],
            'nms_threshold': self.config['nms_threshold'],
            'use_tensor_rt': True
        }
        
        # Create Isaac ROS detection node
        return ObjectDetector(detector_config)
    
    def process_scene(self, image_msg, camera_info):
        """Process a scene to detect and understand objects"""
        # Run object detection using Isaac ROS optimized pipeline
        detections = self.detector.detect(image_msg)
        
        # Enhance detections with tracking
        tracked_objects = self.object_tracker.update(detections)
        
        # Interpret semantic meaning
        semantic_scene = self.semantic_interpreter.interpret(
            tracked_objects, camera_info
        )
        
        return semantic_scene
    
    def get_object_pose(self, object_name, camera_frame="camera_rgb_optical_frame"):
        """Get the 3D pose of a detected object"""
        # Use stereo vision or depth data to get 3D position
        object_2d = self.object_tracker.get_latest_detection(object_name)
        if object_2d:
            # Convert 2D detection to 3D using depth information
            depth = self.get_depth_at_point(object_2d.center_x, object_2d.center_y)
            pose_3d = self._convert_2d_to_3d(
                object_2d.center_x, object_2d.center_y, depth, camera_frame
            )
            return pose_3d
        return None

class ObjectTracker:
    """Track objects across multiple frames"""
    
    def __init__(self, max_objects=50, tracking_threshold=0.3):
        self.max_objects = max_objects
        self.tracking_threshold = tracking_threshold
        self.tracked_objects = {}  # Dict of object_id: [history of detections]
        self.next_object_id = 0
    
    def update(self, new_detections):
        """Update tracked objects with new detections"""
        # Associate new detections with existing tracks
        updated_tracks = {}
        
        for detection in new_detections:
            # Find best matching existing track
            best_match_id = self._find_best_match(detection)
            
            if best_match_id is not None and best_match_id in self.tracked_objects:
                # Update existing track
                self.tracked_objects[best_match_id].append(detection)
                updated_tracks[best_match_id] = self.tracked_objects[best_match_id]
            else:
                # Create new track
                new_id = self.next_object_id
                self.tracked_objects[new_id] = [detection]
                updated_tracks[new_id] = [detection]
                self.next_object_id += 1
                
                # Remove old tracks if too many
                if len(self.tracked_objects) > self.max_objects:
                    oldest_id = min(self.tracked_objects.keys())
                    del self.tracked_objects[oldest_id]
        
        # Update tracked objects dict
        self.tracked_objects = updated_tracks
        
        return self._format_detections_for_planning()
    
    def _find_best_match(self, detection):
        """Find the best matching existing track for a detection"""
        best_id = None
        best_similarity = 0
        
        for obj_id, track_history in self.tracked_objects.items():
            if len(track_history) > 0:
                last_detection = track_history[-1]
                similarity = self._calculate_similarity(detection, last_detection)
                
                if similarity > best_similarity and similarity > self.tracking_threshold:
                    best_similarity = similarity
                    best_id = obj_id
        
        return best_id
    
    def _calculate_similarity(self, det1, det2):
        """Calculate similarity between two detections"""
        # Calculate IoU (Intersection over Union)
        x1, y1, x2, y2 = det1.bbox.xmin, det1.bbox.ymin, det1.bbox.xmax, det1.bbox.ymax
        x3, y3, x4, y4 = det2.bbox.xmin, det2.bbox.ymin, det2.bbox.xmax, det2.bbox.ymax
        
        # Calculate intersection
        inter_x1 = max(x1, x3)
        inter_y1 = max(y1, y3)
        inter_x2 = min(x2, x4)
        inter_y2 = min(y2, y4)
        
        if inter_x2 > inter_x1 and inter_y2 > inter_y1:
            inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
            area1 = (x2 - x1) * (y2 - y1)
            area2 = (x4 - x3) * (y4 - y3)
            union_area = area1 + area2 - inter_area
            
            if union_area > 0:
                return inter_area / union_area
        
        return 0  # No intersection

class SemanticInterpreter:
    """Interpret semantic meaning from object detections"""
    
    def __init__(self):
        self.object_relationships = {}
        self.spatial_context = {}
    
    def interpret(self, objects, camera_info):
        """Interpret semantic scene from detected objects"""
        scene_description = {
            'objects': [],
            'relationships': [],
            'spatial_context': {}
        }
        
        # Process each detected object
        for obj_id, obj_history in objects.items():
            if len(obj_history) > 0:
                latest_detection = obj_history[-1]
                
                # Get 3D position if available
                obj_3d_pos = self._get_3d_position(latest_detection, camera_info)
                
                # Classify object type and properties
                obj_info = {
                    'id': obj_id,
                    'class': latest_detection.results[0].id if latest_detection.results else 'unknown',
                    'confidence': latest_detection.results[0].score if latest_detection.results else 0.0,
                    'position': obj_3d_pos,
                    'bbox': latest_detection.bbox,
                    'properties': self._infer_properties(latest_detection)
                }
                
                scene_description['objects'].append(obj_info)
        
        # Analyze relationships between objects
        scene_description['relationships'] = self._analyze_relationships(
            scene_description['objects']
        )
        
        # Determine spatial context
        scene_description['spatial_context'] = self._analyze_spatial_context(
            scene_description['objects']
        )
        
        return scene_description
    
    def _get_3d_position(self, detection, camera_info):
        """Convert 2D detection to 3D position using camera parameters"""
        # This would use Isaac ROS stereo or depth data
        # For now, return a placeholder
        return {'x': 0.0, 'y': 0.0, 'z': 0.0}
    
    def _infer_properties(self, detection):
        """Infer object properties from detection"""
        # Based on class, size, location, etc.
        properties = {}
        
        # Example: infer graspability for objects
        if detection.bbox.size_x * detection.bbox.size_y > 0.01:  # Size threshold
            properties['graspable'] = True
            properties['estimated_weight'] = self._estimate_weight(detection)
        
        return properties
    
    def _analyze_relationships(self, objects):
        """Analyze spatial and semantic relationships"""
        relationships = []
        
        for i, obj1 in enumerate(objects):
            for j, obj2 in enumerate(objects[i+1:], i+1):
                # Calculate spatial relationships
                dist = self._calculate_distance(
                    obj1['position'], obj2['position']
                )
                
                if dist < 0.5:  # Within 50cm
                    relationships.append({
                        'objects': [obj1['id'], obj2['id']],
                        'type': 'near',
                        'distance': dist
                    })
                
                # Analyze support relationships (e.g., object on table)
                if self._is_supported(obj1, obj2):
                    relationships.append({
                        'objects': [obj1['id'], obj2['id']],
                        'type': 'on',
                        'supporter': obj2['id'],
                        'supported': obj1['id']
                    })
        
        return relationships
    
    def _calculate_distance(self, pos1, pos2):
        """Calculate distance between two 3D positions"""
        dx = pos1['x'] - pos2['x']
        dy = pos1['y'] - pos2['y']
        dz = pos1['z'] - pos2['z']
        return np.sqrt(dx*dx + dy*dy + dz*dz)
    
    def _is_supported(self, obj1, obj2):
        """Check if object1 is supported by object2"""
        # Check if obj1 is above obj2 and close horizontally
        vertical_distance = obj1['position']['z'] - obj2['position']['z']
        horizontal_distance = np.sqrt(
            (obj1['position']['x'] - obj2['position']['x'])**2 +
            (obj1['position']['y'] - obj2['position']['y'])**2
        )
        
        return (vertical_distance > 0 and vertical_distance < 0.05 and 
                horizontal_distance < 0.1)

def create_object_perception_config():
    """Create configuration for object perception system"""
    return {
        'model_path': '/path/to/trt_model.plan',
        'input_shape': [3, 640, 640],
        'confidence_threshold': 0.5,
        'nms_threshold': 0.4,
        'max_tracked_objects': 100,
        'tracking_threshold': 0.3
    }
```

### Semantic Segmentation Integration

```python
import torch
import torch.nn.functional as F
import numpy as np
from isaac_ros.segmentation import SemanticSegmentation
        
class SemanticSceneUnderstanding:
    """Semantic scene understanding using segmentation"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        
        # Initialize semantic segmentation model
        self.segmentation_model = self._load_segmentation_model()
        
        # Class mapping for robotics-specific categories
        self.robotics_classes = {
            0: 'background',
            1: 'obstacle', 
            2: 'traversable',
            3: 'graspable_object',
            4: 'manipulation_surface',
            5: 'person'
        }
        
        # Navigation space analysis
        self.navigation_analyzer = NavigationSpaceAnalyzer()
    
    def _load_segmentation_model(self):
        """Load Isaac ROS optimized segmentation model"""
        # Use Isaac ROS segmentation pipeline
        seg_config = {
            'model_path': self.config['seg_model_path'],
            'input_shape': self.config['input_shape'],
            'use_tensor_rt': True,
            'post_processing': True
        }
        
        return SemanticSegmentation(seg_config)
    
    def analyze_scene(self, image_msg, depth_msg):
        """Analyze scene using semantic segmentation"""
        # Run segmentation
        segmentation_mask = self.segmentation_model.segment(image_msg)
        
        # Analyze different semantic regions
        scene_analysis = {
            'traversable_areas': self._find_traversable_areas(segmentation_mask),
            'obstacle_regions': self._find_obstacle_regions(segmentation_mask),
            'manipulation_surfaces': self._find_manipulation_surfaces(segmentation_mask),
            'graspable_objects': self._find_graspable_objects(segmentation_mask),
            'navigable_ways': self._find_navigable_ways(segmentation_mask, depth_msg)
        }
        
        return scene_analysis
    
    def _find_traversable_areas(self, mask):
        """Find areas that are safe for robot navigation"""
        traversable_mask = (mask == 2).float()  # Class 2 = traversable
        
        # Get traversable regions with connectivity
        regions = self._find_connected_components(traversable_mask)
        
        traversable_areas = []
        for region in regions:
            if region['area'] > self.config.get('min_traversable_area', 100):
                traversable_areas.append({
                    'center': region['center'],
                    'area': region['area'],
                    'contour': region['contour']
                })
        
        return traversable_areas
    
    def _find_obstacle_regions(self, mask):
        """Find obstacle regions in the scene"""
        obstacle_mask = (mask == 1).float()  # Class 1 = obstacle
        
        # Find connected obstacle regions
        obstacle_regions = self._find_connected_components(obstacle_mask)
        
        obstacles = []
        for region in obstacle_regions:
            obstacles.append({
                'center': region['center'],
                'area': region['area'],
                'bbox': region['bbox'],
                'is_dynamic': self._is_dynamic_obstacle(region)
            })
        
        return obstacles
    
    def _find_manipulation_surfaces(self, mask):
        """Find surfaces suitable for manipulation tasks"""
        surface_mask = (mask == 4).float()  # Class 4 = manipulation surface
        
        surfaces = self._find_connected_components(surface_mask)
        
        manipulation_surfaces = []
        for surface in surfaces:
            if surface['area'] > self.config.get('min_surface_area', 500):
                manipulation_surfaces.append({
                    'center': surface['center'],
                    'area': surface['area'],
                    'pose': self._estimate_surface_pose(surface)
                })
        
        return manipulation_surfaces
    
    def _find_graspable_objects(self, mask):
        """Find objects that can be grasped"""
        graspable_mask = (mask == 3).float()  # Class 3 = graspable object
        
        objects = self._find_connected_components(graspable_mask)
        
        graspable_objects = []
        for obj in objects:
            if (obj['area'] > self.config.get('min_object_area', 50) and 
                obj['area'] < self.config.get('max_object_area', 5000)):
                graspable_objects.append({
                    'center': obj['center'],
                    'area': obj['area'],
                    'bbox': obj['bbox'],
                    'potential_grasps': self._find_grasp_points(obj)
                })
        
        return graspable_objects
    
    def _find_connected_components(self, mask):
        """Find connected components in a binary mask"""
        # Convert to numpy for processing
        mask_np = mask.cpu().numpy()
        
        # Use scikit-image or similar to find connected components
        from scipy.ndimage import label
        
        labeled_array, num_features = label(mask_np)
        
        components = []
        for i in range(1, num_features + 1):
            # Get region properties
            region_mask = (labeled_array == i)
            y_coords, x_coords = np.where(region_mask)
            
            center_y = np.mean(y_coords)
            center_x = np.mean(x_coords)
            area = len(y_coords)
            
            bbox = {
                'xmin': int(np.min(x_coords)),
                'ymin': int(np.min(y_coords)),
                'xmax': int(np.max(x_coords)),
                'ymax': int(np.max(y_coords))
            }
            
            components.append({
                'center': (center_x, center_y),
                'area': area,
                'bbox': bbox,
                'contour': self._find_contour(region_mask)
            })
        
        return components
    
    def _find_grasp_points(self, obj_region):
        """Find potential grasp points for an object"""
        # Analyze object shape to find good grasp points
        # This could use geometric analysis, CNN-based grasp detection, etc.
        center_x, center_y = obj_region['center']
        
        # For now, return simple grasp points around the center
        grasp_points = [
            {'x': center_x - 10, 'y': center_y, 'quality': 0.8},
            {'x': center_x + 10, 'y': center_y, 'quality': 0.8},
            {'x': center_x, 'y': center_y - 10, 'quality': 0.7},
            {'x': center_x, 'y': center_y + 10, 'quality': 0.7}
        ]
        
        return grasp_points

class NavigationSpaceAnalyzer:
    """Analyze navigable space from semantic segmentation"""
    
    def __init__(self):
        self.cost_map = None
        self.occupancy_grid = None
    
    def analyze_navigation_space(self, semantic_mask, depth_data):
        """Analyze space for navigation planning"""
        # Create cost map based on semantic segmentation
        cost_map = self._create_cost_map(semantic_mask, depth_data)
        
        # Find navigable regions
        navigable_regions = self._find_navigable_regions(cost_map)
        
        # Generate navigation paths
        navigation_paths = self._generate_navigation_paths(navigable_regions)
        
        return {
            'cost_map': cost_map,
            'navigable_regions': navigable_regions,
            'navigation_paths': navigation_paths
        }
    
    def _create_cost_map(self, semantic_mask, depth_data):
        """Create cost map for path planning"""
        # Assign costs based on semantic classes
        cost_map = np.ones_like(semantic_mask, dtype=np.float32)
        
        # High cost for obstacles
        cost_map[semantic_mask == 1] = 100.0  # Obstacles
        
        # Low cost for traversable areas
        cost_map[semantic_mask == 2] = 1.0   # Traversable
        
        # Medium cost for uncertain areas
        cost_map[semantic_mask == 0] = 50.0  # Background/unknown
        
        # Increase cost based on depth/height
        if depth_data is not None:
            height_cost = np.clip(depth_data / 0.3, 0, 10)  # Scale height to cost
            cost_map = np.maximum(cost_map, height_cost)
        
        return cost_map
    
    def _find_navigable_regions(self, cost_map):
        """Find regions suitable for navigation"""
        navigable_mask = (cost_map < 10.0)  # Regions with low cost
        
        # Find connected navigable regions
        regions = self._find_connected_components(navigable_mask.astype(np.uint8))
        
        return regions

def create_semantic_analysis_config():
    """Configuration for semantic scene understanding"""
    return {
        'seg_model_path': '/path/to/semantic_seg_model.plan',
        'input_shape': [3, 640, 480],
        'min_traversable_area': 100,
        'min_surface_area': 500,
        'min_object_area': 50,
        'max_object_area': 5000
    }
```

## Planning Systems Integration

### Motion Planning with Perception Feedback

```python
import numpy as np
import torch
from scipy.spatial import distance
from collections import deque

class PerceptionAwareMotionPlanner:
    """Motion planner that incorporates perception feedback"""
    
    def __init__(self, config):
        self.config = config
        self.planning_space = config.get('planning_space', 'cartesian')
        
        # Motion planner (e.g., RRT, PRM, CHOMP)
        self.motion_planner = self._initialize_motion_planner()
        
        # Collision checking with dynamic obstacles
        self.collision_checker = DynamicCollisionChecker()
        
        # Trajectory optimization
        self.trajectory_optimizer = TrajectoryOptimizer()
        
        # Planning context (current world state)
        self.planning_context = {
            'robot_state': None,
            'object_positions': {},
            'obstacle_positions': {},
            'navigable_areas': [],
            'recent_detections': deque(maxlen=10)
        }
    
    def _initialize_motion_planner(self):
        """Initialize motion planning algorithm"""
        planner_type = self.config.get('planner_type', 'rrt')
        
        if planner_type == 'rrt':
            return RRTPlanner(
                start_state=self.config.get('start_state'),
                goal_state=self.config.get('goal_state'),
                workspace_bounds=self.config.get('workspace_bounds')
            )
        elif planner_type == 'prm':
            return PRMPlanner()
        elif planner_type == 'chomp':
            return CHOMPPlanner()
        else:
            raise ValueError(f"Unknown planner type: {planner_type}")
    
    def plan_motion(self, goal_pose, current_scene_analysis):
        """Plan motion task based on current perception"""
        # Update planning context with current scene
        self._update_planning_context(current_scene_analysis)
        
        # Check if goal is reachable
        if not self._is_goal_reachable(goal_pose):
            return self._handle_unreachable_goal(goal_pose)
        
        # Plan path considering dynamic obstacles
        try:
            trajectory = self.motion_planner.plan(
                start_state=self.planning_context['robot_state'],
                goal_state=goal_pose,
                obstacles=self.planning_context['obstacle_positions'],
                valid_regions=self.planning_context['navigable_areas']
            )
            
            # Optimize trajectory
            optimized_trajectory = self.trajectory_optimizer.optimize(
                trajectory,
                self.planning_context
            )
            
            return optimized_trajectory
            
        except PlanningException:
            # Try alternative planning approach
            return self._fallback_planning(goal_pose)
    
    def _update_planning_context(self, scene_analysis):
        """Update planning context with new perception data"""
        # Update robot state
        self.planning_context['robot_state'] = self._get_robot_state()
        
        # Update object positions
        for obj in scene_analysis.get('objects', []):
            self.planning_context['object_positions'][obj['id']] = obj['position']
        
        # Update obstacle positions
        self.planning_context['obstacle_positions'] = self._extract_obstacles(
            scene_analysis
        )
        
        # Update navigable areas
        self.planning_context['navigable_areas'] = scene_analysis.get(
            'traversable_areas', []
        )
        
        # Store detection for temporal consistency
        self.planning_context['recent_detections'].append(scene_analysis)
    
    def _extract_obstacles(self, scene_analysis):
        """Extract obstacles from scene analysis"""
        obstacles = {}
        
        # Add static obstacles
        for obstacle in scene_analysis.get('obstacle_regions', []):
            obstacles[f"static_{obstacle['center'][0]}_{obstacle['center'][1]}"] = {
                'type': 'static',
                'position': [obstacle['center'][0], obstacle['center'][1]],
                'size': obstacle['area']
            }
        
        # Add dynamic obstacles
        for obj in scene_analysis.get('objects', []):
            if obj.get('class') == 'person' or obj.get('properties', {}).get('movable', True):
                obstacles[f"dynamic_{obj['id']}"] = {
                    'type': 'dynamic',
                    'position': obj['position'],
                    'velocity': self._estimate_velocity(obj['id']),
                    'predicted_path': self._predict_path(obj['id'])
                }
        
        return obstacles
    
    def _is_goal_reachable(self, goal_pose):
        """Check if goal is reachable given current obstacles"""
        # Check if goal is in navigable area
        goal_in_navigable = any(
            self._point_in_region(goal_pose, region)
            for region in self.planning_context['navigable_areas']
        )
        
        if not goal_in_navigable:
            return False
        
        # Check collision-free path to goal
        return not self.collision_checker.check_collision(
            start=self.planning_context['robot_state'],
            goal=goal_pose,
            obstacles=self.planning_context['obstacle_positions']
        )
    
    def _point_in_region(self, point, region):
        """Check if a point is within a navigable region"""
        # Simplified: check if point is within region's bounding box
        if 'bbox' in region:
            bbox = region['bbox']
            return (bbox['xmin'] <= point[0] <= bbox['xmax'] and 
                    bbox['ymin'] <= point[1] <= bbox['ymax'])
        
        # If no bounding box, use center and area as proxy
        if 'center' in region and 'area' in region:
            center = region['center']
            distance_to_center = np.linalg.norm(
                np.array(point[:2]) - np.array(center)
            )
            # Approximate region radius from area
            radius = np.sqrt(region['area'] / np.pi) * 0.5
            return distance_to_center <= radius
        
        return False
    
    def _estimate_velocity(self, obj_id):
        """Estimate velocity of a dynamic object"""
        # Use recent detection history to estimate velocity
        if len(self.planning_context['recent_detections']) < 2:
            return [0.0, 0.0]
        
        # Get positions from last two detections
        prev_pos = None
        for detection in reversed(self.planning_context['recent_detections']):
            for obj in detection.get('objects', []):
                if obj['id'] == obj_id:
                    prev_pos = obj['position']
                    break
            if prev_pos:
                break
        
        if prev_pos:
            current_pos = self.planning_context['object_positions'].get(obj_id)
            if current_pos:
                time_diff = 0.1  # Assuming 10Hz detection rate
                vel_x = (current_pos['x'] - prev_pos['x']) / time_diff
                vel_y = (current_pos['y'] - prev_pos['y']) / time_diff
                return [vel_x, vel_y]
        
        return [0.0, 0.0]
    
    def _predict_path(self, obj_id):
        """Predict future path of a dynamic object"""
        velocity = self._estimate_velocity(obj_id)
        current_pos = self.planning_context['object_positions'].get(obj_id, {'x': 0, 'y': 0})
        
        # Simple linear prediction
        prediction_horizon = 5  # Predict 5 steps ahead
        dt = 0.1  # 0.1 second intervals
        path = []
        
        for i in range(prediction_horizon):
            future_x = current_pos['x'] + velocity[0] * dt * i
            future_y = current_pos['y'] + velocity[1] * dt * i
            path.append([future_x, future_y])
        
        return path
    
    def _get_robot_state(self):
        """Get current robot state"""
        # This would interface with robot state publisher
        return [0.0, 0.0, 0.0]  # x, y, theta
    
    def _handle_unreachable_goal(self, goal_pose):
        """Handle unreachable goal scenario"""
        # Find closest reachable position
        reachable_pos = self._find_closest_reachable(goal_pose)
        
        if reachable_pos is not None:
            return self.plan_motion(reachable_pos, self.planning_context)
        
        raise PlanningException("No path found to goal or nearby position")
    
    def _find_closest_reachable(self, goal_pose):
        """Find closest reachable position near goal"""
        # Sample positions around goal
        search_radius = 1.0
        num_samples = 20
        
        for r in np.linspace(0.1, search_radius, 5):
            for angle in np.linspace(0, 2*np.pi, int(num_samples * r)):
                sample_x = goal_pose[0] + r * np.cos(angle)
                sample_y = goal_pose[1] + r * np.sin(angle)
                sample_pose = [sample_x, sample_y, goal_pose[2]]
                
                if self._is_goal_reachable(sample_pose):
                    return sample_pose
        
        return None
    
    def _fallback_planning(self, goal_pose):
        """Fallback planning method"""
        # Try different planning approach
        if self.config.get('enable_fallback', False):
            # Use simpler planner or wider collision margins
            simple_planner = SimplePointToPointPlanner()
            return simple_planner.plan(
                start=self.planning_context['robot_state'],
                goal=goal_pose
            )
        
        raise PlanningException("Primary and fallback planning failed")

class MotionPrimitivePlanner:
    """Planning using motion primitives based on perception"""
    
    def __init__(self, config):
        self.config = config
        self.motion_primitives = self._load_motion_primitives()
    
    def _load_motion_primitives(self):
        """Load pre-defined motion primitives"""
        # Motion primitives for different scenarios
        primitives = {
            'approach_object': {
                'type': 'approach',
                'parameters': {'approach_distance': 0.1, 'approach_angle': 'front'},
                'preconditions': ['object_detected', 'graspable_object'],
                'effects': ['object_approached']
            },
            'grasp_object': {
                'type': 'grasp',
                'parameters': {'grip_width': 'auto', 'force': 'medium'},
                'preconditions': ['object_approached', 'gripper_open'],
                'effects': ['object_grasped']
            },
            'move_to_location': {
                'type': 'navigate',
                'parameters': {'goal_tolerance': 0.05},
                'preconditions': ['object_grasped'],
                'effects': ['object_moved']
            },
            'place_object': {
                'type': 'place',
                'parameters': {'release_height': 0.02},
                'preconditions': ['at_place_location', 'object_grasped'],
                'effects': ['object_placed']
            }
        }
        return primitives
    
    def select_primitive(self, task, current_state, scene_analysis):
        """Select appropriate motion primitive based on task and state"""
        for primitive_name, primitive in self.motion_primitives.items():
            if self._satisfies_preconditions(primitive, current_state, scene_analysis):
                if self._achieves_task(primitive, task, current_state):
                    return primitive_name, primitive
        
        # No suitable primitive found
        return None, None
    
    def _satisfies_preconditions(self, primitive, current_state, scene_analysis):
        """Check if current state satisfies primitive preconditions"""
        preconditions = primitive.get('preconditions', [])
        
        for condition in preconditions:
            if condition == 'object_detected':
                if not any(scene_analysis.get('objects', [])):
                    return False
            elif condition == 'graspable_object':
                graspable_objects = [
                    obj for obj in scene_analysis.get('objects', [])
                    if obj.get('properties', {}).get('graspable', False)
                ]
                if not graspable_objects:
                    return False
            elif condition == 'gripper_open':
                # Check gripper state
                if current_state.get('gripper_state') != 'open':
                    return False
            elif condition == 'object_grasped':
                if not current_state.get('object_grasped', False):
                    return False
            elif condition == 'at_place_location':
                # Check if at designated place location
                place_locations = self.config.get('place_locations', [])
                current_pos = current_state.get('position', [0, 0])
                for loc in place_locations:
                    if distance.euclidean(current_pos, loc['position']) < 0.1:
                        return True
                return False
            elif condition == 'object_approached':
                if not current_state.get('object_approached', False):
                    return False
        
        return True
    
    def _achieves_task(self, primitive, task, current_state):
        """Check if primitive helps achieve the task"""
        # This would involve task progression logic
        return True  # Simplified for example

def create_motion_planning_config():
    """Configuration for perception-aware motion planning"""
    return {
        'planner_type': 'rrt',
        'planning_space': 'cartesian',
        'workspace_bounds': [[-2, 2], [-2, 2], [-1, 1]],  # x, y, z bounds
        'collision_margin': 0.05,
        'enable_fallback': True,
        'place_locations': [
            {'name': 'shelf', 'position': [1.0, 0.5, 0.8]},
            {'name': 'table', 'position': [0.0, -1.0, 0.75]}
        ]
    }
```

### Task Planning with Perception

```python
class SymbolicTaskPlanner:
    """High-level task planner that uses perception to guide actions"""
    
    def __init__(self, config):
        self.config = config
        self.task_library = self._load_task_library()
        self.planning_domain = TaskPlanningDomain()
    
    def _load_task_library(self):
        """Load task library with perception requirements"""
        return {
            'pick_and_place': {
                'preconditions': [
                    'robot_at_start', 
                    'object_present', 
                    'graspable_object',
                    'clear_path_to_object'
                ],
                'effects': [
                    'object_picked_up', 
                    'robot_at_object',
                    'path_to_destination_clear'
                ],
                'subtasks': ['navigate_to_object', 'grasp_object', 'navigate_to_goal', 'place_object']
            },
            'navigation_to_goal': {
                'preconditions': ['robot_operational', 'goal_defined'],
                'effects': ['robot_at_goal'],
                'subtasks': ['plan_path', 'execute_navigation', 'verify_arrival']
            },
            'inspect_area': {
                'preconditions': ['camera_operational', 'area_defined'],
                'effects': ['area_inspected', 'objects_classified'],
                'subtasks': ['position_camera', 'capture_images', 'analyze_scene', 'report_findings']
            }
        }
    
    def plan_task(self, task_name, current_state, scene_analysis):
        """Plan a high-level task based on current perception"""
        if task_name not in self.task_library:
            raise ValueError(f"Unknown task: {task_name}")
        
        task_spec = self.task_library[task_name]
        
        # Validate preconditions against current state and perception
        if not self._validate_preconditions(task_spec['preconditions'], current_state, scene_analysis):
            return self._handle_invalid_preconditions(task_spec, current_state, scene_analysis)
        
        # Generate task plan
        task_plan = self._decompose_task(task_spec, current_state, scene_analysis)
        
        return task_plan
    
    def _validate_preconditions(self, preconditions, current_state, scene_analysis):
        """Validate preconditions against current state and perception"""
        for precondition in preconditions:
            if precondition == 'robot_at_start':
                # Check robot position
                if 'start_position' in self.config:
                    robot_pos = current_state.get('position', [0, 0, 0])
                    start_pos = self.config['start_position']
                    dist = np.linalg.norm(np.array(robot_pos) - np.array(start_pos))
                    if dist > 0.1:  # 10cm tolerance
                        return False
            elif precondition == 'object_present':
                # Check if any objects detected
                if not scene_analysis.get('objects'):
                    return False
            elif precondition == 'graspable_object':
                # Check for graspable objects
                graspable_objects = [
                    obj for obj in scene_analysis.get('objects', [])
                    if obj.get('properties', {}).get('graspable', False)
                ]
                if not graspable_objects:
                    return False
            elif precondition == 'clear_path_to_object':
                if not self._validate_clear_path_to_objects(current_state, scene_analysis):
                    return False
            elif precondition == 'robot_operational':
                # Check robot health
                if not current_state.get('robot_operational', False):
                    return False
            elif precondition == 'goal_defined':
                if not self.config.get('goal_position'):
                    return False
        
        return True
    
    def _validate_clear_path_to_objects(self, current_state, scene_analysis):
        """Check if there's a clear path to detected objects"""
        robot_pos = current_state.get('position', [0, 0, 0])
        
        for obj in scene_analysis.get('objects', []):
            if obj.get('properties', {}).get('graspable', False):
                obj_pos = obj['position']
                path_clear = self._check_path_clear(robot_pos, obj_pos)
                if path_clear:
                    return True
        
        return False
    
    def _check_path_clear(self, start, end):
        """Check if path between start and end is clear of obstacles"""
        # Use navigation analysis from perception
        # This would check against cost map and obstacle positions
        return True  # Simplified for example
    
    def _decompose_task(self, task_spec, current_state, scene_analysis):
        """Decompose high-level task into executable subtasks"""
        plan = {
            'task': task_spec,
            'subtasks': [],
            'perception_requirements': {},
            'execution_context': {
                'current_state': current_state,
                'scene_analysis': scene_analysis
            }
        }
        
        for subtask_name in task_spec['subtasks']:
            subtask = self._create_subtask(subtask_name, current_state, scene_analysis)
            plan['subtasks'].append(subtask)
        
        return plan
    
    def _create_subtask(self, subtask_name, current_state, scene_analysis):
        """Create executable subtask with perception requirements"""
        subtask = {
            'name': subtask_name,
            'action': self._map_subtask_to_action(subtask_name),
            'perception_requirements': self._get_perception_requirements(subtask_name),
            'parameters': self._get_subtask_parameters(subtask_name, current_state, scene_analysis)
        }
        
        return subtask
    
    def _map_subtask_to_action(self, subtask_name):
        """Map subtask name to executable action"""
        mapping = {
            'navigate_to_object': 'navigation_action',
            'grasp_object': 'manipulation_action',
            'navigate_to_goal': 'navigation_action', 
            'place_object': 'manipulation_action',
            'plan_path': 'planning_action',
            'execute_navigation': 'navigation_action',
            'verify_arrival': 'perception_action',
            'position_camera': 'camera_action',
            'capture_images': 'sensing_action',
            'analyze_scene': 'perception_action',
            'report_findings': 'communication_action'
        }
        
        return mapping.get(subtask_name, 'unknown_action')
    
    def _get_perception_requirements(self, subtask_name):
        """Get perception requirements for subtask"""
        requirements = {
            'navigate_to_object': ['object_detection', 'depth_estimation', 'obstacle_detection'],
            'grasp_object': ['object_pose_estimation', 'grasp_point_detection'],
            'navigate_to_goal': ['obstacle_detection', 'traversable_area_detection'],
            'place_object': ['surface_detection', 'placement_verification'],
            'verify_arrival': ['position_verification', 'landmark_recognition']
        }
        
        return requirements.get(subtask_name, [])
    
    def _get_subtask_parameters(self, subtask_name, current_state, scene_analysis):
        """Get parameters for subtask based on current state and perception"""
        if subtask_name == 'navigate_to_object':
            # Find closest graspable object
            graspable_objects = [
                obj for obj in scene_analysis.get('objects', [])
                if obj.get('properties', {}).get('graspable', False)
            ]
            
            if graspable_objects:
                # Choose closest object
                robot_pos = np.array(current_state.get('position', [0, 0, 0]))
                closest_obj = min(
                    graspable_objects,
                    key=lambda obj: np.linalg.norm(
                        robot_pos - np.array([obj['position']['x'], obj['position']['y'], obj['position']['z']])
                    )
                )
                return {
                    'target_position': [closest_obj['position']['x'], closest_obj['position']['y'], closest_obj['position']['z']],
                    'approach_distance': 0.1
                }
        
        elif subtask_name == 'grasp_object':
            # Get grasp parameters from object properties
            return {
                'grasp_approach': 'top_down',
                'gripper_width': 'auto',
                'grasp_force': 'medium'
            }
        
        return {}

class TaskExecutionMonitor:
    """Monitor task execution and adapt based on perception feedback"""
    
    def __init__(self, planner):
        self.planner = planner
        self.execution_state = {
            'current_task': None,
            'subtask_index': 0,
            'execution_history': [],
            'failure_count': 0
        }
    
    def execute_task_plan(self, task_plan, robot_interface):
        """Execute task plan with perception feedback"""
        self.execution_state['current_task'] = task_plan
        
        for i, subtask in enumerate(task_plan['subtasks']):
            self.execution_state['subtask_index'] = i
            
            try:
                # Execute subtask
                result = self._execute_subtask(subtask, robot_interface)
                
                # Monitor execution with perception
                monitoring_result = self._monitor_subtask_execution(
                    subtask, result, task_plan['execution_context']
                )
                
                if monitoring_result['success']:
                    # Record successful execution
                    self.execution_state['execution_history'].append({
                        'subtask': subtask['name'],
                        'status': 'success',
                        'result': result
                    })
                else:
                    # Handle execution failure
                    recovered = self._handle_execution_failure(
                        subtask, monitoring_result, robot_interface
                    )
                    
                    if not recovered:
                        raise TaskExecutionException(
                            f"Failed to execute subtask {subtask['name']}"
                        )
            
            except Exception as e:
                # Handle unexpected errors
                self.execution_state['failure_count'] += 1
                self._handle_unexpected_error(e, subtask, robot_interface)
                
                if self.execution_state['failure_count'] > 3:  # Max failures
                    raise TaskExecutionException(
                        f"Too many failures during task execution: {str(e)}"
                    )
        
        return True  # Task completed successfully
    
    def _execute_subtask(self, subtask, robot_interface):
        """Execute individual subtask"""
        action = subtask['action']
        parameters = subtask['parameters']
        
        # Execute action through robot interface
        result = robot_interface.execute_action(action, parameters)
        
        return result
    
    def _monitor_subtask_execution(self, subtask, result, execution_context):
        """Monitor subtask execution using perception feedback"""
        # Check if subtask was successful using perception
        perception_results = {}
        
        for requirement in subtask['perception_requirements']:
            perception_result = self._verify_perception_requirement(
                requirement, execution_context
            )
            perception_results[requirement] = perception_result
        
        # Determine success based on perception feedback
        success = all(
            result['success'] for result in perception_results.values()
        )
        
        return {
            'success': success,
            'perception_results': perception_results,
            'execution_result': result
        }
    
    def _verify_perception_requirement(self, requirement, execution_context):
        """Verify a perception requirement was met"""
        if requirement == 'object_detection':
            objects = execution_context['scene_analysis'].get('objects', [])
            return {'success': len(objects) > 0, 'data': objects}
        elif requirement == 'object_pose_estimation':
            # Check if object pose is available and accurate
            return {'success': True, 'data': {}}
        elif requirement == 'grasp_point_detection':
            # Check if grasp points are available
            return {'success': True, 'data': {}}
        elif requirement == 'position_verification':
            # Verify robot position
            return {'success': True, 'data': {}}
        
        return {'success': True, 'data': {}}
    
    def _handle_execution_failure(self, subtask, monitoring_result, robot_interface):
        """Handle subtask execution failure"""
        print(f"Subtask {subtask['name']} failed: {monitoring_result}")
        
        # Try recovery strategies
        recovery_strategies = [
            self._retry_subtask,
            self._adjust_subtask_parameters,
            self._replan_subtask
        ]
        
        for strategy in recovery_strategies:
            try:
                result = strategy(subtask, robot_interface)
                if result:
                    return True  # Recovery successful
            except:
                continue
        
        return False  # All recovery strategies failed
    
    def _retry_subtask(self, subtask, robot_interface):
        """Retry subtask execution"""
        try:
            result = self._execute_subtask(subtask, robot_interface)
            return result is not None
        except:
            return False
    
    def _adjust_subtask_parameters(self, subtask, robot_interface):
        """Adjust subtask parameters and retry"""
        # Modify parameters based on failure analysis
        new_parameters = subtask['parameters'].copy()
        
        # Example: increase approach distance if collision occurred
        if 'approach_distance' in new_parameters:
            new_parameters['approach_distance'] *= 1.5
        
        adjusted_subtask = subtask.copy()
        adjusted_subtask['parameters'] = new_parameters
        
        try:
            result = self._execute_subtask(adjusted_subtask, robot_interface)
            return result is not None
        except:
            return False
    
    def _replan_subtask(self, subtask, robot_interface):
        """Replan the subtask with updated information"""
        # This would involve replanning the current subtask
        # or potentially the entire remaining task plan
        return False  # Placeholder

class TaskPlanningDomain:
    """Define the task planning domain with perception fluents"""
    
    def __init__(self):
        self.objects = {}
        self.predicates = {
            'at': {'type': 'spatial', 'arguments': ['object', 'location']},
            'grasped_by': {'type': 'manipulation', 'arguments': ['object', 'robot']},
            'clear_path': {'type': 'navigation', 'arguments': ['start', 'goal']},
            'visible': {'type': 'perception', 'arguments': ['object']},
            'graspable': {'type': 'property', 'arguments': ['object']},
            'traversable': {'type': 'navigation', 'arguments': ['surface']}
        }
        
        self.actions = {
            'move_to': {
                'parameters': ['?robot', '?target'],
                'precondition': [
                    'at ?robot ?current',
                    'clear_path ?current ?target'
                ],
                'effect': [
                    'at ?robot ?target',
                    'not (at ?robot ?current)'
                ]
            },
            'grasp': {
                'parameters': ['?robot', '?object'],
                'precondition': [
                    'at ?robot ?object_pos',
                    'at ?object ?object_pos', 
                    'graspable ?object'
                ],
                'effect': [
                    'grasped_by ?object ?robot'
                ]
            }
        }

# Exception classes
class PlanningException(Exception):
    """Exception for planning errors"""
    pass

class TaskExecutionException(Exception):
    """Exception for task execution errors"""
    pass

def create_task_planning_config():
    """Configuration for symbolic task planning"""
    return {
        'task_library_path': '/path/to/task/library',
        'max_execution_failures': 3,
        'recovery_strategies': ['retry', 'adjust_params', 'replan'],
        'start_position': [0.0, 0.0, 0.0],
        'goal_position': [1.0, 1.0, 0.0]
    }
```

## Integration Patterns and Best Practices

### Perception-Action Loop Implementation

```python
class PerceptionActionLoop:
    """Main perception-action loop for autonomous robot operation"""
    
    def __init__(self, perception_system, planning_system, config):
        self.perception = perception_system
        self.planning = planning_system
        self.config = config
        
        # Timing and control
        self.rate = config.get('control_rate', 10)  # Hz
        self.perception_rate = config.get('perception_rate', 5)  # Hz
        self.planning_rate = config.get('planning_rate', 2)  # Hz
        
        # State management
        self.current_state = 'idle'
        self.intention = None
        self.plan = None
        self.execution_monitor = TaskExecutionMonitor(planning_system)
        
        # Performance monitoring
        self.metrics = {
            'perception_latency': [],
            'planning_time': [],
            'execution_success_rate': 0.0
        }
    
    def run(self):
        """Main control loop"""
        import time
        
        last_perception = time.time()
        last_planning = time.time()
        
        while True:
            current_time = time.time()
            
            # Perception update (throttled)
            if current_time - last_perception > 1.0 / self.perception_rate:
                scene_analysis = self.perception.analyze_scene()
                last_perception = current_time
                
                # Update planning context
                self.planning.update_context(scene_analysis)
            
            # Planning update (throttled)
            if (self.intention and 
                current_time - last_planning > 1.0 / self.planning_rate):
                
                # Replan if necessary
                if self._should_replan():
                    self.plan = self.planning.plan_task(
                        self.intention,
                        self.planning.current_state,
                        self.planning.current_scene_analysis
                    )
                    last_planning = current_time
            
            # Action execution
            if self.plan and self.current_state == 'executing':
                try:
                    self.execution_monitor.execute_task_plan(
                        self.plan,
                        self.robot_interface
                    )
                except TaskExecutionException as e:
                    self._handle_execution_error(e)
            
            # Throttle loop
            time.sleep(1.0 / self.rate)
    
    def _should_replan(self):
        """Determine if replanning is needed"""
        # Replan if:
        # - Significant environmental change detected
        # - Current plan is no longer valid
        # - Execution is failing repeatedly
        # - New higher-priority task arrives
        
        scene_changed = self._detect_scene_change()
        plan_valid = self._validate_current_plan()
        execution_failing = self._execution_failing()
        
        return scene_changed or not plan_valid or execution_failing
    
    def _detect_scene_change(self):
        """Detect significant changes in the scene"""
        # Compare current scene with the scene used for planning
        current_scene = self.planning.current_scene_analysis
        planning_scene = self.planning.planning_context.get('scene_at_plan_time')
        
        if planning_scene is None:
            return True  # No reference, assume change
        
        # Check for significant changes
        current_objects = {obj['id']: obj for obj in current_scene.get('objects', [])}
        planned_objects = {obj['id']: obj for obj in planning_scene.get('objects', [])}
        
        # Check for new or disappeared objects
        new_objects = set(current_objects.keys()) - set(planned_objects.keys())
        disappeared_objects = set(planned_objects.keys()) - set(current_objects.keys())
        
        if len(new_objects) > 2 or len(disappeared_objects) > 1:
            return True
        
        # Check for significant position changes
        for obj_id in set(current_objects.keys()) & set(planned_objects.keys()):
            current_pos = current_objects[obj_id].get('position', {})
            planned_pos = planned_objects[obj_id].get('position', {})
            
            if current_pos and planned_pos:
                dist_change = np.sqrt(
                    (current_pos.get('x', 0) - planned_pos.get('x', 0))**2 +
                    (current_pos.get('y', 0) - planned_pos.get('y', 0))**2
                )
                
                if dist_change > 0.2:  # 20cm threshold
                    return True
        
        return False
    
    def _validate_current_plan(self):
        """Validate if current plan is still executable"""
        # Check if plan goals are still achievable
        if self.plan:
            for subtask in self.plan['subtasks']:
                if not self._subtask_still_valid(subtask):
                    return False
        return True
    
    def _subtask_still_valid(self, subtask):
        """Check if a subtask is still valid to execute"""
        # Validate preconditions are still met
        for req in subtask['perception_requirements']:
            if not self._requirement_still_valid(req):
                return False
        return True
    
    def _requirement_still_valid(self, requirement):
        """Check if a perception requirement is still valid"""
        # For example, check if object still exists for a grasp task
        return True  # Simplified
    
    def _execution_failing(self):
        """Check if current execution is failing"""
        # Based on execution monitor state
        recent_failures = self.execution_monitor.execution_state.get('failure_count', 0)
        return recent_failures > 2
    
    def _handle_execution_error(self, error):
        """Handle execution errors and adapt behavior"""
        print(f"Execution error: {error}")
        
        # Try to recover or request human intervention
        if self._can_recover(error):
            self._attempt_recovery(error)
        else:
            self.request_assistance(error)
    
    def _can_recover(self, error):
        """Determine if error can be recovered from autonomously"""
        # Analyze error type and determine recovery capability
        error_str = str(error).lower()
        recoverable = any(keyword in error_str for keyword in [
            'collision', 'timeout', 'obstacle', 'path_blocked'
        ])
        return recoverable
    
    def _attempt_recovery(self, error):
        """Attempt autonomous error recovery"""
        # Implement recovery strategies
        print("Attempting autonomous recovery...")
        # This would involve replanning, alternative approaches, etc.
    
    def request_assistance(self, error):
        """Request human assistance"""
        print("Requesting human assistance...")
        # This would involve communication with human operators
        # via appropriate interfaces

def create_perception_action_loop_config():
    """Configuration for perception-action loop"""
    return {
        'control_rate': 10,      # Main control loop rate
        'perception_rate': 5,    # Perception update rate
        'planning_rate': 2,      # Planning update rate
        'replan_threshold': 0.2, # Distance threshold for replanning
        'max_execution_failures': 3,
        'enable_recovery': True
    }
```

## Performance Optimization

### GPU Optimization for Perception-Planning

```python
class IsaacPerceptionPlanningOptimizer:
    """Optimize Isaac perception-planning pipeline for performance"""
    
    def __init__(self):
        self.gpu_memory_manager = None
        self.pipeline_scheduler = None
        self.tensor_reuser = None
    
    def optimize_pipeline(self):
        """Apply optimizations to Isaac perception-planning pipeline"""
        
        # 1. GPU Memory Optimization
        self._optimize_gpu_memory()
        
        # 2. Pipeline Scheduling
        self._optimize_pipeline_scheduling()
        
        # 3. Tensor Reuse
        self._optimize_tensor_reuse()
        
        # 4. Model Optimization
        self._optimize_models()
    
    def _optimize_gpu_memory(self):
        """Optimize GPU memory usage"""
        import torch
        
        # Enable memory benchmarking for optimized algorithms
        torch.backends.cudnn.benchmark = True
        
        # Use appropriate data types
        torch.set_default_tensor_type('torch.cuda.FloatTensor')
        
        # Pre-allocate tensors to avoid fragmentation
        self._preallocate_tensors()
    
    def _preallocate_tensors(self):
        """Pre-allocate commonly used tensors"""
        # Example pre-allocated tensors
        self.preallocated_tensors = {
            'observation_buffer': torch.empty(
                (1024, 48),  # Batch size, obs dim
                dtype=torch.float32,
                device='cuda'
            ),
            'action_buffer': torch.empty(
                (1024, 9),   # Batch size, action dim
                dtype=torch.float32,
                device='cuda'
            ),
            'depth_buffer': torch.empty(
                (720, 1280),
                dtype=torch.float32,
                device='cuda'
            )
        }
    
    def _optimize_pipeline_scheduling(self):
        """Optimize pipeline execution scheduling"""
        # Use CUDA streams for parallel execution
        self.vision_stream = torch.cuda.Stream()
        self.planning_stream = torch.cuda.Stream()
        self.control_stream = torch.cuda.Stream()
        
        # Optimize memory access patterns
        torch.backends.cudnn.allow_tf32 = True  # For newer GPUs
    
    def _optimize_tensor_reuse(self):
        """Optimize tensor reuse to reduce allocations"""
        # Implement tensor pooling for frequent operations
        self.tensor_pool = {}
    
    def _optimize_models(self):
        """Optimize neural network models"""
        # Use TensorRT optimization where possible
        # Apply quantization for less critical models
        # Use appropriate batch sizes for throughput
        pass

def optimize_isaac_pipeline():
    """Apply optimizations to Isaac perception-planning system"""
    optimizer = IsaacPerceptionPlanningOptimizer()
    optimizer.optimize_pipeline()
    print("Isaac pipeline optimized for performance")
```

## Best Practices and Troubleshooting

### Common Integration Challenges

1. **Timing Issues**:
   - Perception and planning rates need to be synchronized
   - Buffer management between perception and planning
   - Real-time constraints for control systems

2. **Data Consistency**:
   - Maintaining consistent world state across perception/planning
   - Handling asynchronous perception updates
   - Managing temporal coherence

3. **Performance Optimization**:
   - GPU memory management
   - Model optimization and quantization
   - Pipeline parallelization

### Troubleshooting Guide

1. **Perception Issues**:
   - Verify sensor calibration
   - Check lighting conditions
   - Validate model inputs and outputs

2. **Planning Issues**:
   - Ensure collision checking is up-to-date
   - Verify workspace bounds
   - Check start/goal validity

3. **Integration Issues**:
   - Validate message passing between nodes
   - Check TF tree consistency
   - Verify coordinate frame transformations

This comprehensive section covers the integration of perception and planning systems in the Isaac framework, providing practical implementations for creating intelligent robotic systems that can perceive their environment and plan appropriate actions.