# Action Planning in VLA Systems

## Overview
This section explores the critical component of action planning in Vision-Language-Action systems. We'll examine how language instructions and visual perception are transformed into executable robotic actions through sophisticated planning algorithms that consider spatial reasoning, temporal dependencies, and environmental constraints.

## Action Planning Fundamentals

### Action Representation and Action Spaces

Understanding how actions are represented in VLA systems is fundamental to effective planning:

```python
import torch
import torch.nn as nn
import numpy as np
from enum import Enum
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Union

class ActionSpaceType(Enum):
    """Types of action spaces in robotics"""
    CONTINUOUS = "continuous"
    DISCRETE = "discrete"
    MIXED = "mixed"
    SYMBOLIC = "symbolic"

@dataclass
class RobotAction:
    """Representation of a robot action"""
    name: str
    continuous_params: torch.Tensor  # Continuous parameters (e.g., joint angles, positions)
    discrete_params: torch.Tensor    # Discrete parameters (e.g., gripper state)
    duration: float                  # Expected duration
    preconditions: List[str]         # Conditions that must be true before execution
    effects: List[str]               # Effects of the action on the world state

class ActionSpace:
    """Abstract action space for robotic planning"""
    def __init__(self, space_type: ActionSpaceType):
        self.space_type = space_type
    
    def sample(self):
        """Sample a random action from the space"""
        raise NotImplementedError
    
    def project_to_space(self, action_tensor: torch.Tensor):
        """Project a tensor to valid action space"""
        raise NotImplementedError

class ContinuousActionSpace(ActionSpace):
    """Continuous action space for robots with joint position control"""
    def __init__(self, low: np.ndarray, high: np.ndarray):
        super().__init__(ActionSpaceType.CONTINUOUS)
        self.low = torch.tensor(low, dtype=torch.float32)
        self.high = torch.tensor(high, dtype=torch.float32)
        self.action_dim = len(low)
    
    def sample(self):
        """Sample random action within bounds"""
        return torch.rand(self.action_dim) * (self.high - self.low) + self.low
    
    def project_to_space(self, action_tensor: torch.Tensor):
        """Project action to valid range"""
        return torch.clamp(action_tensor, self.low, self.high)

class DiscreteActionSpace(ActionSpace):
    """Discrete action space for categorical robot actions"""
    def __init__(self, num_actions: int):
        super().__init__(ActionSpaceType.DISCRETE)
        self.num_actions = num_actions
    
    def sample(self):
        """Sample random discrete action"""
        return torch.randint(0, self.num_actions, (1,))
    
    def project_to_space(self, action_tensor: torch.Tensor):
        """Project to valid discrete action"""
        return torch.clamp(action_tensor.round().long(), 0, self.num_actions - 1)

class MixedActionSpace(ActionSpace):
    """Mixed action space combining continuous and discrete components"""
    def __init__(self, continuous_space: ContinuousActionSpace, 
                 discrete_space: DiscreteActionSpace):
        super().__init__(ActionSpaceType.MIXED)
        self.continuous_space = continuous_space
        self.discrete_space = discrete_space
    
    def sample(self):
        """Sample mixed action"""
        continuous_action = self.continuous_space.sample()
        discrete_action = self.discrete_space.sample()
        return {
            'continuous': continuous_action,
            'discrete': discrete_action
        }
    
    def project_to_space(self, action_dict: Dict):
        """Project mixed action to valid space"""
        continuous_projected = self.continuous_space.project_to_space(
            action_dict['continuous']
        )
        discrete_projected = self.discrete_space.project_to_space(
            action_dict['discrete']
        )
        return {
            'continuous': continuous_projected,
            'discrete': discrete_projected
        }

# Example: 7-DOF robot arm with gripper
def create_7dof_robot_action_space():
    """Create action space for a 7-DOF robot arm with 2-finger gripper"""
    # Joint limits (in radians)
    joint_limits_low = np.array([-2.967, -1.832, -2.967, -3.141, -2.967, -0.087, -2.967])  # Lower limits
    joint_limits_high = np.array([2.967, 1.832, 2.967, 0.0, 2.967, 3.752, 2.967])        # Upper limits
    
    continuous_space = ContinuousActionSpace(joint_limits_low, joint_limits_high)
    discrete_space = DiscreteActionSpace(num_actions=2)  # Gripper open/close
    
    return MixedActionSpace(continuous_space, discrete_space)
```

### Action Grammar and Primitives

Defining a structured approach to robot actions:

```python
class ActionGrammar:
    """Grammar for defining valid robot actions"""
    def __init__(self):
        self.action_primitives = {}
        self.composition_rules = {}
        self.spatial_relations = ['at', 'on', 'in', 'near', 'left_of', 'right_of', 'above', 'below']
        self.temporal_operators = ['then', 'while', 'after', 'before']
    
    def add_action_primitive(self, name: str, definition: Dict):
        """Add a new action primitive to the grammar"""
        self.action_primitives[name] = definition
    
    def add_composition_rule(self, name: str, rule: str):
        """Add a rule for composing actions"""
        self.composition_rules[name] = rule

# Define common robot action primitives
def create_robot_action_grammar():
    """Create a comprehensive robot action grammar"""
    grammar = ActionGrammar()
    
    # Basic manipulation actions
    grammar.add_action_primitive('grasp', {
        'parameters': ['object_id', 'approach_direction', 'grasp_type'],
        'preconditions': ['object_visible', 'gripper_open', 'reachable'],
        'effects': ['object_grasped', 'gripper_closed']
    })
    
    grammar.add_action_primitive('place', {
        'parameters': ['object_id', 'target_location'],
        'preconditions': ['object_grasped'],
        'effects': ['object_placed', 'object_at_location']
    })
    
    grammar.add_action_primitive('navigate', {
        'parameters': ['target_location'],
        'preconditions': ['navigable_path'],
        'effects': ['robot_at_target']
    })
    
    grammar.add_action_primitive('transport', {
        'parameters': ['object_id', 'start_location', 'end_location'],
        'preconditions': ['object_at_start', 'graspable'],
        'effects': ['object_at_end', 'path_clear']
    })
    
    # Sensing actions
    grammar.add_action_primitive('detect', {
        'parameters': ['object_type'],
        'preconditions': ['camera_operational'],
        'effects': ['object_detected', 'object_location_known']
    })
    
    grammar.add_action_primitive('inspect', {
        'parameters': ['object_id', 'property_type'],
        'preconditions': ['object_visible'],
        'effects': ['property_measured']
    })
    
    # Composition rules
    grammar.add_composition_rule('pick_and_place', 
        'grasp(object) then navigate(destination) then place(object, destination)')
    grammar.add_composition_rule('fetch_object',
        'navigate(object_location) then detect(object) then grasp(object) then transport(object, current_location, user_location)')
    
    return grammar

class ActionPrimitives:
    """Implementation of specific robot action primitives"""
    def __init__(self, robot_interface):
        self.robot_interface = robot_interface
        self.action_grammar = create_robot_action_grammar()
    
    def execute_grasp(self, object_info: Dict, approach_direction: str = 'top_down'):
        """Execute grasp action"""
        try:
            # Plan grasp trajectory
            grasp_pose = self.plan_grasp_pose(object_info, approach_direction)
            
            # Execute approach
            self.robot_interface.move_to_pose(grasp_pose['approach'])
            
            # Execute grasp
            self.robot_interface.move_to_pose(grasp_pose['grasp'])
            self.robot_interface.close_gripper()
            
            # Lift slightly
            self.robot_interface.move_to_pose(grasp_pose['lift'])
            
            return True
        except Exception as e:
            print(f"Grasp failed: {e}")
            return False
    
    def execute_place(self, object_id: str, target_location: Dict, orientation: str = 'upright'):
        """Execute place action"""
        try:
            # Plan placement trajectory
            place_pose = self.plan_place_pose(target_location, orientation)
            
            # Approach placement location
            self.robot_interface.move_to_pose(place_pose['approach'])
            
            # Execute placement
            self.robot_interface.move_to_pose(place_pose['place'])
            self.robot_interface.open_gripper()
            
            # Retract
            self.robot_interface.move_to_pose(place_pose['retract'])
            
            return True
        except Exception as e:
            print(f"Place failed: {e}")
            return False
    
    def execute_navigate(self, target_location: Dict):
        """Execute navigation action"""
        try:
            # Plan path
            path = self.plan_navigation_path(target_location)
            
            # Execute navigation
            for waypoint in path:
                self.robot_interface.move_to_pose(waypoint)
            
            return True
        except Exception as e:
            print(f"Navigation failed: {e}")
            return False
    
    def plan_grasp_pose(self, object_info: Dict, approach_direction: str):
        """Plan a grasp pose for an object"""
        # This would use inverse kinematics and grasp planning
        object_pose = object_info['pose']
        
        if approach_direction == 'top_down':
            grasp_x = object_pose['x']
            grasp_y = object_pose['y']
            grasp_z = object_pose['z'] + 0.1  # 10cm above object
            approach_z = grasp_z + 0.15  # 15cm above grasp point
            
        elif approach_direction == 'side':
            grasp_x = object_pose['x'] + 0.1  # 10cm in front of object
            grasp_y = object_pose['y']
            grasp_z = object_pose['z'] + object_info['height'] / 2
            approach_x = grasp_x + 0.15  # 15cm further out
            
        return {
            'approach': {'x': approach_x, 'y': approach_y, 'z': approach_z} if approach_direction == 'top_down' else {'x': approach_x, 'y': approach_y, 'z': grasp_z},
            'grasp': {'x': grasp_x, 'y': grasp_y, 'z': grasp_z},
            'lift': {'x': grasp_x, 'y': grasp_y, 'z': grasp_z + 0.05}  # Lift 5cm
        }
    
    def plan_place_pose(self, target_location: Dict, orientation: str):
        """Plan a place pose for an object"""
        place_x = target_location['x']
        place_y = target_location['y']
        place_z = target_location['z'] + 0.05  # 5cm above surface
        
        return {
            'approach': {'x': place_x, 'y': place_y, 'z': place_z + 0.15},  # 15cm above
            'place': {'x': place_x, 'y': place_y, 'z': place_z},
            'retract': {'x': place_x, 'y': place_y, 'z': place_z + 0.1}  # 10cm above
        }
    
    def plan_navigation_path(self, target_location: Dict):
        """Plan navigation path to target location"""
        # This would use a path planning algorithm
        # For simplicity, return direct path
        current_pose = self.robot_interface.get_current_pose()
        
        # Interpolate path
        steps = 10
        path = []
        for i in range(steps + 1):
            t = i / steps
            pose = {
                'x': current_pose['x'] + t * (target_location['x'] - current_pose['x']),
                'y': current_pose['y'] + t * (target_location['y'] - current_pose['y']),
                'z': current_pose['z'] + t * (target_location['z'] - current_pose['z'])
            }
            path.append(pose)
        
        return path
```

## Hierarchical Action Planning

### Task and Motion Planning Integration

Hierarchical planning decomposes high-level tasks into executable actions:

```python
import heapq
from typing import Any, Callable

class TaskPlanner:
    """High-level task planner that decomposes tasks into subtasks"""
    def __init__(self, action_grammar: ActionGrammar):
        self.action_grammar = action_grammar
        self.task_network = {}  # Maps tasks to their subtasks
    
    def plan_task(self, task_description: str, initial_state: Dict):
        """Plan a complex task by decomposing into subtasks"""
        # Parse the task description
        parsed_task = self._parse_task_description(task_description)
        
        # Generate plan using hierarchical decomposition
        plan = self._decompose_task(parsed_task, initial_state)
        
        return plan
    
    def _parse_task_description(self, task_description: str):
        """Parse natural language task description"""
        # This would use NLP techniques in practice
        # For now, use simple parsing
        if "pick" in task_description.lower() or "grasp" in task_description.lower():
            return "fetch_object"
        elif "place" in task_description.lower() or "put" in task_description.lower():
            return "place_object"
        elif "assemble" in task_description.lower():
            return "assembly"
        elif "clean" in task_description.lower():
            return "cleaning"
        else:
            return "generic_task"
    
    def _decompose_task(self, task: str, state: Dict):
        """Decompose a task into subtasks"""
        if task == "fetch_object":
            # Fetch object requires: navigate to object, grasp object, navigate back
            return [
                ("navigate_to_object", state),
                ("grasp_object", state),
                ("navigate_to_user", state),
                ("place_object", state)
            ]
        elif task == "assembly":
            # Assembly requires: identify parts, pick first part, pick second part, join parts
            return [
                ("identify_parts", state),
                ("pick_part1", state),
                ("navigate_to_assembly_station", state),
                ("pick_part2", state),
                ("assemble_parts", state)
            ]
        else:
            # For complex tasks, use composition rules from grammar
            return self._use_composition_rules(task, state)
    
    def _use_composition_rules(self, task: str, state: Dict):
        """Use composition rules to break down tasks"""
        # Apply composition rules from action grammar
        if task in self.action_grammar.composition_rules:
            rule = self.action_grammar.composition_rules[task]
            # Parse rule and create subtasks
            subtasks = []
            for action in rule.split(' then '):
                subtasks.append((action.strip(), state))
            return subtasks
        else:
            # Default to simple task execution
            return [(task, state)]

class MotionPlanner:
    """Low-level motion planner that generates trajectories"""
    def __init__(self, robot_config: Dict):
        self.robot_config = robot_config
        self.occupancy_grid = None  # Environment representation
    
    def plan_motion(self, start_pose: Dict, goal_pose: Dict, world_state: Dict):
        """Plan motion trajectory from start to goal"""
        # Check for static obstacles
        if not self._is_path_clear(start_pose, goal_pose, world_state):
            # Plan with path planning algorithm
            path = self._plan_path_with_obstacles(start_pose, goal_pose, world_state)
        else:
            # Direct path if no obstacles
            path = [start_pose, goal_pose]
        
        # Generate smooth trajectory
        trajectory = self._generate_trajectory(path)
        
        return trajectory
    
    def _is_path_clear(self, start: Dict, goal: Dict, world_state: Dict):
        """Check if direct path is collision-free"""
        # Implementation depends on environment representation
        # This is a simplified check
        obstacles = world_state.get('obstacles', [])
        
        # Check for obstacles between start and goal
        for obstacle in obstacles:
            if self._check_collision(start, goal, obstacle):
                return False
        
        return True
    
    def _check_collision(self, start: Dict, goal: Dict, obstacle: Dict):
        """Check if path intersects obstacle"""
        # Simplified collision checking
        # Calculate distance from line segment to obstacle center
        line_vec = np.array([goal['x'] - start['x'], goal['y'] - start['y']])
        obstacle_vec = np.array([obstacle['x'] - start['x'], obstacle['y'] - start['y']])
        
        # Project obstacle_vec onto line_vec
        line_len_sq = np.dot(line_vec, line_vec)
        if line_len_sq == 0:
            return False  # Degenerate case
        
        t = max(0, min(1, np.dot(obstacle_vec, line_vec) / line_len_sq))
        
        # Closest point on line segment
        closest = np.array([start['x'], start['y']]) + t * line_vec
        
        # Check distance to obstacle
        dist_sq = np.sum((closest - np.array([obstacle['x'], obstacle['y']])) ** 2)
        obstacle_radius = obstacle.get('radius', 0.1)
        
        return dist_sq <= (obstacle_radius + 0.1) ** 2  # Add safety margin
    
    def _plan_path_with_obstacles(self, start_pose: Dict, goal_pose: Dict, world_state: Dict):
        """Plan path using A* algorithm with obstacles"""
        # Implement A* pathfinding
        start_node = (round(start_pose['x'] * 10), round(start_pose['y'] * 10))  # Discretize
        goal_node = (round(goal_pose['x'] * 10), round(goal_pose['y'] * 10))
        
        open_set = [(0, start_node)]
        came_from = {}
        g_score = {start_node: 0}
        f_score = {start_node: self._heuristic(start_node, goal_node)}
        
        while open_set:
            current = heapq.heappop(open_set)[1]
            
            if current == goal_node:
                # Reconstruct path
                path = self._reconstruct_path(came_from, current)
                return self._convert_path_to_poses(path)
            
            for neighbor in self._get_neighbors(current, world_state):
                tentative_g_score = g_score[current] + self._distance(current, neighbor)
                
                if tentative_g_score < g_score.get(neighbor, float('inf')):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = tentative_g_score + self._heuristic(neighbor, goal_node)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
        
        return []  # No path found
    
    def _heuristic(self, node1: Tuple, node2: Tuple):
        """Heuristic function for A* (Manhattan distance)"""
        return abs(node1[0] - node2[0]) + abs(node1[1] - node2[1])
    
    def _get_neighbors(self, node: Tuple, world_state: Dict):
        """Get valid neighbors in the grid"""
        neighbors = []
        x, y = node
        
        # Check 8-directional movement
        for dx, dy in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]:
            nx, ny = x + dx, y + dy
            if self._is_valid_position((nx, ny), world_state):
                neighbors.append((nx, ny))
        
        return neighbors
    
    def _is_valid_position(self, pos: Tuple, world_state: Dict):
        """Check if position is valid (not in collision)"""
        obstacles = world_state.get('obstacles', [])
        
        # Convert position back to continuous space
        x_cont = pos[0] / 10.0
        y_cont = pos[1] / 10.0
        
        for obstacle in obstacles:
            dist_sq = (x_cont - obstacle['x'])**2 + (y_cont - obstacle['y'])**2
            if dist_sq <= (obstacle.get('radius', 0.1) + 0.05)**2:  # Safety margin
                return False
        
        return True
    
    def _distance(self, pos1: Tuple, pos2: Tuple):
        """Calculate distance between two positions"""
        return np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
    
    def _reconstruct_path(self, came_from: Dict, current: Tuple):
        """Reconstruct path from came_from dictionary"""
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        
        path.reverse()
        return path
    
    def _convert_path_to_poses(self, path: List[Tuple]):
        """Convert discrete path to continuous poses"""
        poses = []
        for x, y in path:
            pose = {
                'x': x / 10.0,
                'y': y / 10.0,
                'z': 0.5,  # Fixed height
                'qx': 0, 'qy': 0, 'qz': 0, 'qw': 1  # Identity rotation
            }
            poses.append(pose)
        
        return poses
    
    def _generate_trajectory(self, path: List[Dict]):
        """Generate smooth trajectory from path waypoints"""
        if len(path) < 2:
            return path
        
        # Add intermediate waypoints for smooth motion
        smooth_path = []
        
        for i in range(len(path) - 1):
            start = path[i]
            end = path[i + 1]
            
            # Add intermediate point
            mid = {
                'x': (start['x'] + end['x']) / 2,
                'y': (start['y'] + end['y']) / 2,
                'z': (start['z'] + end['z']) / 2,
                'qx': start['qx'], 'qy': start['qy'], 'qz': start['qz'], 'qw': start['qw']
            }
            
            smooth_path.append(start)
            smooth_path.append(mid)
        
        smooth_path.append(path[-1])
        return smooth_path

class HierarchicalPlanner:
    """Combines task planning and motion planning"""
    def __init__(self, task_planner: TaskPlanner, motion_planner: MotionPlanner):
        self.task_planner = task_planner
        self.motion_planner = motion_planner
    
    def plan_end_to_end(self, task_description: str, world_state: Dict):
        """Generate complete plan from high-level task to low-level motions"""
        # High-level task planning
        task_plan = self.task_planner.plan_task(task_description, world_state)
        
        # Convert to executable actions with motion planning
        executable_plan = []
        current_state = world_state.copy()
        
        for subtask, state in task_plan:
            motion_plan = self._create_motion_for_task(subtask, state, current_state)
            
            if motion_plan:
                executable_plan.extend(motion_plan)
                
                # Update current state based on task completion
                current_state = self._update_state_after_task(subtask, current_state)
        
        return executable_plan
    
    def _create_motion_for_task(self, task: str, task_state: Dict, current_state: Dict):
        """Create motion plan for a specific task"""
        if task.startswith("navigate_to"):
            # Extract target location from task
            target_location = self._extract_location(task, current_state)
            current_pose = current_state['robot_pose']
            
            motion_plan = self.motion_planner.plan_motion(current_pose, target_location, current_state)
            return motion_plan
        
        elif task == "grasp_object":
            # Plan grasping motion
            object_pose = current_state['target_object']['pose']
            current_pose = current_state['robot_pose']
            
            # Generate approach, grasp, and lift motions
            grasp_plan = [
                self._plan_approach_grasp(current_pose, object_pose),
                self._plan_execute_grasp(object_pose),
                self._plan_lift_after_grasp(object_pose)
            ]
            
            return grasp_plan
        
        # Add more task-specific motion planning here
        
        return None
    
    def _extract_location(self, task: str, state: Dict):
        """Extract target location from task description"""
        if "object" in task:
            return state['target_object']['pose']
        elif "user" in task:
            return state['user_location']
        elif "assembly_station" in task:
            return state['assembly_station_pose']
        else:
            # Default: use the location mentioned in state
            return state.get('default_target_pose', {'x': 0, 'y': 0, 'z': 0.5})
    
    def _plan_approach_grasp(self, current_pose: Dict, object_pose: Dict):
        """Plan approach motion for grasping"""
        approach_pose = object_pose.copy()
        approach_pose['z'] += 0.15  # 15cm above object
        return approach_pose
    
    def _plan_execute_grasp(self, object_pose: Dict):
        """Plan actual grasp motion"""
        grasp_pose = object_pose.copy()
        grasp_pose['z'] += 0.02  # 2cm above surface to avoid collision
        return grasp_pose
    
    def _plan_lift_after_grasp(self, object_pose: Dict):
        """Plan lift motion after grasping"""
        lift_pose = object_pose.copy()
        lift_pose['z'] += 0.1  # 10cm lift
        return lift_pose
    
    def _update_state_after_task(self, task: str, current_state: Dict):
        """Update world state after task completion"""
        new_state = current_state.copy()
        
        if task == "grasp_object":
            new_state['object_grasped'] = True
            new_state['object_location'] = new_state['robot_pose']  # Object now at robot's location
        
        elif task == "place_object":
            new_state['object_grasped'] = False
            new_state['object_location'] = new_state['target_place_location']
        
        elif task.startswith("navigate_to"):
            new_state['robot_pose'] = self._extract_location(task, current_state)
        
        return new_state
```

## Neural Action Planning

### Learning-Based Action Planning

Modern VLA systems often use learning to generate action plans:

```python
class NeuralActionPlanner(nn.Module):
    """Neural network-based action planner for VLA systems"""
    def __init__(self, vision_dim=512, language_dim=512, action_dim=7, hidden_dim=512):
        super(NeuralActionPlanner, self).__init__()
        
        self.vision_dim = vision_dim
        self.language_dim = language_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        
        # Modality encoders
        self.vision_encoder = nn.Sequential(
            nn.Linear(vision_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.language_encoder = nn.Sequential(
            nn.Linear(language_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Cross-modal attention
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # Action generation
        self.action_decoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # Concatenated vision + language
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
        # Action sequence modeling
        self.action_lstm = nn.LSTM(
            input_size=action_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        
        # Temporal reasoning
        self.temporal_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        # Confidence estimation
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Task-specific adaptation
        self.task_embedding = nn.Embedding(num_embeddings=50, embedding_dim=hidden_dim)
    
    def forward(self, vision_features, language_features, task_id=None, previous_actions=None):
        """
        Generate action sequence from vision-language input
        """
        batch_size = vision_features.size(0)
        
        # Encode modalities
        vision_encoded = self.vision_encoder(vision_features)
        language_encoded = self.language_encoder(language_features)
        
        # Apply cross-modal attention
        attended_features, attn_weights = self.cross_attention(
            vision_encoded.unsqueeze(1),  # Query from vision
            language_encoded.unsqueeze(1),  # Key from language
            language_encoded.unsqueeze(1)   # Value from language
        )
        
        # Concatenate vision and attended language features
        combined_features = torch.cat([
            vision_encoded, 
            attended_features.squeeze(1)
        ], dim=-1)
        
        # Add task-specific information
        if task_id is not None:
            task_embeds = self.task_embedding(task_id)
            combined_features = combined_features + task_embeds
        
        # Generate initial action
        action_output = self.action_decoder(combined_features)
        
        # Model temporal dependencies if previous actions provided
        if previous_actions is not None and previous_actions.size(1) > 0:
            # Process previous actions through LSTM
            lstm_out, _ = self.action_lstm(previous_actions)
            
            # Apply temporal attention
            temporal_features, _ = self.temporal_attention(
                action_output.unsqueeze(1),
                lstm_out,
                lstm_out
            )
            
            # Combine with initial action
            final_action = action_output + temporal_features.squeeze(1)
        else:
            final_action = action_output
        
        # Estimate confidence
        confidence = self.confidence_head(
            torch.cat([vision_encoded, attended_features.squeeze(1)], dim=-1)
        )
        
        return {
            'actions': final_action,
            'confidence': confidence,
            'attention_weights': attn_weights,
            'combined_features': combined_features
        }
    
    def plan_with_rollout(self, vision_features, language_features, task_id=None, max_steps=10):
        """
        Generate action sequence with roll-out planning
        """
        actions_sequence = []
        current_vision = vision_features
        current_language = language_features
        action_history = []
        
        for step in range(max_steps):
            if step > 0:
                # Update language features based on previous actions (if needed)
                # This would involve environment feedback
                pass
            
            # Generate action for current state
            output = self.forward(current_vision, current_language, task_id)
            
            action = output['actions']
            actions_sequence.append(action)
            
            # Add to history for temporal modeling
            action_history.append(action)
            
            # Check termination condition (based on confidence or other criteria)
            if output['confidence'].mean().item() < 0.2:
                break
        
        return torch.stack(actions_sequence, dim=1)

class VLAActionPlanner(nn.Module):
    """Complete VLA action planning system"""
    def __init__(self, vision_encoder, language_encoder, action_space):
        super(VLAActionPlanner, self).__init__()
        
        self.vision_encoder = vision_encoder
        self.language_encoder = language_encoder
        self.action_space = action_space
        
        # Fusion network
        self.fusion_network = NeuralActionPlanner(
            vision_dim=vision_encoder.output_dim,
            language_dim=language_encoder.output_dim,
            action_dim=action_space.action_dim if hasattr(action_space, 'action_dim') else 7
        )
        
        # Value function for planning
        self.value_network = nn.Sequential(
            nn.Linear(vision_encoder.output_dim + language_encoder.output_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
        
        # Goal-conditioned planning
        self.goal_encoder = nn.Linear(language_encoder.output_dim, language_encoder.output_dim)
        
    def forward(self, images, text_instructions, goal_description=None):
        """
        Plan actions based on vision and language input
        """
        # Encode vision and language
        vision_features = self.vision_encoder(images)
        language_features = self.language_encoder(text_instructions)
        
        # Encode goal if provided
        if goal_description is not None:
            goal_features = self.language_encoder(goal_description)
            # Combine with language features
            combined_language = language_features + self.goal_encoder(goal_features)
        else:
            combined_language = language_features
        
        # Generate actions
        action_output = self.fusion_network(
            vision_features, 
            combined_language
        )
        
        # Calculate value for the current state-goal pair
        value_input = torch.cat([vision_features, combined_language], dim=-1)
        state_value = self.value_network(value_input)
        
        return {
            'actions': action_output['actions'],
            'confidence': action_output['confidence'],
            'value': state_value,
            'features': action_output['combined_features']
        }
    
    def replan(self, current_state, goal_state, failed_action_idx=None):
        """
        Replan when execution fails
        """
        # Adjust plan based on failure
        if failed_action_idx is not None:
            # Modify plan starting from failed action
            pass
        
        # Return revised plan
        return self.forward(current_state['images'], current_state['instructions'])

class PlanningWithUncertainty(nn.Module):
    """Action planning with uncertainty quantification"""
    def __init__(self, base_planner, num_samples=10):
        super(PlanningWithUncertainty, self).__init__()
        
        self.base_planner = base_planner
        self.num_samples = num_samples
        
    def forward(self, images, text_instructions):
        """
        Plan with uncertainty estimation using Monte Carlo sampling
        """
        self.base_planner.train()  # Enable dropout for uncertainty
        
        all_actions = []
        all_confidences = []
        
        for _ in range(self.num_samples):
            with torch.no_grad():
                output = self.base_planner(images, text_instructions)
                all_actions.append(output['actions'])
                all_confidences.append(output['confidence'])
        
        # Stack and compute statistics
        actions_tensor = torch.stack(all_actions, dim=0)
        confidences_tensor = torch.stack(all_confidences, dim=0)
        
        # Compute mean and uncertainty
        mean_actions = actions_tensor.mean(dim=0)
        action_std = actions_tensor.std(dim=0)
        
        mean_confidence = confidences_tensor.mean(dim=0)
        confidence_std = confidences_tensor.std(dim=0)
        
        return {
            'mean_actions': mean_actions,
            'action_uncertainty': action_std,
            'mean_confidence': mean_confidence,
            'confidence_uncertainty': confidence_std
        }
    
    def is_confident(self, images, text_instructions, threshold=0.7):
        """
        Check if the planner is confident enough to execute
        """
        output = self.forward(images, text_instructions)
        
        return output['mean_confidence'].mean().item() > threshold
```

## Spatial and Temporal Reasoning in Planning

### Spatial Reasoning for Action Planning

```python
import math

class SpatialReasoningEngine:
    """Engine for spatial reasoning in action planning"""
    def __init__(self):
        self.spatial_relations = {
            'distance': self._calculate_distance,
            'direction': self._calculate_direction,
            'orientation': self._calculate_orientation,
            'support': self._check_support,
            'containment': self._check_containment,
            'adjacency': self._check_adjacency
        }
    
    def _calculate_distance(self, obj1_pose, obj2_pose):
        """Calculate distance between two objects"""
        dx = obj1_pose['x'] - obj2_pose['x']
        dy = obj1_pose['y'] - obj2_pose['y']
        dz = obj1_pose['z'] - obj2_pose['z']
        return math.sqrt(dx*dx + dy*dy + dz*dz)
    
    def _calculate_direction(self, obj1_pose, obj2_pose):
        """Calculate direction from obj1 to obj2"""
        dx = obj2_pose['x'] - obj1_pose['x']
        dy = obj2_pose['y'] - obj1_pose['y']
        distance = math.sqrt(dx*dx + dy*dy)
        
        if distance > 0:
            return {'x': dx/distance, 'y': dy/distance, 'distance': distance}
        else:
            return {'x': 0, 'y': 0, 'distance': 0}
    
    def _calculate_orientation(self, obj_pose, reference_pose):
        """Calculate orientation relationship"""
        # Calculate relative orientation
        rel_x = obj_pose['x'] - reference_pose['x']
        rel_y = obj_pose['y'] - reference_pose['y']
        
        angle = math.atan2(rel_y, rel_x)
        return {
            'angle_radians': angle,
            'angle_degrees': math.degrees(angle),
            'relative_position': [rel_x, rel_y, obj_pose['z'] - reference_pose['z']]
        }
    
    def _check_support(self, object_pose, surface_pose, object_size, surface_size):
        """Check if object is supported by surface"""
        # Check horizontal overlap
        x_overlap = (abs(object_pose['x'] - surface_pose['x']) < 
                    (object_size['x'] + surface_size['x']) / 2)
        y_overlap = (abs(object_pose['y'] - surface_pose['y']) < 
                    (object_size['y'] + surface_size['y']) / 2)
        
        # Check vertical alignment (object should be on top of surface)
        vertical_alignment = (abs(object_pose['z'] - (surface_pose['z'] + surface_size['z']/2)) < 0.01)
        
        return x_overlap and y_overlap and vertical_alignment
    
    def _check_containment(self, object_pose, container_pose, object_size, container_size):
        """Check if object is contained by container"""
        x_contained = (abs(object_pose['x'] - container_pose['x']) < 
                      (container_size['x'] - object_size['x']) / 2)
        y_contained = (abs(object_pose['y'] - container_pose['y']) < 
                      (container_size['y'] - object_size['y']) / 2)
        z_contained = (abs(object_pose['z'] - container_pose['z']) < 
                      (container_size['z'] - object_size['z']) / 2)
        
        return x_contained and y_contained and z_contained
    
    def _check_adjacency(self, obj1_pose, obj2_pose, obj1_size, obj2_size, threshold=0.05):
        """Check if two objects are adjacent"""
        center1 = np.array([obj1_pose['x'], obj1_pose['y'], obj1_pose['z']])
        center2 = np.array([obj2_pose['x'], obj2_pose['y'], obj2_pose['z']])
        
        size1 = np.array([obj1_size['x'], obj1_size['y'], obj1_size['z']])
        size2 = np.array([obj2_size['x'], obj2_size['y'], obj2_size['z']])
        
        # Calculate minimum distance for adjacency
        min_distance = (size1 + size2) / 2 + threshold
        actual_distance = np.linalg.norm(center1 - center2)
        
        return actual_distance <= np.min(min_distance)

class SpatialActionPlanner:
    """Action planner that incorporates spatial reasoning"""
    def __init__(self, spatial_engine: SpatialReasoningEngine):
        self.spatial_engine = spatial_engine
        self.action_primitives = ActionPrimitives(None)  # Will be set with actual robot interface
    
    def plan_spatially_aware_action(self, instruction: str, scene_description: Dict):
        """
        Plan action considering spatial relationships
        """
        # Parse instruction to identify objects and spatial relations
        parsed_instruction = self._parse_spatial_instruction(instruction)
        
        # Extract relevant objects from scene
        relevant_objects = self._find_relevant_objects(parsed_instruction, scene_description)
        
        # Analyze spatial relationships
        spatial_analysis = self._analyze_spatial_relationships(relevant_objects)
        
        # Generate spatially-aware action plan
        action_plan = self._generate_spatial_action_plan(
            parsed_instruction, 
            spatial_analysis, 
            scene_description
        )
        
        return action_plan
    
    def _parse_spatial_instruction(self, instruction: str):
        """Parse spatial components from natural language instruction"""
        # This would use NLP techniques in practice
        # For this example, we'll do simple parsing
        
        components = {
            'action': None,
            'target_object': None,
            'reference_object': None,
            'spatial_relation': None,
            'direction': None
        }
        
        instruction_lower = instruction.lower()
        
        # Identify action
        if 'grasp' in instruction_lower or 'pick' in instruction_lower:
            components['action'] = 'grasp'
        elif 'place' in instruction_lower or 'put' in instruction_lower:
            components['action'] = 'place'
        elif 'move' in instruction_lower or 'go' in instruction_lower:
            components['action'] = 'navigate'
        
        # Identify objects and spatial relations
        words = instruction_lower.split()
        
        for i, word in enumerate(words):
            if word in ['the', 'a', 'an']:
                continue
            
            # Look for spatial relations
            if word in ['on', 'in', 'to', 'near', 'left', 'right', 'front', 'back']:
                components['spatial_relation'] = word
                if i > 0:
                    components['reference_object'] = words[i-1]
                if i < len(words) - 1:
                    components['target_object'] = words[i+1]
        
        # Identify directions
        if 'left' in instruction_lower:
            components['direction'] = 'left'
        elif 'right' in instruction_lower:
            components['direction'] = 'right'
        elif 'front' in instruction_lower or 'forward' in instruction_lower:
            components['direction'] = 'front'
        elif 'back' in instruction_lower or 'behind' in instruction_lower:
            components['direction'] = 'back'
        
        # If no target identified, try to infer from context
        if components['target_object'] is None:
            for word in words:
                if word in ['cup', 'bottle', 'book', 'box', 'object', 'item']:
                    components['target_object'] = word
                    break
        
        return components
    
    def _find_relevant_objects(self, parsed_instruction: Dict, scene_description: Dict):
        """Find objects in scene relevant to the instruction"""
        relevant = []
        
        # Look for target object
        if parsed_instruction['target_object']:
            for obj in scene_description.get('objects', []):
                if parsed_instruction['target_object'] in obj.get('name', '').lower():
                    relevant.append(obj)
        
        # Look for reference object
        if parsed_instruction['reference_object']:
            for obj in scene_description.get('objects', []):
                if parsed_instruction['reference_object'] in obj.get('name', '').lower():
                    relevant.append(obj)
        
        # If no specific objects found, return all objects
        if not relevant:
            relevant = scene_description.get('objects', [])
        
        return relevant
    
    def _analyze_spatial_relationships(self, objects: List[Dict]):
        """Analyze spatial relationships between objects"""
        analysis = {
            'distances': {},
            'directions': {},
            'supporting_relations': [],
            'containment_relations': [],
            'adjacent_objects': []
        }
        
        for i, obj1 in enumerate(objects):
            for j, obj2 in enumerate(objects):
                if i != j:
                    # Calculate distance
                    dist = self.spatial_engine._calculate_distance(
                        obj1['pose'], obj2['pose']
                    )
                    analysis['distances'][(obj1['id'], obj2['id'])] = dist
                    
                    # Calculate direction
                    direction = self.spatial_engine._calculate_direction(
                        obj1['pose'], obj2['pose']
                    )
                    analysis['directions'][(obj1['id'], obj2['id'])] = direction
                    
                    # Check support
                    if self.spatial_engine._check_support(
                        obj1['pose'], obj2['pose'],
                        obj1.get('size', {'x': 0.1, 'y': 0.1, 'z': 0.1}),
                        obj2.get('size', {'x': 0.1, 'y': 0.1, 'z': 0.1})
                    ):
                        analysis['supporting_relations'].append((obj1['id'], obj2['id']))
                    
                    # Check containment
                    if self.spatial_engine._check_containment(
                        obj1['pose'], obj2['pose'],
                        obj1.get('size', {'x': 0.1, 'y': 0.1, 'z': 0.1}),
                        obj2.get('size', {'x': 0.1, 'y': 0.1, 'z': 0.1})
                    ):
                        analysis['containment_relations'].append((obj1['id'], obj2['id']))
                    
                    # Check adjacency
                    if self.spatial_engine._check_adjacency(
                        obj1['pose'], obj2['pose'],
                        obj1.get('size', {'x': 0.1, 'y': 0.1, 'z': 0.1}),
                        obj2.get('size', {'x': 0.1, 'y': 0.1, 'z': 0.1})
                    ):
                        analysis['adjacent_objects'].append((obj1['id'], obj2['id']))
        
        return analysis
    
    def _generate_spatial_action_plan(self, parsed_instruction: Dict, 
                                    spatial_analysis: Dict, scene_description: Dict):
        """Generate action plan based on spatial analysis"""
        
        action_plan = []
        
        action = parsed_instruction['action']
        
        if action == 'grasp':
            # Find the target object
            target_obj = None
            for obj in scene_description.get('objects', []):
                if parsed_instruction['target_object'] in obj.get('name', '').lower():
                    target_obj = obj
                    break
            
            if target_obj:
                # Plan approach and grasp
                approach_action = {
                    'name': 'navigate_to_object',
                    'parameters': {'object_id': target_obj['id']},
                    'target_pose': self._calculate_approach_pose(target_obj)
                }
                
                grasp_action = {
                    'name': 'grasp_object',
                    'parameters': {
                        'object_id': target_obj['id'],
                        'grasp_type': 'top_down'
                    }
                }
                
                action_plan = [approach_action, grasp_action]
        
        elif action == 'place':
            # Determine placement location based on spatial relations
            reference_obj = None
            if parsed_instruction['reference_object']:
                for obj in scene_description.get('objects', []):
                    if parsed_instruction['reference_object'] in obj.get('name', '').lower():
                        reference_obj = obj
                        break
            
            if reference_obj:
                # Calculate placement pose relative to reference object
                placement_pose = self._calculate_placement_pose(parsed_instruction, reference_obj)
                
                place_action = {
                    'name': 'place_object',
                    'parameters': {
                        'target_pose': placement_pose,
                        'placement_type': parsed_instruction['spatial_relation']
                    }
                }
                
                action_plan = [place_action]
        
        elif action == 'navigate':
            # Navigate to a location relative to some object
            reference_obj = None
            if parsed_instruction['reference_object']:
                for obj in scene_description.get('objects', []):
                    if parsed_instruction['reference_object'] in obj.get('name', '').lower():
                        reference_obj = obj
                        break
            
            if reference_obj:
                navigate_pose = self._calculate_navigation_pose(
                    parsed_instruction, reference_obj
                )
                
                navigate_action = {
                    'name': 'navigate_to_location',
                    'parameters': {'target_pose': navigate_pose}
                }
                
                action_plan = [navigate_action]
        
        return action_plan
    
    def _calculate_approach_pose(self, object_info: Dict):
        """Calculate approach pose for grasping an object"""
        object_pose = object_info['pose']
        
        # Calculate approach pose 15cm above the object
        approach_pose = object_pose.copy()
        approach_pose['z'] += 0.15  # 15cm above object
        
        return approach_pose
    
    def _calculate_placement_pose(self, instruction: Dict, reference_obj: Dict):
        """Calculate placement pose based on spatial relation to reference object"""
        reference_pose = reference_obj['pose']
        
        # Default placement 10cm above reference object
        placement_pose = reference_pose.copy()
        placement_pose['z'] += 0.1  # 10cm above
        
        # Adjust based on spatial relation
        if instruction['spatial_relation'] == 'on':
            # Place directly on top
            placement_pose['z'] += reference_obj.get('size', {}).get('z', 0.1) / 2
        elif instruction['spatial_relation'] == 'in':
            # Place inside (centered)
            placement_pose['x'] = reference_pose['x']
            placement_pose['y'] = reference_pose['y']
        elif instruction['spatial_relation'] == 'near':
            # Place nearby
            placement_pose['x'] += 0.2  # Offset by 20cm
        elif instruction['direction'] == 'left':
            placement_pose['x'] -= 0.15
        elif instruction['direction'] == 'right':
            placement_pose['x'] += 0.15
        elif instruction['direction'] == 'front':
            placement_pose['y'] += 0.15
        elif instruction['direction'] == 'back':
            placement_pose['y'] -= 0.15
        
        return placement_pose
    
    def _calculate_navigation_pose(self, instruction: Dict, reference_obj: Dict):
        """Calculate navigation pose based on relation to reference object"""
        reference_pose = reference_obj['pose']
        
        nav_pose = reference_pose.copy()
        
        # Calculate offset based on direction
        if instruction['direction'] == 'left':
            nav_pose['x'] -= 0.5  # 50cm to the left
        elif instruction['direction'] == 'right':
            nav_pose['x'] += 0.5  # 50cm to the right
        elif instruction['direction'] == 'front':
            nav_pose['y'] += 0.5  # 50cm in front
        elif instruction['direction'] == 'back':
            nav_pose['y'] -= 0.5  # 50cm in back
        else:
            # Default: go to the location of the reference object
            pass
        
        return nav_pose
```

## Planning Under Uncertainty

### Probabilistic Action Planning

```python
import torch.distributions as dist

class ProbabilisticActionPlanner:
    """Action planner that handles uncertainty in perception and execution"""
    def __init__(self, base_planner):
        self.base_planner = base_planner
        self.uncertainty_threshold = 0.3  # Action threshold for high uncertainty
    
    def plan_with_uncertainty(self, vision_features, language_features, num_samples=100):
        """Plan actions while accounting for uncertainty"""
        # Sample possible action sequences
        action_samples = []
        
        for _ in range(num_samples):
            # Add noise to features to simulate uncertainty
            noisy_vision = vision_features + torch.randn_like(vision_features) * 0.01
            noisy_language = language_features + torch.randn_like(language_features) * 0.01
            
            # Get action from base planner
            output = self.base_planner(noisy_vision, noisy_language)
            action_samples.append(output['actions'])
        
        # Stack samples and compute statistics
        action_tensor = torch.stack(action_samples, dim=0)
        
        mean_action = action_tensor.mean(dim=0)
        action_std = action_tensor.std(dim=0)
        
        # Compute uncertainty (coefficient of variation)
        uncertainty = action_std / (torch.abs(mean_action) + 1e-8)
        
        return {
            'mean_action': mean_action,
            'action_std': action_std,
            'uncertainty': uncertainty,
            'is_very_uncertain': uncertainty.mean() > self.uncertainty_threshold
        }
    
    def robust_plan(self, vision_features, language_features, risk_tolerance=0.1):
        """Generate plan that minimizes risk under uncertainty"""
        # Get multiple possible plans with different uncertainty levels
        base_output = self.base_planner(vision_features, language_features)
        
        # Assess risk of the base plan
        uncertainty_analysis = self.plan_with_uncertainty(vision_features, language_features)
        
        if uncertainty_analysis['is_very_uncertain']:
            # Fall back to safer, more conservative action
            safe_action = self._generate_safe_action(vision_features, language_features)
            return {
                'action': safe_action,
                'confidence': 0.8,  # Conservative confidence
                'risk_level': 'low',
                'was_uncertain': True
            }
        else:
            # Return base plan with uncertainty assessment
            return {
                'action': base_output['actions'],
                'confidence': base_output['confidence'],
                'risk_level': 'normal',
                'was_uncertain': False
            }
    
    def _generate_safe_action(self, vision_features, language_features):
        """Generate a conservative/safe action when uncertain"""
        # For manipulation tasks, a safe action might be to return to home position
        # or to execute a conservative movement
        return torch.zeros_like(vision_features)[:7]  # 7-DOF robot: zero joints

class BeliefStateActionPlanner:
    """Action planner that maintains and updates belief about world state"""
    def __init__(self, initial_beliefs: Dict):
        self.beliefs = initial_beliefs  # Distribution over possible world states
        self.transition_model = self._create_transition_model()
        
    def _create_transition_model(self):
        """Create model of how actions change beliefs"""
        # This would be learned from data or defined based on physics
        return {
            'grasp_success_probability': 0.85,
            'navigation_success_probability': 0.95,
            'object_location_uncertainty': 0.05  # meters of uncertainty after movement
        }
    
    def update_beliefs(self, action_taken: str, observation: Dict):
        """Update beliefs based on action taken and observation received"""
        # Apply action model to update beliefs
        if action_taken.startswith('grasp'):
            self._update_belief_after_grasp(observation)
        elif action_taken.startswith('navigate'):
            self._update_belief_after_navigation(observation)
        elif action_taken.startswith('place'):
            self._update_belief_after_place(observation)
    
    def _update_belief_after_grasp(self, observation: Dict):
        """Update beliefs after grasping action"""
        # Update object state based on grasp result
        obj_id = observation.get('object_id')
        if obj_id and obj_id in self.beliefs['objects']:
            # Update probability of object being grasped
            grasp_success = observation.get('grasp_successful', False)
            if grasp_success:
                self.beliefs['objects'][obj_id]['is_grasped'] = True
                self.beliefs['objects'][obj_id]['location'] = self.beliefs['robot']['location']
            else:
                # Grasp failed, object location unchanged but probability distribution widened
                prior_location = self.beliefs['objects'][obj_id]['location']
                self.beliefs['objects'][obj_id]['location_uncertainty'] += 0.02
    
    def _update_belief_after_navigation(self, observation: Dict):
        """Update beliefs after navigation"""
        # Update robot location based on movement
        intended_displacement = observation.get('intended_displacement', [0, 0, 0])
        actual_displacement = observation.get('actual_displacement', intended_displacement)
        
        # Update robot location with some uncertainty
        self.beliefs['robot']['location'][0] += actual_displacement[0]
        self.beliefs['robot']['location'][1] += actual_displacement[1]
        self.beliefs['robot']['location'][2] += actual_displacement[2]
        
        # Increase uncertainty in object locations due to movement
        for obj_id in self.beliefs['objects']:
            self.beliefs['objects'][obj_id]['location_uncertainty'] += 0.01
    
    def _update_belief_after_place(self, observation: Dict):
        """Update beliefs after placing object"""
        obj_id = observation.get('object_id')
        if obj_id and obj_id in self.beliefs['objects']:
            place_location = observation.get('place_location')
            if place_location:
                self.beliefs['objects'][obj_id]['location'] = place_location
                self.beliefs['objects'][obj_id]['is_grasped'] = False
    
    def plan_with_beliefs(self, goal: str, vision_features, language_features):
        """Plan action considering current beliefs about world state"""
        # Use beliefs to weight possible plans
        high_probability_scenarios = self._get_likely_scenarios()
        
        best_plan = None
        best_expected_value = float('-inf')
        
        for scenario in high_probability_scenarios:
            # Adjust planning based on scenario
            adjusted_plan = self.base_planner(
                vision_features, 
                self._adjust_language_for_scenario(language_features, scenario)
            )
            
            # Calculate expected value of plan under this scenario
            expected_value = self._calculate_expected_value(adjusted_plan, scenario, goal)
            
            if expected_value > best_expected_value:
                best_expected_value = expected_value
                best_plan = adjusted_plan
        
        return best_plan
    
    def _get_likely_scenarios(self):
        """Get most likely world state scenarios based on beliefs"""
        scenarios = []
        
        # For each object, consider most likely location
        for obj_id, obj_beliefs in self.beliefs['objects'].items():
            scenario = {
                'object_locations': {obj_id: obj_beliefs['location']},
                'object_states': {obj_id: obj_beliefs.get('is_grasped', False)},
                'object_confidences': {obj_id: 1.0 - obj_beliefs.get('location_uncertainty', 0)}
            }
            scenarios.append(scenario)
        
        return scenarios
    
    def _adjust_language_for_scenario(self, language_features, scenario):
        """Adjust language features based on scenario (not implemented here)"""
        return language_features
    
    def _calculate_expected_value(self, plan, scenario, goal):
        """Calculate expected value of a plan under a scenario"""
        # Simplified: just return negative of uncertainty
        uncertainty = 0
        for obj_id, confidence in scenario['object_confidences'].items():
            uncertainty += (1 - confidence)
        
        return -uncertainty  # Lower uncertainty = higher value
```

## Execution Monitoring and Recovery

### Plan Execution and Monitoring

```python
class ExecutionMonitor:
    """Monitor plan execution and detect deviations"""
    def __init__(self):
        self.execution_history = []
        self.failure_threshold = 0.7  # Threshold for considering action failed
    
    def monitor_execution(self, action, expected_outcome, actual_outcome):
        """Monitor execution and detect deviations"""
        # Compare expected vs actual outcomes
        deviation = self._calculate_deviation(expected_outcome, actual_outcome)
        
        execution_record = {
            'action': action,
            'expected': expected_outcome,
            'actual': actual_outcome,
            'deviation': deviation,
            'timestamp': self._get_current_time()
        }
        
        self.execution_history.append(execution_record)
        
        # Check if deviation exceeds threshold
        if deviation > self.failure_threshold:
            return {
                'status': 'failed',
                'deviation': deviation,
                'suggested_recovery': self._suggest_recovery(action, actual_outcome)
            }
        
        return {
            'status': 'succeeded',
            'deviation': deviation
        }
    
    def _calculate_deviation(self, expected, actual):
        """Calculate deviation between expected and actual outcomes"""
        if isinstance(expected, dict) and isinstance(actual, dict):
            # Calculate deviation for each key
            total_deviation = 0
            count = 0
            
            for key in expected:
                if key in actual:
                    if isinstance(expected[key], (int, float)):
                        deviation = abs(expected[key] - actual[key])
                        total_deviation += deviation
                        count += 1
                    elif isinstance(expected[key], (list, tuple)):
                        if len(expected[key]) == len(actual[key]):
                            for exp_val, act_val in zip(expected[key], actual[key]):
                                if isinstance(exp_val, (int, float)):
                                    total_deviation += abs(exp_val - act_val)
                                    count += 1
                        else:
                            total_deviation += 1.0  # Full deviation for mismatched lengths
                            count += 1
            return total_deviation / count if count > 0 else 1.0
        else:
            # Simple comparison
            try:
                return abs(expected - actual) if isinstance(expected, (int, float)) else 0.5
            except:
                return 0.5  # Default for incomparable types
    
    def _suggest_recovery(self, failed_action, actual_outcome):
        """Suggest recovery action for failed action"""
        action_type = failed_action.get('name', '')
        
        if 'grasp' in action_type.lower():
            return {
                'recovery_action': 'retry_grasp_with_adjustment',
                'parameters': {
                    'adjustment_vector': [0.02, 0.02, 0.0],  # Small adjustment
                    'approach_angle_change': 15.0  # degrees
                }
            }
        elif 'navigate' in action_type.lower():
            return {
                'recovery_action': 'replan_navigation_with_new_path',
                'parameters': {
                    'new_goal_offset': [0.1, 0.1, 0.0]  # Small offset
                }
            }
        elif 'place' in action_type.lower():
            return {
                'recovery_action': 'retry_place_with_verification',
                'parameters': {
                    'verification_method': 'force_sensing',
                    'acceptable_force_range': [5, 15]  # Newtons
                }
            }
        else:
            return {
                'recovery_action': 'abort_and_request_help',
                'parameters': {}
            }
    
    def _get_current_time(self):
        """Get current timestamp (in real implementation, use proper time source)"""
        import time
        return time.time()

class RecoveryPlanner:
    """Plan recovery actions when execution fails"""
    def __init__(self, original_planner, monitor):
        self.original_planner = original_planner
        self.monitor = monitor
        self.recovery_strategies = {
            'grasp_failure': self._recover_grasp_failure,
            'navigation_failure': self._recover_navigation_failure,
            'collision_detected': self._recover_collision,
            'object_lost': self._recover_object_loss
        }
    
    def handle_execution_failure(self, failed_action, failure_info):
        """Handle execution failure and generate recovery plan"""
        # Analyze failure type
        failure_type = self._analyze_failure_type(failed_action, failure_info)
        
        # Get appropriate recovery strategy
        if failure_type in self.recovery_strategies:
            recovery_plan = self.recovery_strategies[failure_type](failed_action, failure_info)
        else:
            recovery_plan = self._general_recovery(failed_action, failure_info)
        
        return recovery_plan
    
    def _analyze_failure_type(self, action, failure_info):
        """Analyze the type of failure"""
        action_name = action.get('name', '').lower()
        deviation = failure_info.get('deviation', 0)
        
        if 'grasp' in action_name and deviation > 0.5:
            return 'grasp_failure'
        elif 'navigate' in action_name and deviation > 0.3:
            return 'navigation_failure'
        elif failure_info.get('collision', False):
            return 'collision_detected'
        elif failure_info.get('object_lost', False):
            return 'object_lost'
        else:
            return 'general_failure'
    
    def _recover_grasp_failure(self, failed_action, failure_info):
        """Recovery strategy for grasp failure"""
        recovery_plan = []
        
        # Retry with different grasp approach
        recovery_plan.append({
            'name': 'adjust_grasp_approach',
            'parameters': {
                'new_approach_direction': self._get_alternative_approach_direction(failed_action),
                'approach_distance': 0.02  # 2cm closer
            }
        })
        
        # Retry grasp
        recovery_plan.append(failed_action)  # Original grasp action
        
        return recovery_plan
    
    def _recover_navigation_failure(self, failed_action, failure_info):
        """Recovery strategy for navigation failure"""
        recovery_plan = []
        
        # Re-plan with different path
        recovery_plan.append({
            'name': 'replan_navigation',
            'parameters': {
                'path_planning_algorithm': 'RRT',
                'safety_margin': 0.2  # Increase safety margin
            }
        })
        
        # Execute new navigation plan
        recovery_plan.append(failed_action)  # Updated navigation action
        
        return recovery_plan
    
    def _recover_collision(self, failed_action, failure_info):
        """Recovery strategy for collision detection"""
        recovery_plan = []
        
        # Immediate safety action
        recovery_plan.append({
            'name': 'emergency_stop',
            'parameters': {}
        })
        
        # Re-assess environment
        recovery_plan.append({
            'name': 'environment_reassessment',
            'parameters': {
                'sensor_sweep': True,
                'update_map': True
            }
        })
        
        # Re-plan avoiding detected obstacles
        recovery_plan.append({
            'name': 'replan_with_constraints',
            'parameters': {
                'avoid_areas': failure_info.get('collision_area', []),
                'new_path_planner': True
            }
        })
        
        return recovery_plan
    
    def _recover_object_loss(self, failed_action, failure_info):
        """Recovery strategy for losing track of object"""
        recovery_plan = []
        
        # Look around for object
        recovery_plan.append({
            'name': 'search_for_object',
            'parameters': {
                'search_pattern': 'spiral',
                'search_radius': 0.5,
                'camera_angles': [0, 45, 90, 135, 180, 225, 270, 315]
            }
        })
        
        # Re-identify object
        recovery_plan.append({
            'name': 'reidentify_object',
            'parameters': {
                'reidentification_method': 'feature_matching',
                'confidence_threshold': 0.6
            }
        })
        
        if failure_info.get('object_was_grasped', False):
            # If object was grasped, it might have dropped
            recovery_plan.append({
                'name': 'check_for_drop',
                'parameters': {
                    'search_below_gripper': True,
                    'drop_area': '50cm_radius'
                }
            })
        
        return recovery_plan
    
    def _general_recovery(self, failed_action, failure_info):
        """General recovery strategy for unknown failures"""
        return [{
            'name': 'abort_and_request_assistance',
            'parameters': {
                'failure_description': str(failure_info),
                'action_description': str(failed_action)
            }
        }]
    
    def _get_alternative_approach_direction(self, action):
        """Get alternative approach direction for grasping"""
        # Default alternatives: side approach, different angle
        alternatives = ['side_approach', 'angled_approach_45', 'angled_approach_-45']
        
        # In real implementation, this would be based on object shape knowledge
        return alternatives[0]

# Example usage of the complete action planning system
def create_complete_vla_action_planning_system():
    """Create a complete VLA action planning system"""
    # Create individual components
    action_grammar = create_robot_action_grammar()
    task_planner = TaskPlanner(action_grammar)
    motion_planner = MotionPlanner(robot_config={'dof': 7, 'joint_limits': [...]} )
    hierarchical_planner = HierarchicalPlanner(task_planner, motion_planner)
    
    # Spatial reasoning
    spatial_engine = SpatialReasoningEngine()
    spatial_planner = SpatialActionPlanner(spatial_engine)
    
    # Execution monitoring
    monitor = ExecutionMonitor()
    recovery_planner = RecoveryPlanner(hierarchical_planner, monitor)
    
    return {
        'hierarchical_planner': hierarchical_planner,
        'spatial_planner': spatial_planner,
        'monitor': monitor,
        'recovery_planner': recovery_planner
    }
```

This comprehensive section on Action Planning in VLA Systems covers fundamental concepts like action representation and grammar, hierarchical planning approaches, neural action planning methods, spatial and temporal reasoning, planning under uncertainty, and execution monitoring with recovery strategies. The implementation provides practical code examples for each concept, demonstrating how to build robust action planning systems for robotics applications.