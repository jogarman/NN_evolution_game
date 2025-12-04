import pygame
import numpy as np
import math
from .base import Entity
from src.ai.brain import NeuralNetwork

class Individual(Entity):
    """
    AI-controlled agent with neural network brain and sensory system.
    
    Individuals are the main actors in the simulation. They:
    - Perceive their environment using ray-casting sensors
    - Process sensory data through a neural network
    - Make movement decisions based on network outputs
    - Consume energy over time and must eat plants to survive
    - Can be selected by the user to visualize their brain and stats
    
    Attributes:
        settings (dict): Global simulation settings
        angle (float): Current facing direction in degrees (0-360)
        velocity (np.ndarray): Current velocity vector [vx, vy]
        health (float): Current health points (dies when <= 0)
        radius (int): Visual size and collision radius
        color (tuple): RGB color (red by default, yellow when selected)
        brain (NeuralNetwork): Neural network for decision-making
        base_ray_count (int): Original number of sensor rays
        ray_count (int): Current number of rays (may be reduced for performance)
        selected (bool): Whether this individual is currently selected by user
    """
    def __init__(self, x, y, settings):
        """
        Create an individual with a randomly initialized neural network.
        
        Args:
            x (float): Initial X-coordinate
            y (float): Initial Y-coordinate
            settings (dict): Global simulation settings containing:
                - simulation: health_decay, initial_health
                - sensors: ray_count, fov, range
                - brain: hidden_layers
                - physics: v_max, rotation_speed, friction
        """
        super().__init__(x, y)
        self.settings = settings
        self.angle = np.random.uniform(0, 360)
        self.velocity = np.zeros(2)
        self.health = settings['simulation']['initial_health']
        self.radius = 8
        self.color = (255, 0, 0)
        
        # Group assignments for staggered updates
        self.nn_group_id = 0
        self.sensor_group_id = 0
        
        # Visual debugging timestamps (for showing when NN/sensors update)
        self.last_nn_update = 0.0
        self.last_sensor_update = 0.0
        
        # Brain setup
        self.base_ray_count = settings['sensors']['ray_count']
        
        # Simplified Sensor Logic: 2 inputs per ray (Plant Dist, Individual Dist)
        inputs_per_ray = 2
            
        input_size = self.base_ray_count * inputs_per_ray
        hidden_sizes = settings['brain']['hidden_layers']
        output_size = 3 # Vx, Vy, Theta
        self.brain = NeuralNetwork(input_size, hidden_sizes, output_size)

        self.ray_count = self.base_ray_count
        
        # Initialize last_inputs with zeros (for decoupled updates)
        self.last_inputs = np.zeros(input_size)
        
        self.selected = False

    def update(self, dt, width, height):
        """
        Update individual's state for one time step.
        
        This method:
        1. Decreases health based on health_decay rate
        2. Updates position based on current velocity
        3. Wraps position around world boundaries (toroidal world)
        
        Args:
            dt (float): Time step in seconds
            width (int): World width for boundary wrapping
            height (int): World height for boundary wrapping
            
        Note:
            Velocity is set by think() method before update() is called.
        """
        # Decay health
        self.health -= self.settings['simulation']['health_decay'] * dt
        
        # Update position based on velocity (set by brain in think())
        self.x += self.velocity[0] * dt
        self.y += self.velocity[1] * dt
        
        # Boundary wrap (toroidal world)
        self.x %= width
        self.y %= height
        
        self.rect.center = (self.x, self.y)

    def get_inputs(self, world_state):
        """
        Calculate and return sensor inputs.
        
        Args:
            world_state (dict): Dictionary containing world entities
            
        Returns:
            np.ndarray: Sensor input vector
        """
        inputs = self.cast_rays(world_state)
        
        # Pad with zeros if reduced ray count
        expected_size = self.brain.input_size
        if len(inputs) < expected_size:
            inputs.extend([0.0] * (expected_size - len(inputs)))
            
        return np.array(inputs)

    def apply_outputs(self, outputs):
        """
        Update velocity and rotation based on neural network outputs.
        
        Args:
            outputs (np.ndarray): Output vector from neural network
        """
        # Interpret outputs as movement commands
        # Tanh outputs are -1 to 1. We treat > 0 as ON (1) and <= 0 as OFF (0) for boolean logic.
        
        v_forward_cmd = 1.0 if outputs[0] > 0 else 0.0
        v_forward = v_forward_cmd * self.settings['physics']['v_max']

        v_lateral_cmd = 0.0
        if outputs[1] > 0.5: v_lateral_cmd = 1.0   # Right
        elif outputs[1] < -0.5: v_lateral_cmd = -1.0 # Left
        v_lateral = v_lateral_cmd * (self.settings['physics']['v_max'] / 2)
        
        d_theta_cmd = 0.0
        if outputs[2] > 0.5: d_theta_cmd = 1.0 # Rotate CW
        elif outputs[2] < -0.5: d_theta_cmd = -1.0 # Rotate CCW
        d_theta = d_theta_cmd * self.settings['physics']['rotation_speed']
        
        # Update facing angle
        self.angle += d_theta
        
        # Convert local velocity (forward/lateral) to global velocity (vx, vy)
        rad_angle = math.radians(self.angle)
        c, s = math.cos(rad_angle), math.sin(rad_angle)
        
        # Forward vector: (cos, sin), Right vector: (-sin, cos)
        vx = v_forward * c + v_lateral * (-s)
        vy = v_forward * s + v_lateral * c
        
        self.velocity = np.array([vx, vy])
        
        # Store inputs for visualization (optional, if we pass them in)
        # self.last_inputs = inputs # We don't have inputs here anymore, need to handle visualization elsewhere

    def think(self, world_state):
        """
        Legacy method for backward compatibility or single-step execution.
        """
        inputs = self.get_inputs(world_state)
        outputs = self.brain.forward(inputs)
        self.apply_outputs(outputs)
        self.last_inputs = inputs

    def cast_rays(self, world_state):
        """
        Cast rays to detect nearby entities.
        
        Simplified Logic:
        - 2 Inputs per ray:
            1. Normalized distance to nearest Plant (1.0 = close, 0.0 = far/none)
            2. Normalized distance to nearest Individual (1.0 = close, 0.0 = far/none)
        """
        fov = self.settings['sensors']['fov']
        ray_count = getattr(self, 'ray_count', self.base_ray_count)
        max_dist = self.settings['sensors']['range']
        
        start_angle = -fov / 2 if ray_count > 1 else 0
        step_angle = fov / (ray_count - 1) if ray_count > 1 else 0
        
        inputs = []
        
        # Pre-fetch nearby entities from grids if available
        plants = world_state.get('grid_plants', {}).get_nearby(self.x, self.y, max_dist) if 'grid_plants' in world_state else world_state['plants']
        individuals = world_state.get('grid_individuals', {}).get_nearby(self.x, self.y, max_dist) if 'grid_individuals' in world_state else world_state['individuals']
        
        for i in range(ray_count):
            ray_angle = self.angle + start_angle + i * step_angle
            rad_angle = math.radians(ray_angle)
            ray_dir = np.array([math.cos(rad_angle), math.sin(rad_angle)])
            
            # 1. Distance to nearest Plant
            dist_plant = self.ray_cast_type(ray_dir, max_dist, plants)
            
            # 2. Distance to nearest Individual (ignoring self)
            dist_indiv = self.ray_cast_type(ray_dir, max_dist, individuals, ignore_self=True)
            
            # Normalize to [0, 1] where 1 is close
            inputs.extend([
                1.0 - (dist_plant / max_dist),
                1.0 - (dist_indiv / max_dist)
            ])
        
        # Pad with zeros if reduced ray count (for batch processing compatibility)
        expected_size = self.brain.input_size
        if len(inputs) < expected_size:
            inputs.extend([0.0] * (expected_size - len(inputs)))
            
        return inputs

    def ray_cast_type(self, ray_dir, max_dist, entities, ignore_self=False):
        """
        Find the nearest entity of a specific type along a ray.
        
        Uses line-circle intersection to determine if an entity is "hit" by the ray.
        Returns the distance to the nearest entity, or max_dist if none found.
        
        Args:
            ray_dir (np.ndarray): Normalized direction vector of the ray
            max_dist (float): Maximum detection range
            entities (list): List of entities to check (Plant, Water, or Individual)
            ignore_self (bool): If True, skip this individual (for detecting other individuals)
        
        Returns:
            float: Distance to nearest entity, or max_dist if none detected
        
        Algorithm:
            For each entity:
            1. Project entity position onto ray direction
            2. Find closest point on ray to entity center
            3. Check if distance from ray to center < entity radius
            4. Return distance to nearest intersecting entity
        """
        min_dist = max_dist
        
        # Simple line-circle intersection or just distance check if "ray sees through"
        # The prompt says "ray can see through everything", implying it finds the distance to objects along the ray.
        # But for "distance to an individual", if there are multiple, which one?
        # Usually "see through" means occlusion doesn't hide things, but we still probably want the *nearest* one along that ray.
        # Or maybe it sums them up? "Distance to an individual" implies a single value.
        # I will implement finding the nearest entity within a threshold angle of the ray.
        
        # Optimization: Filter by distance first
        # This is O(N) per ray per entity type. With 100 individuals and 5 rays, it's 500 checks. Doable.
        
        p_pos = np.array([self.x, self.y])
        
        for entity in entities:
            if ignore_self and entity is self:
                continue
                
            e_pos = np.array([entity.x, entity.y])
            to_entity = e_pos - p_pos
            dist = np.linalg.norm(to_entity)
            
            if dist > max_dist:
                continue
                
            # Check if entity is roughly in the direction of the ray
            # Project to_entity onto ray_dir
            # We treat the ray as a "cone" or just check line intersection with circle.
            # Let's use a simple angle check or distance from line.
            
            # Normalize to_entity
            if dist == 0: continue
            to_entity_dir = to_entity / dist
            
            # Dot product to get cos of angle
            dot = np.dot(ray_dir, to_entity_dir)
            
            # If dot is close to 1, it's in the ray direction.
            # Threshold depends on entity size and distance, but let's use a fixed narrow cone for simplicity
            # or strictly check line-circle intersection.
            
            # Line-Circle intersection:
            # Vector from ray origin to circle center: to_entity
            # Project to_entity onto ray_dir: proj_len = dot(to_entity, ray_dir)
            # Closest point on line to center: closest = p_pos + proj_len * ray_dir
            # Distance from closest to center: dist_to_line = norm(closest - e_pos)
            
            proj_len = np.dot(to_entity, ray_dir)
            
            if proj_len < 0: continue # Behind
            
            closest_point = p_pos + proj_len * ray_dir
            dist_to_line = np.linalg.norm(closest_point - e_pos)
            
            if dist_to_line < entity.radius:
                if dist < min_dist:
                    min_dist = dist
                    
        return min_dist

    def draw(self, screen):
        """
        Render the individual on the screen.
        
        Draws:
        - Body circle (yellow if selected, red otherwise)
        - Direction indicator line
        - Health bar (red background, green foreground)
        - Sensor rays (if selected)
        
        Args:
            screen (pygame.Surface): Surface to draw on
        """
        # Draw body (yellow when selected, red otherwise)
        color = (255, 255, 0) if self.selected else self.color
        pygame.draw.circle(screen, color, (int(self.x), int(self.y)), self.radius)
        
        # Draw direction indicator
        end_x = self.x + math.cos(math.radians(self.angle)) * self.radius * 1.5
        end_y = self.y + math.sin(math.radians(self.angle)) * self.radius * 1.5
        pygame.draw.line(screen, (0, 0, 0), (int(self.x), int(self.y)), (int(end_x), int(end_y)), 2)
        
        # Debug visualization: show when NN and sensors were updated
        import time
        current_time = time.time()
        
        # Get durations from settings (convert ms to seconds)
        nn_duration = self.settings.get('render_settings', {}).get('debug_visualization', {}).get('nn_update_indicator_duration_ms', 100) / 1000.0
        sensor_duration = self.settings.get('render_settings', {}).get('debug_visualization', {}).get('sensor_update_indicator_duration_ms', 100) / 1000.0
        
        # Black circle above (NN execution)
        if current_time - self.last_nn_update < nn_duration:
            pygame.draw.circle(screen, (0, 0, 0), (int(self.x), int(self.y - 5)), 5)
        
        # Blue circle below (Sensor update)
        if current_time - self.last_sensor_update < sensor_duration:
            pygame.draw.circle(screen, (0, 0, 255), (int(self.x), int(self.y + 5)), 5)
        
        # Draw health bar
        bar_width = 20
        bar_height = 4
        bar_x = self.x - bar_width / 2
        bar_y = self.y + self.radius + 5
        
        max_health = self.settings['simulation']['initial_health']
        health_pct = max(0, min(1, self.health / max_health))
        
        # Background (red) and foreground (green)
        pygame.draw.rect(screen, (255, 0, 0), (int(bar_x), int(bar_y), int(bar_width), int(bar_height)))
        pygame.draw.rect(screen, (0, 255, 0), (int(bar_x), int(bar_y), int(bar_width * health_pct), int(bar_height)))
        
        # Draw sensor rays if selected
        self.draw_rays(screen)

    def draw_rays(self, screen):
        """
        Visualize the individual's sensor rays.
        
        Draws lines showing the direction and range of each sensor ray.
        - Green: Detecting Plant (closer or only object)
        - Red: Detecting Individual (closer)
        - Gray: Nothing detected
        """
    
        fov = self.settings['sensors']['fov']
        # Always show all rays in visualization (not affected by dynamic optimization)
        ray_count = self.base_ray_count
        max_dist = self.settings['sensors']['range']
        start_angle = -fov / 2 if ray_count > 1 else 0
        step_angle = fov / (ray_count - 1) if ray_count > 1 else 0
        
        # Ensure last_inputs is available and has enough data
        inputs = getattr(self, 'last_inputs', [])
        inputs_per_ray = 2
        
        for i in range(ray_count):
            ray_angle = self.angle + start_angle + i * step_angle
            rad_angle = math.radians(ray_angle)
            end_x = self.x + math.cos(rad_angle) * max_dist
            end_y = self.y + math.sin(rad_angle) * max_dist
            
            # Default color: Gray
            color = (50, 50, 50)
            
            # Check detection if inputs are available
            # Index for this ray's inputs
            idx_start = i * inputs_per_ray
            if idx_start + 1 < len(inputs):
                # Check if either Plant (idx) or Individual (idx+1) is detected
                # Values are 1.0 - (dist/max), so > 0.01 means detected (small threshold for FP errors)
                val_plant = inputs[idx_start]
                val_indiv = inputs[idx_start + 1]
                
                if val_plant > 0.01 or val_indiv > 0.01:
                    # Prioritize the closer object (higher value)
                    if val_plant >= val_indiv:
                        color = (0, 255, 0) # Green for Plant
                    else:
                        color = (255, 0, 0) # Red for Individual
            
            pygame.draw.line(screen, color, (int(self.x), int(self.y)), (int(end_x), int(end_y)), 1)

