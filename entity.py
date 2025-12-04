"""
Entity Module for Neuroevolutionary Simulation

This module defines all game entities: individuals (agents), plants (food), and water (obstacles).
Individuals use neural networks to process sensory information and make movement decisions.

Classes:
    Entity: Base class for all game objects
    Plant: Food source that provides energy to individuals
    Water: Obstacle that individuals must navigate around
    Individual: AI-controlled agent with neural network brain and ray-casting sensors

Key Features:
    - Ray-casting sensor system for environment perception
    - Neural network integration for decision-making
    - Physics-based movement with velocity and rotation
    - Health system with energy consumption and regeneration
    - Visual feedback (health bars, selection highlighting, sensor visualization)

Author: Generated for neuroevolutionary game project
Date: 2025-11-25
"""

import pygame
import numpy as np
import math
from brain import NeuralNetwork

class Entity:
    """
    Base class for all entities in the simulation.
    
    Provides basic position tracking and a placeholder for drawing.
    All game objects (individuals, plants, water) inherit from this class.
    
    Attributes:
        x (float): X-coordinate position in the world
        y (float): Y-coordinate position in the world
        rect (pygame.Rect): Bounding rectangle for collision detection
    """
    def __init__(self, x, y):
        """
        Initialize an entity at the specified position.
        
        Args:
            x (float): Initial X-coordinate
            y (float): Initial Y-coordinate
        """
        self.x = x
        self.y = y
        self.rect = pygame.Rect(x, y, 10, 10)  # Placeholder rect

    def draw(self, screen):
        """
        Draw the entity on the screen.
        
        Args:
            screen (pygame.Surface): Surface to draw on
            
        Note:
            This is a placeholder method. Subclasses should override this.
        """
        pass

class Plant(Entity):
    """
    Food source that provides energy to individuals.
    
    Plants are stationary entities that individuals can consume to restore health.
    When consumed, they respawn at a random location to maintain ecosystem balance.
    
    Attributes:
        energy (float): Amount of health restored when consumed
        radius (int): Visual size of the plant
        color (tuple): RGB color (green by default)
    """
    def __init__(self, x, y, energy):
        """
        Create a plant at the specified location.
        
        Args:
            x (float): X-coordinate position
            y (float): Y-coordinate position
            energy (float): Health points provided when consumed
        """
        super().__init__(x, y)
        self.energy = energy
        self.radius = 5
        self.color = (0, 255, 0)  # Green

    def draw(self, screen):
        """Draw the plant as a green circle."""
        pygame.draw.circle(screen, self.color, (int(self.x), int(self.y)), self.radius)

class Water(Entity):
    """
    Obstacle that individuals must navigate around.
    
    Water bodies are stationary obstacles detected by individual sensors.
    They don't directly harm individuals but affect navigation decisions.
    
    Attributes:
        radius (float): Size of the water body
        color (tuple): RGB color (blue by default)
    """
    def __init__(self, x, y, radius=20):
        """
        Create a water obstacle.
        
        Args:
            x (float): X-coordinate position
            y (float): Y-coordinate position
            radius (float): Size of the water body (default: 20)
        """
        super().__init__(x, y)
        self.radius = radius
        self.color = (0, 0, 255)  # Blue

    def draw(self, screen):
        """Draw the water as a blue circle."""
        pygame.draw.circle(screen, self.color, (int(self.x), int(self.y)), self.radius)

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
        
        # Brain setup
        self.base_ray_count = settings['sensors']['ray_count']
        
        # Determine input size based on selected sensor mode
        mode = settings['sensors'].get('selected_mode', 'THRESHOLD_50_25_10')
        self.sensor_mode = mode
        
        if mode == 'THRESHOLD_50_25_10':
            inputs_per_ray = 3
        elif mode == 'THRESHOLD_50_ONLY':
            inputs_per_ray = 2
        elif mode == 'LINEAR_COMPLEX':
            inputs_per_ray = 2
        else:
            inputs_per_ray = 1
            
        input_size = self.base_ray_count * inputs_per_ray
        hidden_sizes = settings['brain']['hidden_layers']
        output_size = 3 # Vx, Vy, Theta
        self.brain = NeuralNetwork(input_size, hidden_sizes, output_size)

        self.ray_count = self.base_ray_count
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
        Cast rays to detect nearby entities and generate sensor inputs.
        
        For each ray, calculates the distance to the nearest individual, water, and plant.
        Distances are normalized to [0, 1] where 1 = very close, 0 = far/not detected.
        
        Args:
            world_state (dict): Dictionary with 'plants', 'water', and 'individuals' lists
        
        Returns:
            np.ndarray: Flattened array of sensor values with shape (ray_count * 3,)
                       Format: [dist_ind_ray0, dist_water_ray0, dist_plant_ray0, 
                               dist_ind_ray1, dist_water_ray1, dist_plant_ray1, ...]
                       Padded with zeros if ray_count < base_ray_count (for performance)
        
        Note:
            ray_count may be dynamically reduced at high simulation speeds for performance.
            The output is always padded to base_ray_count * 3 to match network input size.
        """
        fov = self.settings['sensors']['fov']
        ray_count = getattr(self, 'ray_count', self.base_ray_count)
        max_dist = self.settings['sensors']['range']
        
        start_angle = -fov / 2
        step_angle = fov / (ray_count - 1) if ray_count > 1 else 0
        
        inputs = []
        
        for i in range(ray_count):
            ray_angle = self.angle + start_angle + i * step_angle
            rad_angle = math.radians(ray_angle)
            
            # Unit direction vector for this ray
            ray_dir = np.array([math.cos(rad_angle), math.sin(rad_angle)])
            
            # Gather data based on mode
            if self.sensor_mode == 'THRESHOLD_50_25_10':
                # Detect Plants primarily (Food)
                # Use grid if available
                if 'grid_plants' in world_state:
                    plants = world_state['grid_plants'].get_nearby(self.x, self.y, max_dist)
                else:
                    plants = world_state['plants']
                    
                dist_plant = self.ray_cast_type(ray_dir, max_dist, plants)
                target_dist = dist_plant
                
                # 3 Nodes per ray: <50, <25, <10
                inputs.extend([
                    1.0 if target_dist < 50 else 0.0,
                    1.0 if target_dist < 25 else 0.0,
                    1.0 if target_dist < 10 else 0.0
                ])
                
            elif self.sensor_mode == 'THRESHOLD_50_ONLY':
                # 2 Nodes per ray: Plant < 50, Individual < 50
                if 'grid_plants' in world_state:
                    plants = world_state['grid_plants'].get_nearby(self.x, self.y, max_dist)
                else:
                    plants = world_state['plants']
                    
                if 'grid_individuals' in world_state:
                    individuals = world_state['grid_individuals'].get_nearby(self.x, self.y, max_dist)
                else:
                    individuals = world_state['individuals']

                dist_plant = self.ray_cast_type(ray_dir, max_dist, plants)
                dist_indiv = self.ray_cast_type(ray_dir, max_dist, individuals, ignore_self=True)
                
                inputs.extend([
                    1.0 if dist_plant < 50 else 0.0,
                    1.0 if dist_indiv < 50 else 0.0
                ])
                
            elif self.sensor_mode == 'LINEAR_COMPLEX':
                # 2 Inputs: Plant, Individual
                if 'grid_plants' in world_state:
                    plants = world_state['grid_plants'].get_nearby(self.x, self.y, max_dist)
                else:
                    plants = world_state['plants']
                    
                if 'grid_individuals' in world_state:
                    individuals = world_state['grid_individuals'].get_nearby(self.x, self.y, max_dist)
                else:
                    individuals = world_state['individuals']

                dist_plant = self.ray_cast_type(ray_dir, max_dist, plants)
                dist_indiv = self.ray_cast_type(ray_dir, max_dist, individuals, ignore_self=True)
                
                inputs.extend([
                    1.0 - (dist_indiv / max_dist),
                    1.0 - (dist_plant / max_dist)
                ])
                
            else: # SIMPLE_DISTANCE
                # 1 Input: Nearest object
                if 'grid_plants' in world_state:
                    plants = world_state['grid_plants'].get_nearby(self.x, self.y, max_dist)
                else:
                    plants = world_state['plants']
                    
                if 'grid_individuals' in world_state:
                    individuals = world_state['grid_individuals'].get_nearby(self.x, self.y, max_dist)
                else:
                    individuals = world_state['individuals']

                dist_plant = self.ray_cast_type(ray_dir, max_dist, plants)
                dist_indiv = self.ray_cast_type(ray_dir, max_dist, individuals, ignore_self=True)
                
                min_d = min(dist_plant, dist_indiv)
                inputs.append(1.0 - (min_d / max_dist))
        
        # Pad with zeros if reduced ray count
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
        if self.selected:
            self.draw_rays(screen)

    def draw_rays(self, screen):
        """
        Visualize the individual's sensor rays (only when selected).
        
        Draws gray lines showing the direction and range of each sensor ray.
        This helps visualize what the individual can "see".
        
        Args:
            screen (pygame.Surface): Surface to draw on
        """
        fov = self.settings['sensors']['fov']
        ray_count = self.settings['sensors']['ray_count']
        max_dist = self.settings['sensors']['range']
        start_angle = -fov / 2
        step_angle = fov / (ray_count - 1) if ray_count > 1 else 0
        
        for i in range(ray_count):
            ray_angle = self.angle + start_angle + i * step_angle
            rad_angle = math.radians(ray_angle)
            end_x = self.x + math.cos(rad_angle) * max_dist
            end_y = self.y + math.sin(rad_angle) * max_dist
            pygame.draw.line(screen, (50, 50, 50), (int(self.x), int(self.y)), (int(end_x), int(end_y)), 1)
