import pygame
import time
import numpy as np
from src.entities.individual import Individual
from src.entities.resources import Plant, Water
from src.simulation.grid import Grid

class World:
    def __init__(self, settings, render_settings=None):
        self.settings = settings
        self.render_settings = render_settings or {
            'debug_visualization': {
                'nn_update_indicator_duration_ms': 100,
                'sensor_update_indicator_duration_ms': 100
            },
            'performance': {
                'nn_update_groups': 4,
                'sensor_update_groups': 1
            }
        }
        
        self.width = settings['window']['width']
        self.height = settings['window']['height']
        
        self.individuals = []
        self.plants = []
        self.water = []
        
        # Initialize Grids
        # Cell size from simulation settings for spatial partitioning optimization
        self.cell_size = self.settings['simulation'].get('grid_cell_size', 50)
        self.grid_plants = Grid(self.width, self.height, self.cell_size)
        self.grid_water = Grid(self.width, self.height, self.cell_size)
        self.grid_individuals = Grid(self.width, self.height, self.cell_size)
        
        self.init_population()
        self.init_environment()
        
        # Performance stats
        self.reset_stats()
        
        # Neural Network Group Update Strategy
        self.nn_update_groups = self.render_settings['performance']['nn_update_groups']
        self.current_nn_group_idx = 0
        self.last_rebalance_time = time.time()
        
        # Sensor/Collision Group Update Strategy
        self.sensor_update_groups = self.render_settings['performance']['sensor_update_groups']
        self.current_sensor_group_idx = 0
        
        self.assign_groups()

    def reset_stats(self):
        self.stats = {
            'gpu_time': 0.0,
            'cpu_time': 0.0,
            'total_time': 0.0
        }

    def init_population(self):
        pop_size = self.settings['simulation']['population_size']
        for _ in range(pop_size):
            x = np.random.uniform(0, self.width)
            y = np.random.uniform(0, self.height)
            ind = Individual(x, y, self.settings)
            self.individuals.append(ind)
        
        # Initialize global state arrays for vectorized physics
        self._init_state_arrays()
        
    def assign_groups(self):
        """Assign each individual to random groups for staggered NN and sensor updates."""
        import random
        for ind in self.individuals:
            ind.nn_group_id = random.randint(0, max(0, self.nn_update_groups - 1))
            ind.sensor_group_id = random.randint(0, max(0, self.sensor_update_groups - 1))
    
    def rebalance_nn_groups(self):
        """Redistribute individuals evenly across NN groups only."""
        # Special case: if only 1 group, assign everyone to group 0
        if self.nn_update_groups <= 1:
            for ind in self.individuals:
                ind.nn_group_id = 0
            return
        
        # First, clamp any out-of-range group IDs
        for ind in self.individuals:
            ind.nn_group_id = min(ind.nn_group_id, self.nn_update_groups - 1)
        
        # Then shuffle and redistribute evenly
        import random
        shuffled = list(self.individuals)
        random.shuffle(shuffled)
        
        for idx, ind in enumerate(shuffled):
            ind.nn_group_id = idx % self.nn_update_groups
    
    def rebalance_sensor_groups(self):
        """Redistribute individuals evenly across sensor groups only."""
        # Special case: if only 1 group, assign everyone to group 0
        if self.sensor_update_groups <= 1:
            for ind in self.individuals:
                ind.sensor_group_id = 0
            return
        
        # First, clamp any out-of-range group IDs
        for ind in self.individuals:
            ind.sensor_group_id = min(ind.sensor_group_id, self.sensor_update_groups - 1)
        
        # Then shuffle and redistribute evenly
        import random
        shuffled = list(self.individuals)
        random.shuffle(shuffled)
        
        for idx, ind in enumerate(shuffled):
            ind.sensor_group_id = idx % self.sensor_update_groups
    
    def rebalance_groups(self):
        """Redistribute individuals evenly across both NN and sensor groups."""
        self.rebalance_nn_groups()
        self.rebalance_sensor_groups()
    
    def init_environment(self):
        # Generate clustered water
        num_water = self.settings['simulation']['water_count']
        for _ in range(num_water):
            cx = np.random.uniform(0, self.width)
            cy = np.random.uniform(0, self.height)
            self.water.append(Water(cx, cy, radius=np.random.uniform(15, 30)))

        # Generate clustered plants
        # We can pick a few centers and scatter plants around them
        num_plants = self.settings['simulation']['plant_count']
        num_clusters = 5
        
        for _ in range(num_plants):
            # 80% chance to be near a cluster center, 20% random
            if np.random.random() < 0.8:
                cluster_idx = np.random.randint(0, num_clusters)
                # Define cluster centers dynamically or just pick random points as centers on the fly
                # Let's just pick a random water spot or random point as cluster center
                center_x = (cluster_idx + 1) * (self.width / (num_clusters + 1))
                center_y = self.height / 2 + np.random.uniform(-200, 200)
                
                offset_x = np.random.normal(0, 50)
                offset_y = np.random.normal(0, 50)
                x = (center_x + offset_x) % self.width
                y = (center_y + offset_y) % self.height
            else:
                x = np.random.uniform(0, self.width)
                y = np.random.uniform(0, self.height)
                
            self.plants.append(Plant(x, y, self.settings['simulation']['plant_energy']))
    
    def _init_state_arrays(self):
        """Initialize or resize global state arrays based on current population."""
        n = len(self.individuals)
        self.pos_arr = np.zeros((n, 2), dtype=np.float32)
        self.vel_arr = np.zeros((n, 2), dtype=np.float32)
        self.angle_arr = np.zeros(n, dtype=np.float32)
        self.health_arr = np.zeros(n, dtype=np.float32)
        self._sync_state_from_objects()
    
    def _sync_state_from_objects(self):
        """Copy state from Individual objects to arrays."""
        for i, ind in enumerate(self.individuals):
            self.pos_arr[i] = [ind.x, ind.y]
            self.vel_arr[i] = ind.velocity
            self.angle_arr[i] = ind.angle
            self.health_arr[i] = ind.health
    
    def _sync_state_to_objects(self):
        """Copy state from arrays back to Individual objects."""
        for i, ind in enumerate(self.individuals):
            ind.x, ind.y = self.pos_arr[i]
            ind.velocity = self.vel_arr[i]
            ind.angle = self.angle_arr[i]
            ind.health = self.health_arr[i]
            ind.rect.center = (ind.x, ind.y)

    def update(self, dt):
        """Update the world state for one time step."""
        t0 = time.perf_counter()
        
        # Rebalance groups every 30 seconds
        current_time = time.time()
        if current_time - self.last_rebalance_time >= 30.0:
            self.rebalance_groups()
            self.last_rebalance_time = current_time
        
        # Prepare world state for sensors
        # Populate grids
        self.grid_plants.clear()
        for p in self.plants:
            self.grid_plants.add(p)
            
        self.grid_water.clear()
        for w in self.water:
            self.grid_water.add(w)
            
        # Remove dead individuals (unless immortal mode is enabled)
        immortal_mode = self.settings['simulation'].get('immortal_mode', False)
        if immortal_mode:
            # In immortal mode, clamp health to minimum of 1
            for ind in self.individuals:
                if ind.health < 1:
                    ind.health = 1
            # All individuals are considered alive in immortal mode
            self.individuals = self.individuals
        else:
            # Normal mode: remove dead individuals
            self.individuals = [ind for ind in self.individuals if ind.health > 0]
            
            # Adjust nn_update_groups if it's now greater than population
            if len(self.individuals) > 0:
                if self.nn_update_groups > len(self.individuals):
                    self.nn_update_groups = len(self.individuals)
                    self.rebalance_groups()
        
        self.grid_individuals.clear()
        for ind in self.individuals:
            self.grid_individuals.add(ind)
        
        # 1. Gather inputs from individuals in current SENSOR group
        self._init_state_arrays()
        
        sensor_group_indices = [i for i, ind in enumerate(self.individuals) if ind.sensor_group_id == self.current_sensor_group_idx]
        
        for i in sensor_group_indices:
            ind = self.individuals[i]
            inputs = ind.get_inputs({
                'plants': self.plants,
                'water': self.water,
                'individuals': self.individuals,
                'grid_plants': self.grid_plants,
                'grid_water': self.grid_water,
                'grid_individuals': self.grid_individuals
            })
            # Store inputs for later use (by NN)
            ind.last_inputs = inputs
            # Mark sensor update time
            ind.last_sensor_update = time.time()
            
            # Check collisions with plants (Staggered)
            # Using grid for collision is much faster: O(1) vs O(P)
            nearby_plants = self.grid_plants.get_nearby(ind.x, ind.y, ind.radius + 10) # 10 is max plant radius approx
            
            for plant in nearby_plants:
                if plant in self.plants: # Verify it still exists
                    dist = np.hypot(ind.x - plant.x, ind.y - plant.y)
                    if dist < (ind.radius + plant.radius):
                        ind.health += plant.energy
                        # Clamp health to max health from settings
                        max_h = self.settings['simulation'].get('max_health', 150)
                        if ind.health > max_h:
                            ind.health = max_h
                        
                        # Remove from main list and grid
                        if plant in self.plants:
                            self.plants.remove(plant)
                            self.grid_plants.remove(plant)
                            
                        # Respawn plant
                        self.spawn_plant()
        
        # Cycle to next sensor group
        self.current_sensor_group_idx = (self.current_sensor_group_idx + 1) % max(1, self.sensor_update_groups)
            
        # 2. Run Neural Networks ONLY for current NN group
        from src.ai.brain import BatchBrain
        
        t_nn_start = time.perf_counter()
        
        # Filter by NN group and get their indices
        nn_group_indices = [i for i, ind in enumerate(self.individuals) if ind.nn_group_id == self.current_nn_group_idx]
        
        # Decoupled: Run NN for everyone in the current NN group using their last known inputs
        active_indices = nn_group_indices
        
        if self.individuals and active_indices:
            active_individuals = [self.individuals[i] for i in active_indices]
            # Use stored last_inputs (which may be from this frame or previous frames)
            active_inputs = [ind.last_inputs for ind in active_individuals]
            
            if active_inputs:
                group_outputs = BatchBrain.forward(active_individuals, active_inputs)
            else:
                group_outputs = []
        else:
            group_outputs = []
            
        t1 = time.perf_counter()
        self.stats['gpu_time'] += (t1 - t_nn_start) * 1000.0
            
        # 3. Apply outputs to active individuals
        for idx, i in enumerate(active_indices):
            if idx < len(group_outputs):
                ind = self.individuals[i]
                ind.apply_outputs(group_outputs[idx])
                # Mark NN update time
                ind.last_nn_update = time.time()
                # Sync velocity and angle to arrays
                self.vel_arr[i] = ind.velocity
                self.angle_arr[i] = ind.angle
        
        # Cycle to next NN group
        self.current_nn_group_idx = (self.current_nn_group_idx + 1) % max(1, self.nn_update_groups)
        
        t2 = time.perf_counter()
        
        # 4. Vectorized Physics Update
        if len(self.individuals) > 0:
            # Update positions: pos += vel * dt
            self.pos_arr += self.vel_arr * dt
            
            # Boundary wrap (toroidal world)
            self.pos_arr[:, 0] %= self.width
            self.pos_arr[:, 1] %= self.height
            
            # Decay health
            decay = self.settings['simulation']['health_decay'] * dt
            self.health_arr -= decay
        
        # 5. Sync back to objects and handle collisions/death
        for i, ind in enumerate(self.individuals):
            # Sync physics state back to object
            ind.x, ind.y = self.pos_arr[i]
            ind.health = self.health_arr[i]
            ind.rect.center = (ind.x, ind.y)
        
        t3 = time.perf_counter()
        self.stats['cpu_time'] += (t3 - t2) * 1000.0 # ms
        self.stats['total_time'] += (t3 - t0) * 1000.0 # ms
        
        # Repopulate if empty (optional, to prevent empty screen)
        if len(self.individuals) == 0:
            self.init_population()

    def spawn_plant(self):
        x = np.random.uniform(0, self.width)
        y = np.random.uniform(0, self.height)
        self.plants.append(Plant(x, y, self.settings['simulation']['plant_energy']))

    def draw(self, screen):
        screen.fill((200, 200, 200)) # Background
        
        for w in self.water:
            w.draw(screen)
            
        for p in self.plants:
            p.draw(screen)
            
        for ind in self.individuals:
            ind.draw(screen)

    def handle_click(self, pos):
        # Find clicked individual
        for ind in self.individuals:
            dist = np.hypot(ind.x - pos[0], ind.y - pos[1])
            # Increased hit box for easier selection (5x radius = 40px)
            if dist < ind.radius * 5:
                # Deselect others
                for other in self.individuals:
                    other.selected = False
                ind.selected = True
                return ind
        
        # If clicked empty space, deselect all
        for ind in self.individuals:
            ind.selected = False
        return None
