import torch
import numpy as np
import math

# Detect device
DEVICE = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')

class GPUSensors:
    """
    Handles vectorized ray casting on the GPU using PyTorch.
    
    This class replaces the CPU-based individual ray casting by computing
    intersections for all individuals and all rays in parallel.
    """
    def __init__(self, settings):
        self.settings = settings
        self.fov = settings['sensors']['fov']
        self.ray_count = settings['sensors']['ray_count']
        self.max_dist = settings['sensors']['range']
        self.sensor_mode = settings['sensors'].get('selected_mode', 'THRESHOLD_50_25_10')
        
        # Precompute ray angles relative to agent heading
        # Shape: (1, ray_count)
        start_angle = -self.fov / 2
        step_angle = self.fov / (self.ray_count - 1) if self.ray_count > 1 else 0
        
        angles = [start_angle + i * step_angle for i in range(self.ray_count)]
        self.relative_angles = torch.tensor(angles, device=DEVICE, dtype=torch.float32).deg2rad().unsqueeze(0)
        
    def compute_inputs(self, agents_pos, agents_angle, plants_pos, water_pos=None):
        """
        Compute sensor inputs for a batch of agents.
        
        Args:
            agents_pos (torch.Tensor): (N, 2) positions of agents
            agents_angle (torch.Tensor): (N,) angles of agents in degrees
            plants_pos (torch.Tensor): (M, 2) positions of plants
            water_pos (torch.Tensor): (K, 2) positions of water (optional)
            
        Returns:
            torch.Tensor: (N, input_size) tensor of sensor inputs
        """
        if len(agents_pos) == 0:
            return torch.empty((0, self.get_input_size()), device=DEVICE)
            
        N = len(agents_pos)
        
        # 1. Calculate ray directions for all agents
        # agents_angle shape: (N,) -> (N, 1)
        # relative_angles shape: (1, R)
        # global_angles shape: (N, R)
        global_angles = agents_angle.unsqueeze(1).deg2rad() + self.relative_angles
        
        # Ray direction vectors: (N, R, 2)
        ray_dirs = torch.stack([torch.cos(global_angles), torch.sin(global_angles)], dim=2)
        
        # 2. Calculate distances to plants
        # We need to find the nearest plant for each ray
        # This is the most expensive part: N agents * R rays * M plants
        # Optimization: We can filter plants by distance first, or use a grid system on GPU?
        # For now, let's do brute force vectorized, it's fast on GPU for M < 1000
        
        dist_plants = self._cast_rays_batch(agents_pos, ray_dirs, plants_pos)
        
        # 3. Calculate distances to other agents (if needed)
        # We pass agents_pos as targets, but we need to mask self-detection
        # For simplicity in v1, let's just use the same function and ignore very small distances (self)
        dist_agents = self._cast_rays_batch(agents_pos, ray_dirs, agents_pos, ignore_self=True)
        
        # 4. Process distances into inputs based on mode
        inputs = self._process_inputs(dist_plants, dist_agents)
        
        return inputs
        
    def _cast_rays_batch(self, origins, directions, targets, ignore_self=False):
        """
        Cast rays from origins in given directions to find nearest targets.
        
        Args:
            origins: (N, 2)
            directions: (N, R, 2) normalized
            targets: (M, 2)
            ignore_self: bool, if True, ignore targets very close to origin (dist < epsilon)
            
        Returns:
            (N, R) distances to nearest target for each ray
        """
        if len(targets) == 0:
            return torch.full((origins.shape[0], directions.shape[1]), self.max_dist, device=DEVICE)
            
        # Expand dimensions for broadcasting
        # Origins: (N, 1, 1, 2)
        # Directions: (N, R, 1, 2)
        # Targets: (1, 1, M, 2)
        
        O = origins.unsqueeze(1).unsqueeze(2)
        D = directions.unsqueeze(2)
        T = targets.unsqueeze(0).unsqueeze(0)
        
        # Vector from origin to target: (N, 1, M, 2)
        # Note: We don't broadcast R yet to save memory, we do it later?
        # Actually, O is (N, 2). T is (M, 2).
        # OT = T - O -> (N, M, 2) vector from each agent to each target
        
        OT = targets.unsqueeze(0) - origins.unsqueeze(1) # (N, M, 2)
        
        # Calculate distance squared to all targets
        # dist_sq = (OT ** 2).sum(dim=2) # (N, M)
        
        # Filter targets that are too far (optimization)
        # This might be tricky to vectorize efficiently with dynamic shapes.
        # Let's stick to full matrix for now.
        
        # Project OT onto Ray Directions
        # We need D: (N, R, 2)
        # We want dot product of OT and D for each ray
        # OT: (N, M, 2) -> (N, 1, M, 2)
        # D: (N, R, 2) -> (N, R, 1, 2)
        # Dot: (N, R, M)
        
        # This tensor (N, R, M) can be large.
        # 100 agents * 5 rays * 100 plants = 50,000 floats. Tiny.
        # 1000 agents * 30 rays * 1000 plants = 30,000,000 floats. 120MB. Doable on GPU.
        
        OT_expanded = OT.unsqueeze(1) # (N, 1, M, 2)
        D_expanded = D # (N, R, 1, 2)
        
        # Projection length (distance along the ray)
        proj = (OT_expanded * D_expanded).sum(dim=3) # (N, R, M)
        
        # Filter 1: Must be in front of the ray (proj > 0)
        # Filter 2: Must be within max_dist
        mask = (proj > 0) & (proj < self.max_dist)
        
        if ignore_self:
            # Filter 3: Distance must be > epsilon (to avoid detecting self)
            # Distance from origin to target
            dist_to_target = torch.norm(OT_expanded, dim=3) # (N, 1, M) - broadcasted over R
            mask = mask & (dist_to_target > 1.0)
            
        # Perpendicular distance to the line
        # Closest point on line: P = O + proj * D
        # Vector from T to P: TP = P - T = (O - T) + proj * D = -OT + proj * D
        # dist_perp^2 = ||TP||^2
        
        # Optimization: dist_perp^2 = ||OT||^2 - proj^2
        dist_sq = (OT_expanded ** 2).sum(dim=3) # (N, 1, M)
        perp_sq = dist_sq - (proj ** 2)
        
        # Filter 3: Perpendicular distance must be < target radius
        # Assume fixed radius for now (e.g., 10) or pass it in.
        # Let's use a generous hit radius for rays, say 15.
        hit_radius_sq = 15.0 ** 2
        mask = mask & (perp_sq < hit_radius_sq) & (perp_sq >= 0)
        
        # Apply mask: set proj to max_dist where mask is False
        valid_proj = torch.where(mask, proj, torch.tensor(float('inf'), device=DEVICE))
        
        # Find minimum distance for each ray
        min_dists, _ = torch.min(valid_proj, dim=2) # (N, R)
        
        # Cap at max_dist
        min_dists = torch.clamp(min_dists, 0, self.max_dist)
        
        return min_dists

    def _process_inputs(self, dist_plants, dist_agents):
        """
        Process raw distances into neural network inputs based on sensor mode.
        """
        # Normalize distances: 0 = far, 1 = close
        # (N, R)
        norm_plants = 1.0 - (dist_plants / self.max_dist)
        norm_agents = 1.0 - (dist_agents / self.max_dist)
        
        # Ensure range [0, 1]
        norm_plants = torch.clamp(norm_plants, 0.0, 1.0)
        norm_agents = torch.clamp(norm_agents, 0.0, 1.0)
        
        if self.sensor_mode == 'THRESHOLD_50_25_10':
            # 3 inputs per ray: <50, <25, <10
            # dist_plants is in world units
            
            # Thresholds
            t1 = (dist_plants < 50).float()
            t2 = (dist_plants < 25).float()
            t3 = (dist_plants < 10).float()
            
            # Stack: (N, R, 3)
            inputs = torch.stack([t1, t2, t3], dim=2)
            # Flatten: (N, R*3)
            return inputs.view(inputs.shape[0], -1)
            
        elif self.sensor_mode == 'THRESHOLD_50_ONLY':
            # 2 inputs per ray: Plant < 50, Agent < 50
            p1 = (dist_plants < 50).float()
            a1 = (dist_agents < 50).float()
            
            inputs = torch.stack([p1, a1], dim=2)
            return inputs.view(inputs.shape[0], -1)
            
        elif self.sensor_mode == 'LINEAR_COMPLEX':
            # 2 inputs per ray: Linear Plant, Linear Agent
            inputs = torch.stack([norm_agents, norm_plants], dim=2)
            return inputs.view(inputs.shape[0], -1)
            
        else: # SIMPLE_DISTANCE (default fallback)
            # 1 input per ray: Max of plant or agent signal
            # (N, R)
            combined = torch.max(norm_plants, norm_agents)
            return combined
            
    def get_input_size(self):
        if self.sensor_mode == 'THRESHOLD_50_25_10':
            return self.ray_count * 3
        elif self.sensor_mode == 'THRESHOLD_50_ONLY':
            return self.ray_count * 2
        elif self.sensor_mode == 'LINEAR_COMPLEX':
            return self.ray_count * 2
        else:
            return self.ray_count
