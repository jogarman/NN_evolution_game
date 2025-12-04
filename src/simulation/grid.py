"""
Spatial Partitioning Module

This module implements a spatial grid for efficient proximity queries.
It divides the game world into fixed-size cells and stores references to entities
within those cells. This allows for O(1) average-case lookups for collision detection
and sensor ray casting, avoiding the O(N^2) complexity of checking all pairs.
"""

import math

class Grid:
    def __init__(self, width, height, cell_size):
        """
        Initialize the spatial grid.
        
        Args:
            width (int): World width
            height (int): World height
            cell_size (int): Size of each grid cell (should be larger than max entity radius)
        """
        self.width = width
        self.height = height
        self.cell_size = cell_size
        self.cols = math.ceil(width / cell_size)
        self.rows = math.ceil(height / cell_size)
        self.cells = {} # Dictionary mapping (col, row) -> list of entities

    def clear(self):
        """Clear all entities from the grid."""
        self.cells = {}

    def add(self, entity):
        """
        Add an entity to the grid.
        
        An entity might span multiple cells if it's on a boundary.
        For simplicity in this simulation (entities are small), we just add to the center cell.
        Or better, we add to all cells it touches.
        
        Args:
            entity: The entity to add. Must have x, y attributes.
        """
        # Simple point-based addition (center only)
        # This is faster and sufficient if we query a large enough radius
        col = int(entity.x // self.cell_size)
        row = int(entity.y // self.cell_size)
        
        # Handle wrapping if world is toroidal, but here we just clamp or ignore
        # The world logic handles wrapping, so coordinates are always 0..width
        
        key = (col, row)
        if key not in self.cells:
            self.cells[key] = []
        self.cells[key].append(entity)

    def remove(self, entity):
        """
        Remove an entity from the grid.
        
        Args:
            entity: The entity to remove. Must have x, y attributes.
        """
        col = int(entity.x // self.cell_size)
        row = int(entity.y // self.cell_size)
        key = (col, row)
        
        if key in self.cells:
            try:
                self.cells[key].remove(entity)
                # Cleanup empty cells to save memory
                if not self.cells[key]:
                    del self.cells[key]
            except ValueError:
                # Entity not found in the expected cell
                pass

    def get_nearby(self, x, y, radius):
        """
        Get all entities in cells that overlap with the given circle.
        
        Args:
            x (float): Center X
            y (float): Center Y
            radius (float): Search radius
            
        Returns:
            list: List of potentially colliding entities (candidates)
        """
        candidates = []
        
        # Calculate cell range
        min_col = int((x - radius) // self.cell_size)
        max_col = int((x + radius) // self.cell_size)
        min_row = int((y - radius) // self.cell_size)
        max_row = int((y + radius) // self.cell_size)
        
        # Iterate through relevant cells
        for c in range(min_col, max_col + 1):
            for r in range(min_row, max_row + 1):
                # Handle wrapping for toroidal world queries
                # If the world wraps, we should check wrapped coordinates.
                # For now, let's assume standard grid lookup.
                # If we want toroidal, we mod the indices.
                
                # Using modulo for toroidal lookup since the world is toroidal
                c_wrapped = c % self.cols
                r_wrapped = r % self.rows
                
                key = (c_wrapped, r_wrapped)
                if key in self.cells:
                    candidates.extend(self.cells[key])
                    
        return candidates
