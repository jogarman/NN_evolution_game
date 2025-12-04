
import sys
import os
import json
import numpy as np

# Mock pygame to avoid display issues
import unittest.mock
sys.modules['pygame'] = unittest.mock.MagicMock()

from src.simulation.world import World

def test_rebalancing():
    # Mock settings
    settings = {
        'window': {'width': 100, 'height': 100, 'fps': 30},
        'simulation': {
            'population_size': 20,
            'plant_count': 10,
            'health_decay': 0.1,
            'plant_energy': 10,
            'initial_health': 100,
            'water_count': 0,
            'grid_cell_size': 50
        },
        'physics': {'v_max': 5, 'rotation_speed': 5, 'friction': 0.9},
        'sensors': {'fov': 90, 'range': 50, 'ray_count': 3},
        'brain': {'hidden_layers': []}
    }
    
    render_settings = {
        'debug_visualization': {},
        'performance': {'nn_update_groups': 1, 'sensor_update_groups': 1}
    }
    
    print("Initializing World...")
    world = World(settings, render_settings)
    print(f"Initial Population: {len(world.individuals)}")
    
    # Test 1: Increase to 2 groups
    print("\n--- Test 1: Set Sensor Groups to 2 ---")
    world.sensor_update_groups = 2
    world.rebalance_groups()
    
    # Test 2: Increase to 3 groups
    print("\n--- Test 2: Set Sensor Groups to 3 ---")
    world.sensor_update_groups = 3
    world.rebalance_groups()
    
    # Test 3: Increase to 10 groups
    print("\n--- Test 3: Set Sensor Groups to 10 ---")
    world.sensor_update_groups = 10
    world.rebalance_groups()

if __name__ == "__main__":
    test_rebalancing()
