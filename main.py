"""
Main Game Loop for Neuroevolutionary Simulation

This module contains the main entry point and game loop for the simulation.
It handles:
- Window initialization and rendering
- User input (pause, speed control, individual selection)
- Neural network visualization
- Performance optimization (dynamic ray count, sub-stepping)

Controls:
    SPACE: Pause/Resume simulation
    1: Set speed to x1 (normal)
    2: Set speed to x5
    3: Set speed to x20
    4: Set speed to x100
    S: Toggle Stats Display
    LEFT CLICK: Select/deselect individual (shows brain and stats)

Author: Generated for neuroevolutionary game project
Date: 2025-11-25
"""

import pygame
import json
import sys
import time
import numpy as np
import multiprocessing
import os
import queue # For queue.Full exception
from src.simulation.world import World
from src.ui.visualization import draw_brain
from src.ui.stats_window import run_stats_process
from src.ui.nn_window import run_nn_window_process
from src.ui.groups_window import run_groups_window_process

def load_settings():
    """
    Load simulation settings from settings.json.
    
    Returns:
        dict: Configuration dictionary containing:
            - window: width, height, fps
            - simulation: population_size, plant_count, water_count, health_decay, etc.
            - physics: v_max, rotation_speed, friction
            - sensors: fov, range, ray_count
            - brain: hidden_layers
    """
    with open('settings.json', 'r') as f:
        return json.load(f)

def load_render_settings():
    """
    Load render and performance settings from render_settings.json.
    
    Returns:
        dict: Configuration dictionary containing:
            - debug_visualization: indicator durations
            - performance: nn_update_groups, sensor_update_groups
    """
    with open('render_settings.json', 'r') as f:
        return json.load(f)

def main():
    """
    Main game loop.
    
    Initializes Pygame, creates the world, and runs the main update/render loop.
    Handles user input, updates simulation state, and renders everything to screen.
    
    Performance optimizations:
    - Sub-stepping: Breaks large time steps into smaller ones for physics stability
    - Dynamic ray count: Reduces sensor rays at high speeds to maintain frame rate
    - Speed multipliers: 1x, 5x, 20x, 100x simulation speed
    
    The loop continues until the user closes the window.
    """
    # Position main window on the left
    os.environ['SDL_VIDEO_WINDOW_POS'] = "0,50"
    
    pygame.init()
    settings = load_settings()
    render_settings = load_render_settings()
    
    # Add render_settings to main settings for easy access by entities
    settings['render_settings'] = render_settings
    
    width = settings['window']['width']
    height = settings['window']['height']
    fps = settings['window']['fps']
    
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Natural Evolution Simulation")
    clock = pygame.time.Clock()
    
    # Create world with both settings
    world = World(settings, render_settings)
    
    # Start Stats Process
    stats_queue = multiprocessing.Queue()
    stats_process = multiprocessing.Process(target=run_stats_process, args=(stats_queue,))
    stats_process.start()
    
    # Start Neural Network Window Process
    # Use maxsize to prevent memory buildup if consumer is slow
    nn_queue = multiprocessing.Queue(maxsize=5)
    nn_process = multiprocessing.Process(target=run_nn_window_process, args=(nn_queue,))
    nn_process.start()
    
    # Start Groups Window Process
    # groups_queue = multiprocessing.Queue(maxsize=5)
    # groups_process = multiprocessing.Process(target=run_groups_window_process, args=(groups_queue,))
    # groups_process.start()
    
    # Stats Aggregation
    stats_accumulator = {
        'gpu_time': 0.0,
        'cpu_time': 0.0,
        'total_time': 0.0,
        'frames': 0
    }
    last_stats_send_time = time.time()
    
    # def send_group_data():
    #     """Helper to send group assignment data to groups window."""
    #     try:
    #         group_data = {
    #             'nn_groups': world.nn_update_groups,
    #             'nn_assignments': [ind.nn_group_id for ind in world.individuals],
    #             'sensor_groups': world.sensor_update_groups,
    #             'sensor_assignments': [ind.sensor_group_id for ind in world.individuals],
    #             'num_individuals': len(world.individuals)
    #         }
    #         groups_queue.put_nowait(group_data)
    #     except:
    #         pass  # Queue full or other error
    # 
    # # Send initial group data
    # send_group_data()
    
    
    running = True
    paused = False
    show_stats = False
    selected_ind = None
    speed_multiplier = settings['simulation'].get('speed_multiplier', 1)
    elapsed_time = 0.0  # Simulation time in seconds
    
    font = pygame.font.SysFont(None, 24)

    while running:
        # Fixed time step for physics stability is better, but for now we use dt from clock
        # To simulate faster, we just run the update loop multiple times with the same dt
        # or we could scale dt. Scaling dt is risky for physics (tunneling).
        # Running multiple updates is safer.
        
        raw_dt = clock.tick(fps) / 1000.0 
        # Cap dt to avoid spiral of death if lag occurs
        dt = min(raw_dt, 0.1)
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_s:
                    show_stats = not show_stats
                elif event.key == pygame.K_PLUS or event.key == pygame.K_KP_PLUS or event.key == pygame.K_EQUALS:
                    speed_multiplier += 1
                elif event.key == pygame.K_BACKQUOTE:  # ` key to decrease speed
                    speed_multiplier = max(1, speed_multiplier - 1)
                # NN Group controls (using unicode characters)
                elif event.unicode == 'ç':  # Increase groups
                    # Limit to number of individuals
                    max_groups = max(1, len(world.individuals))
                    world.nn_update_groups = min(world.nn_update_groups + 1, max_groups)
                    world.rebalance_nn_groups()
                    # send_group_data()
                elif event.unicode == '´':  # Decrease groups
                    world.nn_update_groups = max(1, world.nn_update_groups - 1)
                    # CRITICAL: Always rebalance when decreasing to avoid orphaned individuals
                    world.rebalance_nn_groups()
                    # send_group_data()
                # Sensor Group controls
                elif event.unicode == '.':  # Increase sensor groups
                    max_groups = max(1, len(world.individuals))
                    world.sensor_update_groups = min(world.sensor_update_groups + 1, max_groups)
                    world.rebalance_sensor_groups()
                    # send_group_data()
                elif event.unicode == ',':  # Decrease sensor groups
                    world.sensor_update_groups = max(1, world.sensor_update_groups - 1)
                    world.rebalance_sensor_groups()
                    # send_group_data()
                else:
                    # Dynamic speed control (Keys 1-9)
                    speed_levels = settings['simulation'].get('speed_levels', [1, 5, 20, 100])
                    for i, speed in enumerate(speed_levels):
                        if i >= 9: break # Only support 1-9
                        if event.key == getattr(pygame, f"K_{i+1}"):
                            speed_multiplier = speed
                            break
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1: # Left click
                    # Check for stats button click
                    if not show_stats and 10 <= event.pos[0] <= 90 and 10 <= event.pos[1] <= 40:
                        show_stats = True
                    else:
                        selected_ind = world.handle_click(event.pos)
        
        # Store original ray count once
        if 'original_ray_count' not in locals():
            original_ray_count = settings['sensors']['ray_count']
        # Adjust ray count based on speed multiplier (fewer rays at high speeds)
        dynamic_ray_count = max(1, int(original_ray_count / speed_multiplier))
        # Update each individual's ray count (network input size stays constant)
        for ind in world.individuals:
            ind.ray_count = dynamic_ray_count
        # Update simulation (multiple substeps if speed is high)
        max_substep = 0.02  # maximum physics step for stability
        if not paused:
            scaled_dt = dt * speed_multiplier
            elapsed_time += scaled_dt  # Accumulate simulation time
        else:
            scaled_dt = 0.0 # No simulation time passes if paused

        remaining = scaled_dt
        # Reset stats for the new frame
        world.reset_stats()
        
        while remaining > 0:
            step = min(max_substep, remaining)
            world.update(step)
            remaining -= step
            
        world.draw(screen)
        
        # Draw Elapsed Time (top center)
        minutes = int(elapsed_time // 60)
        seconds = int(elapsed_time % 60)
        time_text = font.render(f"{minutes:02d}:{seconds:02d}", True, (0, 0, 0))
        time_rect = time_text.get_rect(center=(width // 2, 20))
        screen.blit(time_text, time_rect)
        
        # Draw Indicators (top-right corner)
        speed_text = font.render(f"Speed: x{speed_multiplier}", True, (0, 0, 0))
        screen.blit(speed_text, (width - 150, 10))
        
        current_fps = clock.get_fps()
        fps_text = font.render(f"FPS: {int(current_fps)}", True, (0, 0, 0))
        screen.blit(fps_text, (width - 150, 35))
        
        groups_text = font.render(f"NN Groups: {world.nn_update_groups}", True, (0, 0, 0))
        screen.blit(groups_text, (width - 150, 60))
        
        sensor_groups_text = font.render(f"Sensor Groups: {world.sensor_update_groups}", True, (0, 0, 0))
        screen.blit(sensor_groups_text, (width - 200, 85))
        
        # Draw Stats Overlay
        if show_stats:
            stats = world.stats
            pop_count = len(world.individuals)
            
            # Background for stats
            s = pygame.Surface((220, 140))
            s.set_alpha(200)
            s.fill((255, 255, 255))
            screen.blit(s, (10, 10))
            
            # Stats Text
            y_offset = 20
            
            # Calculate Load % based on target FPS budget
            frame_budget_ms = 1000.0 / fps
            gpu_load = (stats['gpu_time'] / frame_budget_ms) * 100.0
            cpu_load = (stats['cpu_time'] / frame_budget_ms) * 100.0
            total_load = (stats['total_time'] / frame_budget_ms) * 100.0
            
            texts = [
                f"Population: {pop_count}",
                f"FPS: {int(current_fps)} / {fps}",
                f"GPU (Brain): {gpu_load:.1f}%",
                f"CPU (Physics): {cpu_load:.1f}%",
                f"Total Update: {total_load:.1f}%"
            ]
            
            for text in texts:
                surface = font.render(text, True, (0, 0, 0))
                screen.blit(surface, (20, y_offset))
                y_offset += 25
        
        # Aggregate stats for external window
        stats = world.stats
        stats_accumulator['gpu_time'] += stats['gpu_time']
        stats_accumulator['cpu_time'] += stats['cpu_time']
        stats_accumulator['total_time'] += stats['total_time']
        stats_accumulator['frames'] += 1
        
        # Send to stats process every 1 second
        current_time = time.time()
        if current_time - last_stats_send_time >= 1.0:
            frames = stats_accumulator['frames']
            if frames > 0:
                avg_gpu = stats_accumulator['gpu_time'] / frames
                avg_cpu = stats_accumulator['cpu_time'] / frames
                avg_total = stats_accumulator['total_time'] / frames
                
                # Calculate loads
                frame_budget_ms = 1000.0 / fps
                gpu_load = (avg_gpu / frame_budget_ms) * 100.0
                cpu_load = (avg_cpu / frame_budget_ms) * 100.0
                total_load = (avg_total / frame_budget_ms) * 100.0
                
                # Send: (fps, gpu_load, cpu_load, total_load, num_ind, num_plants)
                # Use actual FPS from clock for accuracy
                actual_fps = clock.get_fps()
                num_ind = len(world.individuals)
                num_plants = len(world.plants)
                
                try:
                    stats_queue.put((actual_fps, gpu_load, cpu_load, total_load, num_ind, num_plants))
                except Exception:
                    pass
            
            # Reset accumulator
            stats_accumulator = {
                'gpu_time': 0.0,
                'cpu_time': 0.0,
                'total_time': 0.0,
                'frames': 0
            }
            last_stats_send_time = current_time
        
        # Draw Toggle Button (if not showing stats, show a small button to enable)
        if not show_stats:
            btn_rect = pygame.Rect(10, 10, 80, 30)
            pygame.draw.rect(screen, (200, 200, 200), btn_rect)
            pygame.draw.rect(screen, (0, 0, 0), btn_rect, 2)
            btn_text = font.render("Stats", True, (0, 0, 0))
            screen.blit(btn_text, (25, 18))
            
            # Handle button click (simple check here or in event loop)
            # We'll just rely on 'S' key for now as primary, but let's add click support in event loop if we want to be thorough.
            # Actually, let's just leave the visual button as a hint for now, or add click logic.
            # Adding click logic in the event loop is better.
        
        # Send neural network data to NN window
        if selected_ind:
            # Prepare network data
            brain = selected_ind.brain
            activations = brain.get_activations(selected_ind.last_inputs) if hasattr(selected_ind, 'last_inputs') else []
            
            nn_data = {
                'architecture': [brain.input_size] + brain.hidden_sizes + [brain.output_size],
                'weights': brain.weights,
                'activations': activations,
                'individual_info': {
                    'health': selected_ind.health,
                    'position': (selected_ind.x, selected_ind.y),
                    'velocity': (selected_ind.velocity[0], selected_ind.velocity[1]),
                    'angle': selected_ind.angle
                }
            }
            
            # Send to NN window (non-blocking)
            try:
                nn_queue.put_nowait(nn_data)
            except queue.Full:
                pass # Skip frame if queue is full
            except Exception:
                pass
        else:
            # No individual selected - clear NN window
            try:
                nn_queue.put_nowait(None)
            except queue.Full:
                pass
            except Exception:
                pass
        
        pygame.display.flip()
        
    pygame.quit()
    
    # Stop stats process
    stats_queue.put("STOP")
    stats_process.join(timeout=1.0)
    if stats_process.is_alive():
        stats_process.terminate()
    
    # Stop NN window process
    nn_queue.put("STOP")
    nn_process.join(timeout=1.0)
    if nn_process.is_alive():
        nn_process.terminate()
    
    # Stop Groups window process
    # groups_queue.put("STOP")
    # groups_process.join(timeout=1.0)
    # if groups_process.is_alive():
    #     groups_process.terminate()
        
    sys.exit()

if __name__ == "__main__":
    main()
