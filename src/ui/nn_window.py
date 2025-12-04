import pygame
import numpy as np
import sys
import os
import multiprocessing

def run_nn_window_process(data_queue):
    """
    Entry point for the separate neural network visualization process.
    Displays the neural network architecture with real-time activations.
    """
    # Position NN window below stats window
    # Stats window is at (1010, 50) with height 600, so place NN window at (1010, 660)
    os.environ['SDL_VIDEO_WINDOW_POS'] = "1010,660"
    
    pygame.init()
    width, height = 600, 400
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Neural Network Visualization")
    
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 18)
    font_small = pygame.font.SysFont(None, 16)
    font_title = pygame.font.SysFont(None, 24)
    
    # Current network data
    current_data = None
    
    running = True
    while running:
        # 1. Process Events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                
        # 2. Receive Data
        try:
            while not data_queue.empty():
                data = data_queue.get_nowait()
                if data == "STOP":
                    running = False
                    break
                # Handle None to clear display when no individual selected
                current_data = data
        except Exception:
            pass
            
        if not running:
            break
            
        # 3. Draw
        screen.fill((30, 30, 30))
        
        if current_data is None:
            # Show message when no individual is selected
            text = font_title.render("No Individual Selected", True, (200, 200, 200))
            text_rect = text.get_rect(center=(width // 2, height // 2))
            screen.blit(text, text_rect)
            
            hint_text = font.render("Click on an individual in the main window", True, (150, 150, 150))
            hint_rect = hint_text.get_rect(center=(width // 2, height // 2 + 30))
            screen.blit(hint_text, hint_rect)
        else:
            # Draw neural network visualization
            draw_network(screen, current_data, font, font_small, font_title, width, height)
        
        pygame.display.flip()
        clock.tick(30)
        
    pygame.quit()
    sys.exit()


def draw_network(screen, data, font, font_small, font_title, width, height):
    """
    Draw the neural network architecture with real-time activations.
    """
    # Extract data
    architecture = data.get('architecture', [])
    weights = data.get('weights', [])
    activations = data.get('activations', [])
    individual_info = data.get('individual_info', {})
    
    if not architecture:
        return
    
    # Draw title
    title_text = font_title.render("Neural Network", True, (255, 255, 255))
    screen.blit(title_text, (10, 10))
    
    # Draw individual info
    info_y = 10
    info_lines = [
        f"Health: {individual_info.get('health', 0):.1f}",
        f"Pos: ({individual_info.get('position', (0, 0))[0]:.0f}, {individual_info.get('position', (0, 0))[1]:.0f})",
        f"Vel: ({individual_info.get('velocity', (0, 0))[0]:.1f}, {individual_info.get('velocity', (0, 0))[1]:.1f})",
        f"Angle: {individual_info.get('angle', 0):.1f}°"
    ]
    
    for i, line in enumerate(info_lines):
        text = font_small.render(line, True, (200, 200, 200))
        screen.blit(text, (width - 150, info_y + i * 18))
    
    # Network drawing area
    net_y_start = 45
    net_height = height - net_y_start - 80  # Reserve space at bottom for info
    net_margin_x = 40
    net_width = width - 2 * net_margin_x
    
    # Calculate layer positions
    layer_sizes = architecture
    num_layers = len(layer_sizes)
    
    if num_layers == 0:
        return
    
    layer_gap = net_width / (num_layers - 1) if num_layers > 1 else 0
    node_positions = []
    
    # Calculate node positions for each layer
    for i, size in enumerate(layer_sizes):
        layer_x = net_margin_x + i * layer_gap
        
        # Calculate vertical spacing
        max_nodes_visible = 15  # Limit visible nodes
        nodes_to_show = min(size, max_nodes_visible)
        
        if nodes_to_show > 1:
            vertical_gap = net_height / (nodes_to_show - 1)
        else:
            vertical_gap = 0
            
        start_y = net_y_start + (net_height - (nodes_to_show - 1) * vertical_gap) / 2
        
        layer_nodes = []
        for j in range(nodes_to_show):
            node_y = start_y + j * vertical_gap
            # If we're showing fewer nodes than exist, calculate which ones to show
            if size > max_nodes_visible:
                # Show evenly distributed nodes
                actual_idx = int(j * size / nodes_to_show)
            else:
                actual_idx = j
            layer_nodes.append((int(layer_x), int(node_y), actual_idx))
        
        node_positions.append(layer_nodes)
    
    # Draw connections (weights)
    if len(weights) > 0:
        for i in range(len(weights)):
            weight_matrix = weights[i]
            start_nodes = node_positions[i]
            end_nodes = node_positions[i + 1]
            
            # Sample connections to avoid too many lines
            max_connections = 200
            total_connections = len(start_nodes) * len(end_nodes)
            
            if total_connections > max_connections:
                # Sample connections
                connection_sample_rate = max_connections / total_connections
            else:
                connection_sample_rate = 1.0
            
            for j, (sx, sy, s_idx) in enumerate(start_nodes):
                for k, (ex, ey, e_idx) in enumerate(end_nodes):
                    # Sample connections
                    if np.random.random() > connection_sample_rate:
                        continue
                    
                    # Get weight value
                    if s_idx < len(weight_matrix) and e_idx < len(weight_matrix[s_idx]):
                        weight = weight_matrix[s_idx][e_idx]
                    else:
                        continue
                    
                    if abs(weight) < 0.1:
                        continue  # Skip weak connections
                    
                    # Color based on weight
                    if weight > 0:
                        color = (0, int(min(255, abs(weight) * 200)), 0)
                    else:
                        color = (int(min(255, abs(weight) * 200)), 0, 0)
                    
                    thickness = max(1, min(3, int(abs(weight) * 2)))
                    pygame.draw.line(screen, color, (sx, sy), (ex, ey), thickness)
    
    # Draw nodes with activations
    for i, layer in enumerate(node_positions):
        layer_activations = activations[i] if i < len(activations) else []
        
        for j, (nx, ny, node_idx) in enumerate(layer):
            # Get activation value
            if node_idx < len(layer_activations):
                activation = layer_activations[node_idx]
            else:
                activation = 0.0
            
            # Color based on activation (0 to 1 range with sigmoid)
            color = get_activation_color(activation)
            
            # Draw node
            pygame.draw.circle(screen, (0, 0, 0), (nx, ny), 6)  # Outline
            pygame.draw.circle(screen, color, (nx, ny), 5)  # Fill
            
            # Draw labels for input and output layers
            if i == 0 and j < 5:  # First few inputs
                label = f"{activation:.2f}"
                text = font_small.render(label, True, (150, 150, 150))
                screen.blit(text, (nx - 30, ny - 5))
            elif i == len(node_positions) - 1:  # Output layer
                output_names = ["Fwd", "Lat", "Rot"]
                if j < len(output_names):
                    label = f"{output_names[j]}: {activation:.2f}"
                else:
                    label = f"{activation:.2f}"
                text = font_small.render(label, True, (200, 200, 200))
                screen.blit(text, (nx + 10, ny - 5))
    
    # Draw layer labels
    layer_names = ["Input"] + [f"Hidden {i+1}" for i in range(len(architecture) - 2)] + ["Output"]
    for i, (layer_name, size) in enumerate(zip(layer_names, layer_sizes)):
        if i < len(node_positions) and node_positions[i]:
            x = node_positions[i][0][0]
            y = net_y_start - 15
            text = font_small.render(f"{layer_name} ({size})", True, (180, 180, 180))
            text_rect = text.get_rect(center=(x, y))
            screen.blit(text, text_rect)
    
    # Draw architecture info at bottom
    arch_text = f"Architecture: {'-'.join(map(str, architecture))}"
    text = font.render(arch_text, True, (200, 200, 200))
    screen.blit(text, (10, height - 60))
    
    # Draw activation function info
    activation_text = "Activation: Sigmoid (0-1)"
    text = font.render(activation_text, True, (200, 200, 200))
    screen.blit(text, (10, height - 40))
    
    # Draw color legend
    legend_y = height - 20
    legend_x = 10
    
    # Low activation
    pygame.draw.circle(screen, get_activation_color(0.0), (legend_x, legend_y), 5)
    text = font_small.render("Low (0.0)", True, (150, 150, 150))
    screen.blit(text, (legend_x + 10, legend_y - 7))
    
    # Medium activation
    legend_x += 100
    pygame.draw.circle(screen, get_activation_color(0.5), (legend_x, legend_y), 5)
    text = font_small.render("Med (0.5)", True, (150, 150, 150))
    screen.blit(text, (legend_x + 10, legend_y - 7))
    
    # High activation
    legend_x += 100
    pygame.draw.circle(screen, get_activation_color(1.0), (legend_x, legend_y), 5)
    text = font_small.render("High (1.0)", True, (150, 150, 150))
    screen.blit(text, (legend_x + 10, legend_y - 7))


def get_activation_color(activation):
    """
    Get color for activation value (0 to 1 range).
    0 = Dark blue, 0.5 = White, 1 = Bright green
    """
    activation = max(0.0, min(1.0, activation))
    
    if activation < 0.5:
        # 0 to 0.5: Dark blue to white
        ratio = activation * 2  # 0 to 1
        r = int(ratio * 255)
        g = int(ratio * 255)
        b = int(100 + ratio * 155)  # 100 to 255
    else:
        # 0.5 to 1: White to bright green
        ratio = (activation - 0.5) * 2  # 0 to 1
        r = int(255 - ratio * 255)
        g = 255
        b = int(255 - ratio * 155)  # 255 to 100
    
    return (r, g, b)
