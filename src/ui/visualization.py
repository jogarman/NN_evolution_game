import pygame
import numpy as np

def draw_brain(screen, individual, x, y, width, height):
    """
    Visualize the neural network with real-time activation data.
    
    Displays:
    - Network architecture (nodes and connections)
    - Real-time activation levels (color-coded nodes)
    - Connection weights (line thickness/color)
    - Input/Output labels and values
    - Algorithm information
    """
    brain = individual.brain
    
    # Draw background
    s = pygame.Surface((width, height))
    s.set_alpha(230)  # Semi-transparent background
    s.fill((240, 240, 240))
    screen.blit(s, (x, y))
    pygame.draw.rect(screen, (0, 0, 0), (x, y, width, height), 2)
    
    # Get real-time activations
    activations = []
    if hasattr(individual, 'last_inputs'):
        activations = brain.get_activations(individual.last_inputs)
    else:
        # Fallback if no inputs yet (shouldn't happen after first frame)
        activations = [np.zeros(brain.input_size)]
        for h in brain.hidden_sizes:
            activations.append(np.zeros(h))
        activations.append(np.zeros(brain.output_size))

    layer_sizes = [brain.input_size] + brain.hidden_sizes + [brain.output_size]
    
    # Layout calculations
    margin_x = 20
    margin_y = 40
    drawing_width = width - 2 * margin_x
    drawing_height = height - 2 * margin_y - 60 # Reserve space for text at bottom
    
    layer_gap = drawing_width / (len(layer_sizes) - 1) if len(layer_sizes) > 1 else 0
    
    node_positions = []
    
    # Calculate node positions
    for i, size in enumerate(layer_sizes):
        layer_x = x + margin_x + i * layer_gap
        # Center nodes vertically
        total_h = size * 20 # 20px per node spacing approx
        if total_h > drawing_height:
            vertical_gap = drawing_height / (size - 1) if size > 1 else 0
            start_y = y + margin_y
        else:
            vertical_gap = 25
            start_y = y + margin_y + (drawing_height - (size - 1) * vertical_gap) / 2
            
        layer_nodes = []
        for j in range(size):
            node_y = start_y + j * vertical_gap
            layer_nodes.append((int(layer_x), int(node_y)))
        node_positions.append(layer_nodes)
        
    # Draw weights (connections)
    for i in range(len(brain.weights)):
        weights = brain.weights[i]
        start_nodes = node_positions[i]
        end_nodes = node_positions[i+1]
        
        for j in range(len(start_nodes)):
            for k in range(len(end_nodes)):
                weight = weights[j][k]
                if abs(weight) < 0.1: continue # Optimization: don't draw very weak links
                
                thickness = max(1, min(5, int(abs(weight) * 3)))
                # Green for positive, Red for negative connection strength
                color = (0, 200, 0) if weight > 0 else (200, 0, 0)
                alpha = min(255, int(abs(weight) * 255))
                
                # Draw line
                start_pos = start_nodes[j]
                end_pos = end_nodes[k]
                pygame.draw.line(screen, color, start_pos, end_pos, thickness)

    # Helper to get color from activation value (-1 to 1)
    def get_node_color(val):
        # -1 (Red) -> 0 (White) -> 1 (Green)
        val = max(-1, min(1, val))
        if val < 0: # Red to White
            ratio = 1 + val # 0 (at -1) to 1 (at 0)
            # R=255, G=ratio*255, B=ratio*255
            return (255, int(ratio*255), int(ratio*255))
        else: # White to Green
            ratio = 1 - val # 1 (at 0) to 0 (at 1)
            # R=ratio*255, G=255, B=ratio*255
            return (int(ratio*255), 255, int(ratio*255))

    # Draw nodes with activation colors
    font_small = pygame.font.SysFont(None, 16)
    
    for i, layer in enumerate(node_positions):
        layer_vals = activations[i]
        for j, node_pos in enumerate(layer):
            val = layer_vals[j]
            color = get_node_color(val)
            
            # Node circle
            pygame.draw.circle(screen, (0,0,0), node_pos, 7) # Outline
            pygame.draw.circle(screen, color, node_pos, 6)   # Fill
            
            # Labels for Inputs
            if i == 0:
                # Determine input label based on index and mode
                label = f"{val:.1f}"
                text = font_small.render(label, True, (50, 50, 50))
                screen.blit(text, (node_pos[0] - 25, node_pos[1] - 5))
            
            # Labels for Outputs
            if i == len(layer_sizes) - 1:
                out_names = ["Fwd", "Lat", "Rot"]
                label = f"{out_names[j]}: {val:.1f}" if j < 3 else f"{val:.1f}"
                text = font_small.render(label, True, (0, 0, 0))
                screen.blit(text, (node_pos[0] + 10, node_pos[1] - 5))

    # Draw Structured Info Box
    info_y = y + height - 60
    font_info = pygame.font.SysFont(None, 18)
    
    info_lines = [
        f"Algorithm: Feed-Forward NN (Tanh)",
        f"Architecture: {'-'.join(map(str, layer_sizes))}",
        f"Input Mode: {individual.settings['sensors'].get('selected_mode', 'Unknown')}",
        f"Health: {individual.health:.1f} | Age: N/A"
    ]
    
    for k, line in enumerate(info_lines):
        text = font_info.render(line, True, (0, 0, 0))
        screen.blit(text, (x + 10, info_y + k * 15))
