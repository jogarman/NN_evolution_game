import pygame
import time
import sys
import os
from collections import deque
import multiprocessing

def run_stats_process(data_queue):
    """
    Entry point for the separate stats process.
    """
    # Position stats window on the right side
    # Assuming main window is 1000px wide, place stats window at x=1000
    os.environ['SDL_VIDEO_WINDOW_POS'] = "1010,50"
    
    pygame.init()
    width, height = 600, 600
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Stats Monitor")
    
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(None, 24)
    small_font = pygame.font.SysFont(None, 20)
    
    # Data storage: 60 minutes * 60 seconds = 3600 points
    # Each point: (fps, gpu_load, cpu_load, total_load, num_ind, num_plants)
    history_len = 3600
    history = deque(maxlen=history_len)
    
    # View settings
    view_ranges = {
        '1m': 60,
        '5m': 300,
        '15m': 900,
        '60m': 3600
    }
    current_range_key = '1m'
    current_range_seconds = view_ranges[current_range_key]
    
    # Lines configuration
    # Axis: 0 = Left (Load %), 1 = Right (Count)
    # Group: 'cpu' or 'population'
    lines_config = [
        {'key': 'gpu', 'label': 'GPU Load', 'color': (255, 100, 100), 'idx': 1, 'axis': 0, 'visible': True, 'group': 'cpu'},
        {'key': 'cpu', 'label': 'CPU Load', 'color': (100, 100, 255), 'idx': 2, 'axis': 0, 'visible': True, 'group': 'cpu'},
        {'key': 'total', 'label': 'Total Load', 'color': (255, 255, 255), 'idx': 3, 'axis': 0, 'visible': True, 'group': 'cpu'},
        {'key': 'ind', 'label': 'Individuals', 'color': (255, 255, 0), 'idx': 4, 'axis': 1, 'visible': True, 'group': 'population'},
        {'key': 'plants', 'label': 'Plants', 'color': (0, 255, 0), 'idx': 5, 'axis': 1, 'visible': True, 'group': 'population'}
    ]
    
    # Group visibility
    groups_visible = {'cpu': True, 'population': True}
    
    # UI Buttons (Time Range)
    range_buttons = []
    x_off = 10
    for key in ['1m', '5m', '15m', '60m']:
        rect = pygame.Rect(x_off, 10, 50, 30)
        range_buttons.append({'key': key, 'rect': rect})
        x_off += 60
    
    # Group Toggle Buttons
    group_buttons = []
    x_off += 20
    for group_key, label in [('cpu', 'CPU'), ('population', 'Population')]:
        rect = pygame.Rect(x_off, 10, 100, 30)
        group_buttons.append({'key': group_key, 'label': label, 'rect': rect})
        x_off += 110
        
    # Legend Buttons (Toggles) - Organized in two columns
    legend_buttons = []
    
    # Left column: CPU metrics
    cpu_lines = [l for l in lines_config if l['group'] == 'cpu']
    leg_x = 10
    leg_y = height - 100  # Start higher to fit 3 buttons
    for line in cpu_lines:
        text_surf = small_font.render(line['label'], True, (255, 255, 255))
        w = text_surf.get_width() + 30
        rect = pygame.Rect(leg_x, leg_y, w, 25)
        legend_buttons.append({'line': line, 'rect': rect})
        leg_y += 30  # Stack vertically
    
    # Right column: Population metrics
    pop_lines = [l for l in lines_config if l['group'] == 'population']
    leg_x = width // 2  # Start at middle
    leg_y = height - 70  # Start higher for 2 buttons
    for line in pop_lines:
        # Add extra width for "Individuals" to fit current value
        extra_width = 50 if line['key'] == 'ind' else 20
        text_surf = small_font.render(line['label'] + ": 999", True, (255, 255, 255))  # Sample with number
        w = text_surf.get_width() + 30 + extra_width
        rect = pygame.Rect(leg_x, leg_y, w, 25)
        legend_buttons.append({'line': line, 'rect': rect})
        leg_y += 30  # Stack vertically
        
    running = True
    while running:
        # 1. Process Events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    # Check Range Buttons
                    for btn in range_buttons:
                        if btn['rect'].collidepoint(event.pos):
                            current_range_key = btn['key']
                            current_range_seconds = view_ranges[current_range_key]
                    
                    # Check Group Toggle Buttons
                    for btn in group_buttons:
                        if btn['rect'].collidepoint(event.pos):
                            # Toggle group visibility
                            groups_visible[btn['key']] = not groups_visible[btn['key']]
                            # Update all lines in that group
                            for line in lines_config:
                                if line['group'] == btn['key']:
                                    line['visible'] = groups_visible[btn['key']]
                    
                    # Check Legend Buttons (Toggle individual lines)
                    for btn in legend_buttons:
                        if btn['rect'].collidepoint(event.pos):
                            btn['line']['visible'] = not btn['line']['visible']
                            
        # 2. Receive Data
        try:
            while not data_queue.empty():
                data = data_queue.get_nowait()
                if data == "STOP":
                    running = False
                    break
                # Ensure data has enough fields (backward compatibility check)
                if len(data) >= 6:
                    history.append(data)
                elif len(data) == 4:
                    # Pad with 0s if old format received momentarily
                    history.append(data + (0, 0))
        except Exception:
            pass
            
        if not running:
            break
            
        # 3. Draw
        screen.fill((30, 30, 30))
        
        # Draw Range Buttons
        for btn in range_buttons:
            color = (100, 100, 100)
            if btn['key'] == current_range_key:
                color = (200, 200, 200)
            pygame.draw.rect(screen, color, btn['rect'])
            text = font.render(btn['key'], True, (0, 0, 0))
            text_rect = text.get_rect(center=btn['rect'].center)
            screen.blit(text, text_rect)
        
        # Draw Group Toggle Buttons
        for btn in group_buttons:
            # Active if group is visible
            if groups_visible[btn['key']]:
                color = (100, 200, 100)  # Green when active
            else:
                color = (200, 100, 100)  # Red when inactive
            pygame.draw.rect(screen, color, btn['rect'], border_radius=5)
            pygame.draw.rect(screen, (255, 255, 255), btn['rect'], 2, border_radius=5)
            text = small_font.render(btn['label'], True, (0, 0, 0))
            text_rect = text.get_rect(center=btn['rect'].center)
            screen.blit(text, text_rect)
            
        # Determine Max for Right Axis
        max_count = 100 # Default minimum
        if history:
            # Check visible lines on axis 1
            visible_count_lines = [l for l in lines_config if l['axis'] == 1 and l['visible']]
            if visible_count_lines:
                # Find max value in history for these lines
                # This is a bit expensive every frame but history is small (3600)
                # Optimization: only check the displayed range
                points_to_show = min(len(history), current_range_seconds)
                start_idx = len(history) - points_to_show
                data_slice = list(history)[start_idx:]
                
                for d in data_slice:
                    for l in visible_count_lines:
                        if d[l['idx']] > max_count:
                            max_count = d[l['idx']]
        
        max_count += 1 # Ensure top margin
            
        # Draw Graph Area
        graph_rect = pygame.Rect(50, 60, width - 100, height - 120) # More margin on right for axis
        pygame.draw.rect(screen, (50, 50, 50), graph_rect)
        pygame.draw.rect(screen, (200, 200, 200), graph_rect, 1)
        
        # Draw Left Y-Axis (Load %)
        for y_val in range(0, 201, 50):
            y_pos = graph_rect.bottom - (y_val / 200.0) * graph_rect.height
            pygame.draw.line(screen, (80, 80, 80), (graph_rect.left, y_pos), (graph_rect.right, y_pos), 1)
            label = small_font.render(f"{y_val}%", True, (200, 200, 200))
            screen.blit(label, (graph_rect.left - 35, y_pos - 7))
            
        # Draw Right Y-Axis (Count)
        # Draw 5 ticks
        for i in range(5):
            val = int(max_count * (i / 4.0))
            y_pos = graph_rect.bottom - (i / 4.0) * graph_rect.height
            # Tick mark
            pygame.draw.line(screen, (200, 200, 200), (graph_rect.right, y_pos), (graph_rect.right + 5, y_pos), 1)
            label = small_font.render(f"{val}", True, (200, 200, 200))
            screen.blit(label, (graph_rect.right + 10, y_pos - 7))
            
        # Draw Data Lines
        if len(history) > 1:
            points_to_show = min(len(history), current_range_seconds)
            start_idx = len(history) - points_to_show
            data_list = list(history)[start_idx:]
            
            x_step = graph_rect.width / (current_range_seconds - 1) if current_range_seconds > 1 else 0
            
            for line in lines_config:
                if not line['visible']:
                    continue
                    
                pts = []
                for i, d in enumerate(data_list):
                    val = d[line['idx']]
                    x = graph_rect.left + i * x_step
                    
                    if line['axis'] == 0: # Load % (0-200)
                        norm_val = min(val, 200) / 200.0
                    else: # Count (0-max_count)
                        norm_val = min(val, max_count) / max_count
                        
                    y = graph_rect.bottom - norm_val * graph_rect.height
                    pts.append((x, y))
                
                if len(pts) > 1:
                    pygame.draw.lines(screen, line['color'], False, pts, 2)
        
        # Draw Legend Buttons
        for btn in legend_buttons:
            line = btn['line']
            # Draw background (dim if not visible)
            bg_color = (60, 60, 60) if not line['visible'] else (80, 80, 80)
            pygame.draw.rect(screen, bg_color, btn['rect'], border_radius=5)
            pygame.draw.rect(screen, (150, 150, 150), btn['rect'], 1, border_radius=5)
            
            # Draw color indicator
            ind_rect = pygame.Rect(btn['rect'].left + 5, btn['rect'].centery - 5, 10, 10)
            pygame.draw.rect(screen, line['color'], ind_rect)
            if not line['visible']:
                # Cross out
                pygame.draw.line(screen, (0,0,0), ind_rect.topleft, ind_rect.bottomright)
                pygame.draw.line(screen, (0,0,0), ind_rect.bottomleft, ind_rect.topright)
            
            # Draw Label with current value for population metrics
            text_color = (200, 200, 200) if line['visible'] else (100, 100, 100)
            
            # Get current value if available
            label_text = line['label']
            if history and line['group'] == 'population':
                current_val = int(history[-1][line['idx']])
                label_text = f"{line['label']}: {current_val}"
            
            text = small_font.render(label_text, True, text_color)
            screen.blit(text, (btn['rect'].left + 20, btn['rect'].centery - text.get_height()/2))

        pygame.display.flip()
        clock.tick(30)
        
    pygame.quit()
    sys.exit()
