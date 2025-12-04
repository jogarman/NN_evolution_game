"""
Group Visualization Window

Displays group assignments for Neural Network and Collision/Sensor groups
in a table format.
"""

import pygame
import sys

def run_groups_window_process(queue):
    """
    Main loop for the groups visualization window.
    
    Args:
        queue: Multiprocessing queue receiving group data
    """
    pygame.init()
    
    # Window dimensions
    width = 800
    height = 600
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Group Assignments")
    
    clock = pygame.time.Clock()
    font = pygame.font.SysFont('monospace', 14)
    title_font = pygame.font.SysFont('monospace', 16, bold=True)
    
    # Current group data
    group_data = {
        'nn_groups': 1,
        'nn_assignments': [],
        'sensor_groups': 1,
        'sensor_assignments': [],
        'num_individuals': 0
    }
    
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        
        # Check for new data
        while not queue.empty():
            data = queue.get()
            if data == "STOP":
                running = False
                break
            elif isinstance(data, dict):
                group_data = data
        
        # Clear screen
        screen.fill((240, 240, 240))
        
        # Draw NN groups table
        draw_group_table(
            screen, 
            20, 20,
            "Neural Network Groups",
            group_data['nn_groups'],
            group_data['nn_assignments'],
            group_data['num_individuals'],
            font,
            title_font
        )
        
        # Draw Sensor groups table
        table_height = 50 + group_data['nn_groups'] * 30
        draw_group_table(
            screen,
            20, 20 + table_height + 40,
            "Collision/Sensor Groups",
            group_data['sensor_groups'],
            group_data['sensor_assignments'],
            group_data['num_individuals'],
            font,
            title_font
        )
        
        pygame.display.flip()
        clock.tick(30)
    
    pygame.quit()

def draw_group_table(surface, x, y, title, num_groups, assignments, num_individuals, font, title_font):
    """
    Draw a single group assignment table.
    
    Args:
        surface: Pygame surface to draw on
        x, y: Top-left position
        title: Table title
        num_groups: Number of groups
        assignments: List of group IDs for each individual
        num_individuals: Total number of individuals
        font: Font for cell text
        title_font: Font for title
    """
    # Draw title
    title_surface = title_font.render(title, True, (0, 0, 0))
    surface.blit(title_surface, (x, y))
    
    # Table parameters
    cell_width = 35
    cell_height = 25
    header_width = 60
    
    start_y = y + 30
    
    # Draw header row (Individual IDs)
    pygame.draw.rect(surface, (200, 200, 200), (x, start_y, header_width, cell_height))
    pygame.draw.rect(surface, (0, 0, 0), (x, start_y, header_width, cell_height), 1)
    
    for i in range(num_individuals):
        cell_x = x + header_width + i * cell_width
        # Alternate colors for readability
        color = (255, 255, 255) if i % 2 == 0 else (245, 245, 245)
        pygame.draw.rect(surface, color, (cell_x, start_y, cell_width, cell_height))
        pygame.draw.rect(surface, (0, 0, 0), (cell_x, start_y, cell_width, cell_height), 1)
        
        # Individual ID
        text = font.render(str(i), True, (0, 0, 0))
        text_rect = text.get_rect(center=(cell_x + cell_width // 2, start_y + cell_height // 2))
        surface.blit(text, text_rect)
    
    # Draw group rows
    for group_id in range(num_groups):
        row_y = start_y + (group_id + 1) * cell_height
        
        # Group label
        pygame.draw.rect(surface, (200, 200, 200), (x, row_y, header_width, cell_height))
        pygame.draw.rect(surface, (0, 0, 0), (x, row_y, header_width, cell_height), 1)
        
        label = font.render(f"G{group_id}", True, (0, 0, 0))
        label_rect = label.get_rect(center=(x + header_width // 2, row_y + cell_height // 2))
        surface.blit(label, label_rect)
        
        # Individual cells
        for i in range(num_individuals):
            cell_x = x + header_width + i * cell_width
            
            # Alternate colors
            color = (255, 255, 255) if i % 2 == 0 else (245, 245, 245)
            pygame.draw.rect(surface, color, (cell_x, row_y, cell_width, cell_height))
            pygame.draw.rect(surface, (0, 0, 0), (cell_x, row_y, cell_width, cell_height), 1)
            
            # Draw X if individual belongs to this group
            if i < len(assignments) and assignments[i] == group_id:
                x_text = font.render("X", True, (0, 0, 0))
                x_rect = x_text.get_rect(center=(cell_x + cell_width // 2, row_y + cell_height // 2))
                surface.blit(x_text, x_rect)
