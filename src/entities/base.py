import pygame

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
