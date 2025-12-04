import pygame
from .base import Entity

class Plant(Entity):
    """
    Food source that provides energy to individuals.
    
    Plants are stationary entities that individuals can consume to restore health.
    When consumed, they respawn at a random location to maintain ecosystem balance.
    
    Attributes:
        energy (float): Amount of health restored when consumed
        radius (int): Visual size of the plant
        color (tuple): RGB color (green by default)
    """
    def __init__(self, x, y, energy):
        """
        Create a plant at the specified location.
        
        Args:
            x (float): X-coordinate position
            y (float): Y-coordinate position
            energy (float): Health points provided when consumed
        """
        super().__init__(x, y)
        self.energy = energy
        self.radius = 5
        self.color = (0, 255, 0)  # Green

    def draw(self, screen):
        """Draw the plant as a green circle."""
        pygame.draw.circle(screen, self.color, (int(self.x), int(self.y)), self.radius)

class Water(Entity):
    """
    Obstacle that individuals must navigate around.
    
    Water bodies are stationary obstacles detected by individual sensors.
    They don't directly harm individuals but affect navigation decisions.
    
    Attributes:
        radius (float): Size of the water body
        color (tuple): RGB color (blue by default)
    """
    def __init__(self, x, y, radius=20):
        """
        Create a water obstacle.
        
        Args:
            x (float): X-coordinate position
            y (float): Y-coordinate position
            radius (float): Size of the water body (default: 20)
        """
        super().__init__(x, y)
        self.radius = radius
        self.color = (0, 0, 255)  # Blue

    def draw(self, screen):
        """Draw the water as a blue circle."""
        pygame.draw.circle(screen, self.color, (int(self.x), int(self.y)), self.radius)
