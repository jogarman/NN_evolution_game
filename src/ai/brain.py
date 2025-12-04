"""
Neural Network Module for Neuroevolutionary Simulation

This module implements a PyTorch-based neural network optimized for Apple Silicon (M3) GPUs
using Metal Performance Shaders (MPS). The network serves as the "brain" for individual
entities in the simulation, processing sensory inputs and generating movement outputs.

Key Features:
- GPU acceleration via MPS (Metal) on Apple Silicon
- JIT compilation with torch.compile for additional performance
- Compatible interface with NumPy for easy integration
- Supports mutation for evolutionary algorithms

Author: Generated for neuroevolutionary game project
Date: 2025-11-25
"""

import torch
import numpy as np

# Detect device: use Apple MPS (Metal) if available, otherwise CPU
DEVICE = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')

class NeuralNetwork(torch.nn.Module):
    """
    Feed-forward neural network for individual entity control.
    
    This network processes sensory inputs (ray-casting data) and outputs movement
    commands (velocities and rotation). It uses PyTorch for GPU acceleration and
    maintains a NumPy-compatible interface for seamless integration with the game loop.
    
    Architecture:
        - Input layer: Receives ray-casting sensor data (distance to objects)
        - Hidden layers: Configurable number and size of hidden layers
        - Output layer: 3 outputs (forward velocity, lateral velocity, angular velocity)
        - Activation: Sigmoid for all layers (outputs in range [0, 1])
    
    Attributes:
        input_size (int): Number of input neurons (typically ray_count * 3)
        hidden_sizes (list[int]): List of hidden layer sizes
        output_size (int): Number of output neurons (always 3 for this simulation)
        net (torch.nn.Module): The compiled neural network (may be JIT-compiled)
        _model_container (torch.nn.Sequential): Original model container for weight access
    
    Example:
        >>> brain = NeuralNetwork(input_size=9, hidden_sizes=[6], output_size=3)
        >>> sensor_data = np.array([0.5, 0.3, 0.8, ...])  # 9 values
        >>> outputs = brain.forward(sensor_data)  # Returns [vx, vy, theta]
    """
    
    def __init__(self, input_size: int, hidden_sizes: list[int], output_size: int):
        """
        Initialize the neural network with specified architecture.
        
        Args:
            input_size (int): Number of input neurons (sensor data dimensionality)
            hidden_sizes (list[int]): List defining the size of each hidden layer
            output_size (int): Number of output neurons (typically 3: vx, vy, theta)
        
        The network is automatically moved to the best available device (MPS/CPU)
        """
        super().__init__()
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size

        # Build layers list
        layers = []
        prev = input_size
        for h in hidden_sizes:
            layers.append(torch.nn.Linear(prev, h))
            layers.append(torch.nn.Sigmoid())
            prev = h
        # Output layer
        layers.append(torch.nn.Linear(prev, output_size))
        layers.append(torch.nn.Sigmoid())  # Outputs in 0..1 range (boolean-like)
        
        # Keep a reference to the original container for weight access
        self._model_container = torch.nn.Sequential(*layers)
        self.net = self._model_container

        # Initialization for Sigmoid
        # Xavier/Glorot initialization is better for Sigmoid than Kaiming
        for m in self._model_container.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                torch.nn.init.zeros_(m.bias)

        # Move model to selected device
        self.to(DEVICE)
        # Optional JIT compilation for extra speed (available on torch >=2.0)
        # DISABLED: Causing issues with dynamic shapes/speed changes on Mac M3
        # try:
        #     self.net = torch.compile(self._model_container, mode='max-autotune')
        # except Exception:
        #     # If compile not supported, ignore silently
        #     pass

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Run a forward pass.
        Args:
            x: 1‑D NumPy array of shape (input_size,)
        Returns:
            1‑D NumPy array of shape (output_size,)
        """
        # Convert to torch tensor on the correct device
        with torch.no_grad():
            tensor = torch.from_numpy(x.astype(np.float32)).to(DEVICE)
            if tensor.ndim == 1:
                tensor = tensor.unsqueeze(0)
            out = self.net(tensor)
            return out.cpu().numpy().flatten()

    def get_activations(self, x: np.ndarray) -> list[np.ndarray]:
        """
        Run a forward pass (using the original container) to get all layer activations.
        Used for visualization.
        """
        activations = [x] # Input layer
        with torch.no_grad():
            current = torch.from_numpy(x.astype(np.float32)).to(DEVICE)
            for layer in self._model_container:
                current = layer(current)
                # Save activation after each Sigmoid layer (representing a node layer)
                if isinstance(layer, torch.nn.Sigmoid):
                    activations.append(current.cpu().numpy())
        return activations

    def mutate(self, rate: float = 0.1, amount: float = 0.1):
        """
        Apply random mutations to network weights for evolution.
        
        This method implements a simple mutation strategy for neuroevolution:
        each weight and bias has a probability 'rate' of being mutated by adding
        Gaussian noise with standard deviation 'amount'.
        
        Args:
            rate (float): Probability (0.0-1.0) that each weight will be mutated.
                         Default: 0.1 (10% of weights mutated)
            amount (float): Standard deviation of the Gaussian noise added to mutated weights.
                           Default: 0.1
        
        Example:
            >>> brain.mutate(rate=0.2, amount=0.05)  # Mutate 20% of weights with small changes
        
        Note:
            Mutations are applied in-place. Use copy() first if you need to preserve the original.
        """
        for param in self.parameters():
            if param.requires_grad:
                mask = torch.rand_like(param) < rate
                noise = torch.randn_like(param) * amount
                param.data.add_(mask * noise)

    def copy(self):
        """
        Create a deep copy of this neural network.
        
        Returns:
            NeuralNetwork: A new instance with identical architecture and weights.
                          The copy is independent and can be mutated without affecting the original.
        
        Example:
            >>> child_brain = parent_brain.copy()
            >>> child_brain.mutate(rate=0.1)  # Mutate child without affecting parent
        
        Note:
            This is used in evolutionary algorithms to create offspring from parent networks.
        """
        new_net = NeuralNetwork(self.input_size, self.hidden_sizes, self.output_size)
        new_net.load_state_dict(self.state_dict())
        return new_net

    @property
    def weights(self):
        """
        Expose network weights as NumPy arrays for visualization.
        
        This property extracts weights from all Linear layers, converts them to NumPy,
        and transposes them to match the expected format for the visualization function.
        
        Returns:
            list[np.ndarray]: List of weight matrices, one per layer.
                             Each matrix has shape (in_features, out_features).
        
        Note:
            PyTorch stores weights as (out_features, in_features), so we transpose
            to (in_features, out_features) for compatibility with draw_brain().
            
            This property is called every time the network is visualized, so weights
            are always up-to-date even after mutations.
        """
        w_list = []
        for layer in self._model_container:
            if isinstance(layer, torch.nn.Linear):
                # layer.weight is (out_features, in_features)
                # We want (in_features, out_features)
                w = layer.weight.detach().cpu().numpy().T
                w_list.append(w)
        return w_list

class BatchBrain:
    """
    Static helper to perform batch inference for a population of individuals.
    """
    @staticmethod
    def forward(individuals: list, inputs: list[np.ndarray]) -> np.ndarray:
        """
        Run forward pass for multiple individuals simultaneously using BMM.
        
        Args:
            individuals: List of Individual objects (each has a .brain)
            inputs: List of numpy arrays (sensor data) corresponding to individuals
            
        Returns:
            np.ndarray: Batch of outputs with shape (num_individuals, output_size)
        """
        if not individuals:
            return np.array([])
            
        # Assume all brains have same architecture
        first_brain = individuals[0].brain
        device = DEVICE
        
        # Prepare inputs: (Batch, InputSize)
        # We stack them into a single tensor
        input_tensor = torch.tensor(np.array(inputs), dtype=torch.float32, device=device)
        
        # Reshape for BMM: (Batch, InputSize, 1)
        current_activations = input_tensor.unsqueeze(2)
        
        # Iterate through layers
        # We assume the structure is consistent across all individuals
        num_layers = len(first_brain._model_container)
        
        for i in range(num_layers):
            layer_template = first_brain._model_container[i]
            
            if isinstance(layer_template, torch.nn.Linear):
                # Collect weights and biases from all individuals
                # This stacking happens on the device if weights are already there
                weights = torch.stack([ind.brain._model_container[i].weight for ind in individuals])
                biases = torch.stack([ind.brain._model_container[i].bias for ind in individuals])
                
                # Weights: (Batch, Out, In)
                # Activations: (Batch, In, 1)
                # Result: (Batch, Out, 1)
                current_activations = torch.bmm(weights, current_activations) + biases.unsqueeze(2)
                
            elif isinstance(layer_template, torch.nn.Sigmoid):
                current_activations = torch.sigmoid(current_activations)
                
        # Final shape: (Batch, OutputSize)
        return current_activations.squeeze(2).detach().cpu().numpy()
