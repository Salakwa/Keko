from dataclasses import dataclass, field
from typing import List 


class Neuron:
    """ A template of artificial neuron for NeuralNetwork """
    # Core attributes
    neuron_id: int
    neuron_type: str  # e.g., 'sensory', 'motor', 'interneuron', 'relu'
    
    # Dynamic states with default values
    bias: float = 0.0
    firing_rate: float = 0.0
    is_active: bool = False 

    # Takes in the Inputs & Each of their weights 
    inputs: List[float] = field(default_factory=list)
    weights: List[float] = field(default_factory=list) 



