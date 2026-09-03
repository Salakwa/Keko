import os
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms 

 
"""  
Gameplan: 
    We're going to try create an Elman Recurrent Neural Network (RNN)  
    Mmin idea would be that we can receive an input & perform some algorithm to it,  
    then output it to a future version of our model,  
    which would also be able to receive future input,  
    as well as the prediction of the previous model. 
"""


class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(22*2, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 56),
        )

 
    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits


