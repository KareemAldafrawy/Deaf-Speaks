from modulefinder import Module
import os
import sys
import torch
import torch.nn as nn
from torch.nn.modules import Linear, MaxPool2d

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import NUM_CLASSES, IMG_SIZE, DEVICE

class Baseline_CNN(nn.Module):
    def __init__ (self, classes : int = NUM_CLASSES, size : int  = IMG_SIZE, dropout_p : int = 0.0):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1, bias = False, ), # input channels, output channels, filter, stride, padding
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2) # size, stride
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 1, 1, bias = False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(2,2)
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1, bias = False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.MaxPool2d(2,2)
        )

        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, 3, 1, 1, bias = False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.MaxPool2d(2,2)
        )

        self.gap = nn.AdaptiveAvgPool2d((1, 1)) # reduces each matrix to a 1x1 with the average of all pixels
        self.flatten = nn.Flatten() # changes dimensions from (256, 1, 1) to (256) because linear only takes 1 dimension

        self.classifier = nn.Sequential(
            nn.Dropout(p = dropout_p),
            nn.Linear(256, classes)
        )

    def forward(self, x : torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.gap(x)
        x = self.flatten(x)
        x = self.classifier(x)
        return x

def parameter_count(model : nn.Module) -> int:
    total = 0
    for p in model.parameters():
        if p.requires_grad:
            total += p.numel()
    return total

 

if __name__ == "__main__": # dummy data
    model = Baseline_CNN(classes=NUM_CLASSES, dropout_p=0.4).to(DEVICE)
    dummy_input = torch.randn(4, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)
    output = model(dummy_input)

    print(f"Device:           {DEVICE}")
    print(f"Output shape:     {tuple(output.shape)}")
    print(f"Trainable params: {parameter_count(model):,}")


        