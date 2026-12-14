"""A small image classifier. Example input has shape [B, 3, 32, 32]."""

from torch import nn

classifier = nn.Sequential(
    nn.Conv2d(3, 16, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.AdaptiveAvgPool2d((4, 4)),
    nn.Flatten(),
    nn.Linear(256, 10),
)
