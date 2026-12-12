'''Property	5×5 filter	Two 3×3 filters
Parameters (per input/output channel pair, simplified)	25	18
Non-linearity	1	2
Receptive field	5×5	5×5

Two 3×3 layers:
1. Use fewer parameters.
2. Introduce more non-linearity through additional activation functions.
3. Learn more complex representations.
This is a key design principle behind VGGNet.'''


import torch
import torch.nn as nn

class VGGNet(nn.Module):

    def __init__(self, classes=10):
        super().__init__()

        # VGG19 architecture
        architecture = [
            64, 64, "M",
            128, 128, "M",
            256, 256, 256, 256, "M",
            512, 512, 512, 512, "M",
            512, 512, 512, 512, "M"
        ]

        layers = []
        in_channels = 3

        # Build convolutional layers
        for x in architecture:

            if x == "M":
                layers.append(nn.MaxPool2d(2, 2))

            else:
                layers.append(
                    nn.Conv2d(in_channels, x, 3, 1, 1) #in_channels, out_channels, kernel_size, stride, padding
                )
                layers.append(nn.ReLU())

                in_channels = x

        self.conv = nn.Sequential(*layers)

        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(4096, classes)
        )

    def forward(self, x):

        x = self.conv(x)

        x = torch.flatten(x, 1)

        x = self.fc(x)

        return x


model = VGGNet(classes=10)

# Test with a 224x224 RGB image
x = torch.randn(1, 3, 224, 224)

output = model(x)

print(output.shape)
