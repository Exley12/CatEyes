"""The CatEyesNet convolutional neural network."""

# Third-party imports
import torch
import torch.nn as nn

# Shared image size, needed to work out the classifier's input width
from .config import IMAGE_SIZE


class CatEyesNet(nn.Module):
    def __init__(self):
        # Set up the base nn.Module machinery
        super().__init__()
        # Convolutional feature extractor
        self.features = nn.Sequential(
            # 4 input channels: RGB + line map (see cateyes_dev/_edges.py)
            nn.Conv2d(4, 16, kernel_size=3, padding=1),
            # Non-linearity so stacked convolutions don't collapse into one
            nn.ReLU(),
            # Halve the width and height (IMAGE_SIZE -> IMAGE_SIZE/2)
            nn.MaxPool2d(2),

            # 16 -> 32 channels: room for combinations of the first layer's features
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            # Non-linearity
            nn.ReLU(),
            # Halve again (-> IMAGE_SIZE/4)
            nn.MaxPool2d(2),

            # 32 -> 64 channels: the deepest block, looking for the most complex features
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            # Non-linearity
            nn.ReLU(),
            # Halve again (-> IMAGE_SIZE/8)
            nn.MaxPool2d(2),
        )
        # Side length of the feature maps after three halvings
        pooled_size = IMAGE_SIZE // 8
        # Fully-connected head that turns the features into one decision
        self.classifier = nn.Sequential(
            # Turn the (64, pooled_size, pooled_size) feature maps into one flat vector
            nn.Flatten(),
            # Combine every feature into 128 numbers
            nn.Linear(64 * pooled_size * pooled_size, 128),
            # Non-linearity
            nn.ReLU(),
            # Randomly zero 30% of those numbers during training, to avoid overfitting
            nn.Dropout(0.3),
            # One raw logit out - positive means "looks like the pattern"
            nn.Linear(128, 1),
        )

    def forward(self, x):
        # Extract features with the convolutional layers
        x = self.features(x)
        # Turn the features into a single logit
        return self.classifier(x)


# Lowercase alias so the network can also be referred to as cateyes
cateyes = CatEyesNet
