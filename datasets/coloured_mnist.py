import torch
from torch.utils.data import Dataset
from torchvision import datasets
import numpy as np


class ColoredMNIST(Dataset):
    def __init__(self, train=True, bias=True, bias_prob=0.95):
        mnist = datasets.MNIST(root="./data", train=train, download=True)
        self.bias = bias
        self.bias_prob = bias_prob

        # dominant color per digit
        self.colors = torch.tensor([
            [1.0, 0.0, 0.0],  # 0 -> red
            [0.0, 1.0, 0.0],  # 1 -> green
            [0.0, 0.0, 1.0],  # 2 -> blue
            [1.0, 1.0, 0.0],  # 3 -> yellow
            [1.0, 0.0, 1.0],  # 4 -> magenta
            [0.0, 1.0, 1.0],  # 5 -> cyan
            [0.5, 0.5, 0.0],  # 6 -> olive
            [0.5, 0.0, 0.5],  # 7 -> purple
            [0.0, 0.5, 0.5],  # 8 -> teal
            [0.3, 0.3, 0.3],  # 9 -> grey
        ])

        self.images = []
        self.labels = []

        for i in range(len(mnist)):
            img, label = mnist[i]
            gray = torch.tensor(np.array(img), dtype=torch.float32) / 255.0

            color = self._choose_color(label)

            # Binary mask of the digit
            mask = (gray > 0.3).float()

            # Foreground: colored stroke with per-pixel texture
            fg_intensity = 0.55 + torch.rand(28, 28) * 0.45  # [0.55, 1.0]

            # Background: same color, textured, small gap from foreground
            bg_intensity = 0.10 + torch.rand(28, 28) * 0.45  # [0.10, 0.55]

            # No overlap — fg starts where bg ends
            intensity = mask * fg_intensity + (1.0 - mask) * bg_intensity

            # Apply the chosen color to EVERY pixel
            rgb_img = intensity.unsqueeze(0) * color.view(3, 1, 1)  # [3, 28, 28]

            self.images.append(rgb_img.clamp(0.0, 1.0))
            self.labels.append(label)

        self.images = torch.stack(self.images)
        self.labels = torch.tensor(self.labels)
        self.mnist = mnist

    def _choose_color(self, label):
        if self.bias:
            if torch.rand(1).item() < self.bias_prob:
                return self.colors[label]
            else:
                mask = torch.ones(len(self.colors), dtype=torch.bool)
                mask[label] = False
                candidates = self.colors[mask]
                return candidates[torch.randint(0, len(candidates), (1,)).item()]
        else:
            mask = torch.ones(len(self.colors), dtype=torch.bool)
            mask[label] = False
            candidates = self.colors[mask]
            return candidates[torch.randint(0, len(candidates), (1,)).item()]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx].item()
