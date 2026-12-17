"""Architectures partagées entre l'entraînement du linear probe et l'inférence.
"""
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]


class ResNet18CIFAR(nn.Module):
    """ResNet-18 adapté aux images 32x32 de CIFAR-10."""

    def __init__(self, num_classes=10):
        super().__init__()
        backbone = models.resnet18(weights=None)
        backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        backbone.maxpool = nn.Identity()
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.fc2(self.backbone(x))


def build_encoder():
    """Encodeur SimCLR : ResNet18CIFAR sans tête de classification (sort 512 dims)."""
    encoder = ResNet18CIFAR()
    encoder.fc2 = nn.Identity()
    return encoder


class SimCLR(nn.Module):
    """Encodeur + projecteur MLP 512 -> 512 -> projection_dim (pré-entraînement uniquement).

    Clés du state_dict : "encoder.*" et "projector.*", comme dans le checkpoint du notebook.
    """

    def __init__(self, projection_dim=128):
        super().__init__()
        self.encoder = build_encoder()
        self.projector = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, projection_dim),
        )

    def forward(self, x):
        return F.normalize(self.projector(self.encoder(x)), dim=1)


class LinearClassifier(nn.Module):
    def __init__(self, in_dim=512, num_classes=10):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x):
        return self.fc(x)


class SimCLRClassifier(nn.Module):
    """Encodeur gelé + classifieur linéaire : le modèle complet servi en inférence."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.encoder = build_encoder()
        self.classifier = LinearClassifier(512, num_classes)

    def forward(self, x):
        return self.classifier(self.encoder(x))
