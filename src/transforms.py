"""Transformations d'images partagées par le pré-entraînement, le linear probe et l'inférence.
"""
import torchvision.transforms as T

INPUT_SIZE = 32


def color_distortion(s=0.5):
    """Distorsion de couleur du papier SimCLR (s = force ; le papier utilise 0.5 sur CIFAR-10)."""
    color_jitter = T.ColorJitter(0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s)
    return T.Compose([
        T.RandomApply([color_jitter], p=0.8),
        T.RandomGrayscale(p=0.2),
    ])


def simclr_augmentation(size=INPUT_SIZE, crop_scale=(0.2, 1.0), color_strength=0.7,
                        erasing_p=0.5, erasing_scale=(0.02, 0.15)):
    """Augmentation qui génère une vue SimCLR. S'applique à un tenseur (après to_tensor())."""
    return T.Compose([
        T.RandomResizedCrop(size, scale=crop_scale),
        T.RandomHorizontalFlip(p=0.5),
        color_distortion(color_strength),
        T.RandomErasing(p=erasing_p, scale=erasing_scale, ratio=(1, 1), value=0),
    ])


def to_tensor():
    """Images déjà à la bonne taille (datasets CIFAR) : PIL -> tenseur [0, 1]."""
    return T.ToTensor()


def eval_transform(size=INPUT_SIZE):
    """Image quelconque (inférence) : RGB, redimensionnée en size x size, puis tenseur [0, 1]."""
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB")),
        T.Resize((size, size)),
        T.ToTensor(),
    ])
