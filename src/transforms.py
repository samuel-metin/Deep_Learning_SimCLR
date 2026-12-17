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
    """Carré quelconque (inférence) : RGB, réduit en size x size, puis tenseur [0, 1].

    À appliquer sur un carré (voir square_boxes) : sur une image non carrée, Resize((size, size))
    déforme les objets et le modèle s'effondre (~25 % d'accuracy pour un rapport 2,5).
    """
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB")),
        T.Resize((size, size)),
        T.ToTensor(),
    ])


def square_boxes(width, height, n=3):
    """Carrés de côté = petit côté, répartis régulièrement le long du grand côté.

    Renvoie des boîtes (left, top, right, bottom). Image carrée ou n=1 : un seul carré (central).
    Ex. 200 x 500 (portrait), n=3 : lignes 0-200, 150-350, 300-500.
    Même calcul que squareBoxes() dans web/index.html (division entière, pour être identique au pixel).
    """
    side = min(width, height)
    span = max(width, height) - side
    if span == 0 or n == 1:
        offsets = [span // 2]
    else:
        offsets = sorted({i * span // (n - 1) for i in range(n)})
    if width >= height:
        return [(o, 0, o + side, side) for o in offsets]
    return [(0, o, side, o + side) for o in offsets]


def eval_crops(img, size=INPUT_SIZE, n_crops=3):
    """Image quelconque -> (tenseur [k, 3, size, size], boîtes) : k carrés sans déformation.

    On découpe d'abord le carré dans l'image d'origine, puis on le réduit : un seul rééchantillonnage.
    """
    img = img.convert("RGB")
    boxes = square_boxes(*img.size, n=n_crops)
    tf = eval_transform(size)
    return [tf(img.crop(box)) for box in boxes], boxes
