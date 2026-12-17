"""Découpage CIFAR-10.

train CIFAR (50k) -> 40k train / 10k validation
train (40k)       -> 39 900 sans labels / 100 avec labels (stratifié)
"""
import numpy as np
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42


def cifar_split(targets, n_val=10000, n_labeled=100, random_state=RANDOM_STATE):
    """Renvoie (unlab_idx, lab_idx, val_idx), indices dans le train CIFAR-10."""
    targets = np.asarray(targets)
    train_idx, val_idx = train_test_split(np.arange(len(targets)), test_size=n_val,
                                          random_state=random_state)
    unlab_idx, lab_idx = train_test_split(train_idx, test_size=n_labeled,
                                          random_state=random_state,
                                          stratify=targets[train_idx])
    return unlab_idx, lab_idx, val_idx


def balanced_indices(idx, targets, n_samples, n_classes=10):
    """balanced_indices du notebook : les n_samples // n_classes premières images de chaque classe de idx."""
    targets = np.asarray(targets)
    k = n_samples // n_classes
    labels = targets[idx]
    keep = []
    for c in range(n_classes):
        keep += [i for i, y in enumerate(labels) if y == c][:k]
    return idx[sorted(keep)]
