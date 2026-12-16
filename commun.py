"""Ce qui est partagé par les 4 niveaux : données, graines, classes, chemins."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.datasets import FashionMNIST

RACINE = Path(__file__).parent
MODELES = RACINE / "modeles"
IMAGES = RACINE / "images"
FIGURES = RACINE / "figures"
for d in (MODELES, IMAGES, FIGURES):
    d.mkdir(exist_ok=True)

CLASSES = ["T-shirt", "Pantalon", "Pull", "Robe", "Manteau",
           "Sandale", "Chemise", "Basket", "Sac", "Bottine"]
GRAINES = list(range(1000))                              # fixées avant le niveau 1
CLASSE_DEMANDEE = torch.tensor([g // 100 for g in GRAINES])
PAR_CLASSE = 3000


def charger(quoi):
    """Renvoie (images entre 0 et 1 de taille [N,1,32,32], classes).
    quoi = "generateur", "juge" ou "test"."""
    ds = FashionMNIST(RACINE / "data", train=(quoi != "test"), download=True)
    x = F.pad(ds.data.unsqueeze(1).float() / 255, (2, 2, 2, 2))
    y = ds.targets
    if quoi == "test":
        return x, y
    rng = np.random.default_rng(0)
    indices = []
    for c in range(10):
        idx = rng.permutation(np.flatnonzero(y.numpy() == c))
        indices.append(idx[:PAR_CLASSE] if quoi == "generateur" else idx[PAR_CLASSE:])
    indices = np.concatenate(indices)
    return x[indices], y[indices]


def lire_graine():
    """Graine d'entraînement : dernier argument « graineN » (retiré de la ligne de commande), 0 sinon.
    Renvoie (N, suffixe des fichiers), le suffixe étant vide pour la graine 0."""
    if len(sys.argv) > 1 and sys.argv[-1].startswith("graine"):
        n = int(sys.argv.pop()[6:])
        return n, f"_graine{n}" if n else ""
    return 0, ""


def lots(n, taille):
    """Découpe n exemples mélangés en lots (une époque)."""
    return torch.randperm(n).split(taille)


def bruit(graine, forme):
    """Bruit gaussien qui ne dépend que de la graine."""
    return torch.randn(forme, generator=torch.Generator().manual_seed(graine))


def sauver_images(nom, x, infos):
    """Enregistre les 1 000 images d'un niveau (en 0-255) et les temps mesurés."""
    x = (x.clamp(0, 1) * 255).round().byte()
    np.savez_compressed(IMAGES / f"{nom}.npz", images=x.numpy())
    (IMAGES / f"{nom}.json").write_text(json.dumps(infos, indent=2), encoding="utf-8")
