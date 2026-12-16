"""Les modèles recopient-ils les images d'entraînement ?
Pour chaque image : d1 = distance à la plus proche image d'entraînement de sa classe, d2 = à la deuxième.
Une copie donne d1/d2 proche de 0. « Suspecte » = rapport plus bas que celui de 95 % des vraies images de test.
Trois espaces : pixels, caractéristiques du juge, et « vae » : les images d'entraînement et les vraies images
passent d'abord dans le VAE, car une copie faite par le niveau 3 serait lissée par le décodeur.
    python copies.py   ->  copies.csv, figures/copies.png
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from commun import FIGURES, IMAGES, RACINE, charger
from eval import cent_par_classe
from juge import charger_juge, par_lots
from niveau3_latent import charger_vae

ESSAIS = ["niveau0_vae", "niveau1_gan_R1", "niveau2_ddim50_w2", "niveau3_ddim50_w2", "niveau3long_ddim50_w2"]


def voisines(f, f_train):
    """f : 1 000 images (100 par classe), f_train : 30 000 (3 000 par classe). Renvoie d1, d1/d2, indice de la voisine."""
    d, i = zip(*[torch.cdist(a, b).topk(2, largest=False) for a, b in zip(f.split(100), f_train.split(3000))])
    d = torch.cat(d)
    i = torch.cat([k[:, 0] + 3000 * c for c, k in enumerate(i)])
    return d[:, 0], d[:, 0] / d[:, 1], i


train, _ = charger("generateur")                     # rangées par classe
juge = charger_juge()
torch.manual_seed(0)
temoin = train.reshape(10, 3000, 1, 32, 32)[:, :100].reshape(1000, 1, 32, 32)
jeux = {"reel": cent_par_classe(*charger("test")),
        "temoin_copies": (temoin + 0.05 * torch.randn_like(temoin)).clamp(0, 1)}
for n in ESSAIS:
    jeux[n] = torch.from_numpy(np.load(IMAGES / f"{n}.npz")["images"]).float() / 255

vae = charger_vae()


def par_le_vae(x):
    """x rangé par classe : encodeur puis décodeur."""
    y = torch.arange(10).repeat_interleave(len(x) // 10)
    with torch.no_grad():
        return torch.cat([torch.sigmoid(vae.decoder(vae.encoder(a, b)[0], b)) for a, b in zip(x.split(500), y.split(500))])


lignes, pires = {n: {"essai": n} for n in jeux}, {}
for espace, f in (("pixels", lambda x: x.flatten(1)), ("juge", lambda x: par_lots(juge.caracteristiques, x).flatten(1)),
                  ("vae", lambda x: x.flatten(1))):
    f_train = f(par_le_vae(train) if espace == "vae" else train)
    # dans l'espace « vae », les images qui ne sortent pas déjà du décodeur y passent aussi
    res = {n: voisines(f(par_le_vae(x) if espace == "vae" and n in ("reel", "temoin_copies") else x), f_train)
           for n, x in jeux.items()}
    seuil = res["reel"][1].quantile(0.05)
    for n, (d1, rapport, i) in res.items():
        lignes[n] |= {f"d1_median_{espace}": round(d1.median().item(), 2),
                      f"rapport_min_{espace}": round(rapport.min().item(), 3),
                      f"pct_suspectes_{espace}": round(100 * (rapport < seuil).float().mean().item(), 1)}
        if espace == "pixels":
            pires[n] = [(k.item(), i[k].item()) for k in rapport.argsort()[:8]]
for l in lignes.values():
    print(l)
with open(RACINE / "copies.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, lignes["reel"].keys()); w.writeheader(); w.writerows(lignes.values())

fig, axes = plt.subplots(len(ESSAIS), 1, figsize=(9, 2.5 * len(ESSAIS)))
for ax, n in zip(axes, ESSAIS):
    haut = torch.cat([jeux[n][k, 0] for k, _ in pires[n]], 1)
    bas = torch.cat([train[j, 0] for _, j in pires[n]], 1)
    ax.imshow(torch.cat([haut, bas]), cmap="gray", vmin=0, vmax=1); ax.axis("off")
    ax.set_title(f"{n} : les 8 plus suspectes (haut) et leur voisine d'entraînement (bas)", fontsize=10)
fig.tight_layout(); fig.savefig(FIGURES / "copies.png", dpi=100)
