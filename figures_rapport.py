"""Figures du rapport.
    python figures_rapport.py   ->  figures/rapport_niveaux.png, figures/rapport_erreurs.png, rapport_erreurs.csv
Aucune image n'est choisie à l'œil : graines 100c + 0 et 100c + 1 pour la comparaison ; pour les erreurs, les 5 confusions
les plus fréquentes du niveau (selon le juge) et, pour chacune, la première graine concernée.
"""
import csv
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from commun import CLASSES, FIGURES, IMAGES, RACINE, charger
from eval import cent_par_classe

NIVEAUX = [("niveau0_vae", "0 · VAE"), ("niveau1_gan_R1", "1 · GAN R1"), ("niveau2_ddim50_w2", "2 · Diffusion"),
           ("niveau3_ddim50_w2", "3 · Latente"), ("niveau3long_ddim50_w2", "3 long")]


def images(nom):
    if nom == "reel":
        return cent_par_classe(*charger("test"))[:, 0].numpy()
    return np.load(IMAGES / f"{nom}.npz")["images"][:, 0] / 255


# 1) mêmes graines à tous les niveaux, 2 images par classe
lignes = [("reel", "Vraies images")] + NIVEAUX
fig, axes = plt.subplots(len(lignes), 1, figsize=(10, 3.55))
for ax, (nom, titre) in zip(axes, lignes):
    x = images(nom)
    ax.imshow(np.concatenate([x[100 * c + k] for c in range(10) for k in (0, 1)], 1), cmap="gray", vmin=0, vmax=1)
    ax.set_ylabel(titre, rotation=0, ha="right", va="center", fontsize=10); ax.set_xticks([]); ax.set_yticks([])
axes[-1].set_xticks([64 * c + 32 for c in range(10)], CLASSES, fontsize=9); axes[-1].tick_params(length=0)
fig.subplots_adjust(left=0.11, right=0.995, top=0.995, bottom=0.07, hspace=0.05)
fig.savefig(FIGURES / "rapport_niveaux.png", dpi=200); plt.close(fig)

# 2) cinq erreurs par niveau
fig, axes = plt.subplots(4, 5, figsize=(6, 5.6))
sortie = []
for rang, (nom, titre) in enumerate(NIVEAUX[:4]):
    x = images(nom)
    cas = [r for r in csv.DictReader(open(IMAGES / f"{nom}_cas.csv", encoding="utf-8")) if r["ok"] == "0"]
    for ax, ((d, v), n) in zip(axes[rang], Counter((r["demandee"], r["vue_par_le_juge"]) for r in cas).most_common(5)):
        g = next(int(r["graine"]) for r in cas if (r["demandee"], r["vue_par_le_juge"]) == (d, v))
        ax.imshow(x[g], cmap="gray", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{d} → {v}\ngraine {g} ({n} cas)", fontsize=7.5)
        sortie.append([nom, d, v, n, g])
    axes[rang, 0].set_ylabel(titre, fontsize=9)
fig.tight_layout(pad=0.4); fig.savefig(FIGURES / "rapport_erreurs.png", dpi=220); plt.close(fig)
with open(RACINE / "rapport_erreurs.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["essai", "demandee", "vue_par_le_juge", "nombre", "graine_montree"]); w.writerows(sortie)
