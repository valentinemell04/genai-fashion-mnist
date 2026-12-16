"""Figures des niveaux 2 et 3 à partir de results.csv : DDPM vs DDIM selon les étapes, et effet du guidage w.
    python figures_niveau2.py          (niveau 2)
    python figures_niveau2.py 3        (niveau 3)
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from commun import FIGURES, RACINE

N = sys.argv[1] if len(sys.argv) > 1 else "2"

r = {l["essai"]: l for l in csv.DictReader(open(RACINE / "results.csv", encoding="utf-8"))}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
fig.suptitle(f"Niveau {N}")
for methode, etapes, style in (("ddim", (10, 50, 250), "o-"), ("ddpm", (10, 50, 1000), "s--")):
    noms = [f"niveau{N}_{methode}{e}_w2" for e in etapes]
    t = [float(r[n]["temps_100_images_s"]) for n in noms]
    ax[0].plot(etapes, [float(r[n]["kid"]) for n in noms], style, label=methode.upper())
    ax[1].plot(etapes, t, style, label=methode.upper())
ax[0].axhline(float(r["niveau0_vae"]["kid"]), color="gray", ls=":", label="VAE")
ax[0].set(xscale="log", xlabel="nombre d'étapes", ylabel="KID (plus bas = mieux)", title="Qualité")
ax[1].set(xscale="log", yscale="log", xlabel="nombre d'étapes", ylabel="secondes pour 100 images", title="Coût")
ws = (0, 1, 2, 4)
noms = [f"niveau{N}_ddim50_w{w}" for w in ws]
ax[2].plot(ws, [float(r[n]["precision"]) for n in noms], "o-", label="précision")
ax[2].plot(ws, [float(r[n]["diversite"]) for n in noms], "s-", label="diversité")
ax[2].plot(ws, [float(r[n]["couverture"]) for n in noms], "^-", label="couverture")
ax[2].set(xlabel="force du guidage w (DDIM 50)", title="Guidage : précision contre variété")
for a in ax:
    a.legend(); a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIGURES / f"niveau{N}_etapes_guidage.png", dpi=110)
