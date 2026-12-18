"""Démo pour la vidéo : chaque niveau génère EN DIRECT les mêmes 9 exemples
(3 pantalons, 3 chemises, 3 sacs : graines 100-102, 600-602, 800-802).

    python demo.py           -> une fenêtre ; appuyer sur Entrée dans le terminal pour passer au niveau suivant
    python demo.py auto      -> tout d'un coup, sans attendre (enregistre figures/demo.png)

Les images sont les mêmes que celles du rapport : mêmes graines, mêmes modèles (graine d'entraînement 0)."""
import sys
import time

import matplotlib.pyplot as plt
import torch

from commun import CLASSES, MODELES, bruit, charger
from niveau0_vae import LATENT, VAE
from niveau1_gan import Generateur
from niveau2_diffusion import UNet, echantillonner

GRAINES = [100, 101, 102, 600, 601, 602, 800, 801, 802]
Y = torch.tensor([g // 100 for g in GRAINES])
AUTO = len(sys.argv) > 1 and sys.argv[1] == "auto"


def vraies():
    x, y = charger("test")
    return torch.cat([x[y == c][:3] for c in (1, 6, 8)])


def vae():
    m = VAE(); m.load_state_dict(torch.load(MODELES / "niveau0_vae.pt")); m.eval()
    z = torch.stack([bruit(g, LATENT) for g in GRAINES])
    return torch.sigmoid(m.decoder(z, Y))


def gan():
    G = Generateur(); G.load_state_dict(torch.load(MODELES / "niveau1_gan_R1.pt")); G.eval()
    return G(torch.stack([bruit(g, LATENT) for g in GRAINES]), Y)


def diffusion():
    m = UNet(); m.load_state_dict(torch.load(MODELES / "niveau2_diffusion.pt")["ema"]); m.eval()
    x = torch.stack([bruit(g, (1, 32, 32)) for g in GRAINES])
    return (echantillonner(m, x, Y, "ddim", 50, 2.0, torch.Generator().manual_seed(0)) + 1) / 2


def latente(fichier):
    def f():
        v = VAE(); v.load_state_dict(torch.load(MODELES / "niveau0_vae.pt")); v.eval()
        s = torch.load(MODELES / fichier)
        m = UNet(canaux=LATENT[0]); m.load_state_dict(s["ema"]); m.eval()
        z = torch.stack([bruit(g, LATENT) for g in GRAINES])
        z = echantillonner(m, z, Y, "ddim", 50, 2.0, torch.Generator().manual_seed(0), borne=s["borne"]) * s["echelle"]
        return torch.sigmoid(v.decoder(z, Y))
    return f


NIVEAUX = [("Vraies images", vraies), ("0 · VAE", vae), ("1 · GAN", gan), ("2 · Diffusion", diffusion),
           ("3 · Latente", latente("niveau3_latent.pt")), ("3 · Latente longue", latente("niveau3_latent_long.pt"))]

if __name__ == "__main__":
    torch.set_grad_enabled(False)
    if not AUTO:
        plt.ion()
    fig, axes = plt.subplots(len(NIVEAUX), 9, figsize=(11, 8.2))
    fig.patch.set_facecolor("white")
    for i, c in enumerate(["Pantalon"] * 3 + ["Chemise"] * 3 + ["Sac"] * 3):
        axes[0, i].set_title(c, fontsize=11)
    for a in axes.flat:
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    for r, (nom, f) in enumerate(NIVEAUX):
        axes[r, 0].set_ylabel(nom, rotation=0, ha="right", va="center", fontsize=11)
        if not AUTO:
            fig.canvas.draw(); plt.pause(0.1)
            input(f"Entrée pour générer : {nom} ")
        t0 = time.time()
        x = f().clamp(0, 1)
        dt = time.time() - t0
        for i in range(9):
            axes[r, i].imshow(x[i, 0], cmap="gray", vmin=0, vmax=1)
        if r:
            axes[r, 8].text(1.08, 0.5, f"{dt:.2f} s", transform=axes[r, 8].transAxes, va="center", fontsize=11)
        print(f"{nom} : 9 images en {dt:.2f} s", flush=True)
        fig.subplots_adjust(left=0.17, right=0.9, wspace=0.08, hspace=0.12)
        if not AUTO:
            plt.pause(0.1)
    fig.savefig("figures/demo.png", dpi=130, bbox_inches="tight")
    if not AUTO:
        input("Fini. Entrée pour fermer.")
