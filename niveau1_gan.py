"""Niveau 1 : GAN conditionnel.
Le générateur a la même architecture que le décodeur du VAE et reçoit les mêmes bruits :
seule la façon de l'entraîner change.
    python niveau1_gan.py 0             (graine d'entraînement)
    python niveau1_gan.py 0 sansSN      (variante : D sans normalisation spectrale)
    python niveau1_gan.py 0 Drapide     (variante : D apprend 4 fois plus vite)
    python niveau1_gan.py 0 mbstd       (variante : D voit l'écart-type du lot)
    python niveau1_gan.py 0 R1          (variante : pénalité R1 sur le gradient de D, force 10)
    python niveau1_gan.py 0 R1g1        (même chose, force 1 ; R1g100 : force 100)
    python niveau1_gan.py 0 sansSN 5    (pilote de 5 époques, rien n'est enregistré)
"""
import csv
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from commun import CLASSE_DEMANDEE, GRAINES, IMAGES, MODELES, bruit, charger, lots, sauver_images
from juge import charger_juge, par_lots
from niveau0_vae import LATENT, VAE, ajouter_classe


class Generateur(nn.Module):
    def __init__(self):
        super().__init__()
        self.dec = VAE().dec            # même architecture, poids neufs

    def forward(self, z, y):
        return torch.sigmoid(self.dec(ajouter_classe(z, y)))


class Discriminateur(nn.Module):
    """Reçoit l'image ET la classe : il doit dire si c'est une vraie image de cette classe.
    La normalisation spectrale l'empêche d'apprendre trop vite et d'écraser le générateur."""
    def __init__(self, spectrale=True, ecart_lot=False):
        super().__init__()
        sn = spectral_norm if spectrale else (lambda couche: couche)
        self.ecart_lot = ecart_lot
        self.conv = nn.Sequential(
            sn(nn.Conv2d(11, 32, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(32, 64, 4, 2, 1)), nn.LeakyReLU(0.2),
            sn(nn.Conv2d(64, 128, 4, 2, 1)), nn.LeakyReLU(0.2))
        self.fin = sn(nn.Linear((128 + ecart_lot) * 4 * 4, 1))

    def forward(self, x, y):
        h = self.conv(ajouter_classe(x, y))
        if self.ecart_lot:
            # écart-type entre les images du lot, moyenné : petit si le générateur refait la même image
            e = h.std(0).mean().expand(len(h), 1, 4, 4)
            h = torch.cat([h, e], 1)
        return self.fin(h.flatten(1)).squeeze(1)


def generer(G):
    G.eval()
    z = torch.stack([bruit(g, LATENT) for g in GRAINES])
    with torch.no_grad():
        x = torch.cat([G(a, b) for a, b in zip(z.split(100), CLASSE_DEMANDEE.split(100))])
    G.train()
    return x


if __name__ == "__main__":
    GRAINE = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    VARIANTE = sys.argv[2] if len(sys.argv) > 2 else ""
    assert VARIANTE in ("", "sansSN", "Drapide", "mbstd", "R1", "R1g1", "R1g100")
    GAMMA = float(VARIANTE[3:]) if VARIANTE.startswith("R1g") else 10.0
    PILOTE = len(sys.argv) > 3
    EPOQUES = int(sys.argv[3]) if PILOTE else 30
    nom = "niveau1_gan" + (f"_{VARIANTE}" if VARIANTE else "") + (f"_graine{GRAINE}" if GRAINE else "")
    torch.manual_seed(GRAINE)
    x, y = charger("generateur")
    G, D = Generateur(), Discriminateur(spectrale=VARIANTE != "sansSN", ecart_lot=VARIANTE == "mbstd")
    optG = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), 8e-4 if VARIANTE == "Drapide" else 2e-4, betas=(0.5, 0.999))
    juge = charger_juge()
    suivi, duree = [], 0
    for e in range(EPOQUES):
        t0 = time.time()
        s = torch.zeros(4)
        n = 0
        for k, i in enumerate(lots(len(x), 128)):
            vrai, c = x[i], y[i]
            faux = G(torch.randn(len(i), *LATENT), c)
            # 1) le discriminateur : vrai -> 1, faux -> 0
            dv, df = D(vrai, c), D(faux.detach(), c)
            perteD = F.softplus(-dv).mean() + F.softplus(df).mean()
            if VARIANTE.startswith("R1") and k % 4 == 0:
                # R1 : D doit varier doucement autour des vraies images (x4 car appliquée un lot sur 4)
                v = vrai.clone().requires_grad_(True)
                grad, = torch.autograd.grad(D(v, c).sum(), v, create_graph=True)
                perteD = perteD + 4 * GAMMA / 2 * grad.pow(2).sum((1, 2, 3)).mean()
            optD.zero_grad(); perteD.backward(); optD.step()
            # 2) le générateur : faire dire « vrai » au discriminateur (version non saturante)
            perteG = F.softplus(-D(faux, c)).mean()
            optG.zero_grad(); perteG.backward(); optG.step()
            s += torch.tensor([perteD.item(), perteG.item(), dv.sigmoid().mean().item(), df.sigmoid().mean().item()])
            n += 1
        duree += time.time() - t0
        # suivi (hors chrono) : précision et variété, pour repérer un effondrement de mode
        im = generer(G)
        ok = (par_lots(juge, im).argmax(1) == CLASSE_DEMANDEE).float().mean().item()
        var = im.reshape(10, 100, -1).std(1).mean().item()      # écart entre images d'une même classe
        ligne = [e + 1, *[round(v, 4) for v in (s / n).tolist()], round(ok, 3), round(var, 4)]
        suivi.append(ligne)
        print("époque %d  perteD %.3f  perteG %.3f  D(vrai) %.2f  D(faux) %.2f  précision %.3f  variété %.3f" % tuple(ligne),
              f" {duree:.0f} s", flush=True)
    if PILOTE:
        raise SystemExit
    torch.save(G.state_dict(), MODELES / f"{nom}.pt")
    with open(IMAGES / f"{nom}_suivi.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoque", "perteD", "perteG", "D_vrai", "D_faux", "precision", "variete"])
        w.writerows(suivi)

    t0 = time.time()
    images = generer(G)
    t100 = (time.time() - t0) / 10
    sauver_images(nom, images, {"graine": GRAINE, "epoques": EPOQUES, "entrainement_s": round(duree, 1),
                  "temps_100_images_s": round(t100, 4),
                  "parametres": sum(p.numel() for m in (G, D) for p in m.parameters())})
