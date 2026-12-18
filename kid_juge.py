"""KID calculé avec les caractéristiques de notre juge, au lieu du réseau Inception (photos en couleur).

    python kid_juge.py      -> kid_juge.csv (une ligne par essai)

Même calcul que torchmetrics (noyau polynomial de degré 3, 100 tirages de 500 images),
mais dans l'espace du juge, qui a appris sur des vêtements de Fashion-MNIST.
Le juge sert aussi à la précision : ce KID n'est donc pas une mesure indépendante de lui."""
import csv
import numpy as np
import torch

from commun import IMAGES, RACINE, charger
from eval import cent_par_classe
from juge import charger_juge, par_lots

ESSAIS = ["reel", "niveau0_vae", "niveau1_gan_R1", "niveau1_gan_R1g1", "niveau1_gan_R1g100",
          "niveau2_ddim50_w2", "niveau3_ddim50_w2", "niveau3long_ddim50_w2",
          "niveau0_vae_graine1", "niveau1_gan_R1_graine1", "niveau2_ddim50_w2_graine1",
          "niveau3_ddim50_w2_graine1", "niveau3long_ddim50_w2_graine1"]


def kid(a, b, tirages=100, taille=500):
    torch.manual_seed(0)
    d = a.shape[1]
    noyau = lambda x, y: (x @ y.T / d + 1) ** 3
    res = []
    for _ in range(tirages):
        x = a[torch.randperm(len(a))[:taille]]; y = b[torch.randperm(len(b))[:taille]]
        kxx, kyy, kxy = noyau(x, x), noyau(y, y), noyau(x, y)
        m = taille
        res.append(((kxx.sum() - kxx.diag().sum()) / (m * (m - 1)) + (kyy.sum() - kyy.diag().sum()) / (m * (m - 1))
                    - 2 * kxy.mean()).item())
    return float(np.mean(res)), float(np.std(res))


if __name__ == "__main__":
    juge = charger_juge()
    f_reel = par_lots(juge.caracteristiques, cent_par_classe(*charger("test"))).double()
    lignes = []
    for nom in ESSAIS:
        if nom == "reel":
            gen = cent_par_classe(*charger("generateur"))
        elif (IMAGES / f"{nom}.npz").exists():
            gen = torch.from_numpy(np.load(IMAGES / f"{nom}.npz")["images"]).float() / 255
        else:
            print("absent :", nom); continue
        m, e = kid(f_reel, par_lots(juge.caracteristiques, gen).double())
        lignes.append([nom, round(m, 2), round(e, 2)]); print(nom, round(m, 2), flush=True)
    with open(RACINE / "kid_juge.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["essai", "kid_juge", "kid_juge_ecart"]); w.writerows(lignes)
