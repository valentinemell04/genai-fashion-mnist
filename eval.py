"""Recalcule les mesures d'un niveau et écrit sa ligne dans results.csv (une seule ligne par essai).
    python eval.py test_humain   (dépouille le test humain)
    python eval.py reel          (vraies images : meilleur score atteignable)
    python eval.py niveau0_vae
"""
import csv
import json
import sys
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchmetrics.image.kid import KernelInceptionDistance

from commun import CLASSE_DEMANDEE, CLASSES, FIGURES, GRAINES, IMAGES, RACINE, charger
from juge import charger_juge, par_lots


def cent_par_classe(x, y):
    return x[torch.cat([torch.where(y == c)[0][:100] for c in range(10)])]


def distances(a, b):
    return torch.cdist(a.double(), b.double())


def diversite(f):
    """Distance moyenne entre deux images différentes de la même classe."""
    return np.mean([(distances(c, c).sum() / (100 * 99)).item() for c in f.split(100)])


def couverture(f_reel, f_gen, k=5):
    """% de vraies images ayant une image générée plus proche que leur k-ième voisine réelle."""
    oui = []
    for r, g in zip(f_reel.split(100), f_gen.split(100)):
        rayon = distances(r, r).sort(1).values[:, k]        # la colonne 0 est l'image elle-même
        oui.append(distances(r, g).min(1).values <= rayon)
    return torch.cat(oui).float().mean().item()


def calculer_kid(reel, gen):
    torch.manual_seed(0); np.random.seed(0)
    kid = KernelInceptionDistance(subsets=100, subset_size=500)
    for x, vrai in ((reel, True), (gen, False)):
        for b in (x * 255).round().byte().split(50):
            kid.update(b.expand(-1, 3, -1, -1), real=vrai)
    moy, ecart = kid.compute()
    return moy.item(), ecart.item()


def grille(nom, x):
    """16 premières graines des trois conditions de la fiche."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, c in zip(axes, (1, 6, 8)):
        carre = x[c * 100:c * 100 + 16, 0].reshape(4, 4, 32, 32).permute(0, 2, 1, 3).reshape(128, 128)
        ax.imshow(carre, cmap="gray", vmin=0, vmax=1); ax.set_title(CLASSES[c]); ax.axis("off")
    fig.suptitle(nom); fig.tight_layout(); fig.savefig(FIGURES / f"grille_{nom}.png", dpi=110); plt.close(fig)


def toutes_classes(nom, x):
    fig, axes = plt.subplots(10, 1, figsize=(8, 8.6))
    for c, ax in enumerate(axes):
        ax.imshow(x[c * 100:c * 100 + 10, 0].permute(1, 0, 2).reshape(32, 320), cmap="gray", vmin=0, vmax=1)
        ax.set_ylabel(CLASSES[c], rotation=0, ha="right", va="center"); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(nom); fig.tight_layout(); fig.savefig(FIGURES / f"classes_{nom}.png", dpi=100); plt.close(fig)


def evaluer(nom):
    juge = charger_juge()
    reel = cent_par_classe(*charger("test"))
    infos = {}
    if nom == "reel":
        gen = cent_par_classe(*charger("generateur"))
    else:
        gen = torch.from_numpy(np.load(IMAGES / f"{nom}.npz")["images"]).float() / 255
        infos = json.loads((IMAGES / f"{nom}.json").read_text(encoding="utf-8"))
    assert gen.shape == (1000, 1, 32, 32)

    pred = par_lots(juge, gen).argmax(1)
    ok = pred == CLASSE_DEMANDEE
    f_reel, f_gen = par_lots(juge.caracteristiques, reel), par_lots(juge.caracteristiques, gen)
    par_classe = [ok[CLASSE_DEMANDEE == c].float().mean().item() for c in range(10)]
    kid, kid_ecart = calculer_kid(reel, gen)

    # résultat image par image : sert à compter les cas améliorés / dégradés entre niveaux
    with open(IMAGES / f"{nom}_cas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["graine", "demandee", "vue_par_le_juge", "ok"])
        w.writerows([g, CLASSES[d], CLASSES[p], int(d == p)] for g, d, p in zip(GRAINES, CLASSE_DEMANDEE.tolist(), pred.tolist()))

    ligne = {"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "essai": nom, "graine": infos.get("graine", ""),
             "precision": round(ok.float().mean().item(), 3),
             "classes_couvertes": sum(p >= 0.5 for p in par_classe),
             "diversite": round(diversite(f_gen) / diversite(f_reel), 3),
             "couverture": round(couverture(f_reel, f_gen), 3),
             "kid": round(kid, 4), "kid_ecart": round(kid_ecart, 4),
             "entrainement_s": infos.get("entrainement_s", ""), "temps_100_images_s": infos.get("temps_100_images_s", ""),
             **{f"prec_{n}": round(p, 2) for n, p in zip(CLASSES, par_classe)}}
    chemin = RACINE / "results.csv"
    lignes = list(csv.DictReader(open(chemin, encoding="utf-8"))) if chemin.exists() else []
    places = [i for i, l in enumerate(lignes) if l["essai"] == nom]
    if places:
        lignes[places[0]] = ligne               # essai déjà mesuré : on remplace sa ligne
    else:
        lignes.append(ligne)
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ligne.keys()); w.writeheader(); w.writerows(lignes)
    for k, v in ligne.items():
        print(f"{k:22s} {v}")
    grille(nom, gen); toutes_classes(nom, gen)


if __name__ == "__main__":
    for nom in sys.argv[1:]:
        if nom == "test_humain":          # test humain : voir test_humain.py
            import test_humain
            test_humain.analyser()
        else:
            evaluer(nom)
