"""Prépare le test humain à l'aveugle « vraie ou générée ? » (règles : PROTOCOLE.md).

python preparer_test_humain.py  ->  test_humain/test.html (la page à envoyer, 50 paires)
                                    test_humain/cles.csv  (quelle image vient d'où, à ne pas envoyer)
"""
import base64
import csv
import io
import json

import numpy as np
import torch
from PIL import Image

from commun import CLASSES, IMAGES, RACINE, charger

SOURCES = ["niveau0_vae", "niveau1_gan_R1", "niveau2_ddim50_w2",
           "niveau3_ddim50_w2", "niveau3long_ddim50_w2"]
POSITION = 50                      # graine 100c + 50 ; vraie image n° 50 + j pour le générateur j
EXEMPLES = [0, 2, 5, 7, 8]         # classes des 5 vraies images d'exemple (moitié « juge »)
DOSSIER = RACINE / "test_humain"


def png(x):
    """Image [1,32,32] entre 0 et 1 -> PNG en data URI."""
    tampon = io.BytesIO()
    Image.fromarray((x[0].clamp(0, 1) * 255).round().byte().numpy(), "L").save(tampon, "PNG")
    return "data:image/png;base64," + base64.b64encode(tampon.getvalue()).decode()


def cent_par_classe(x, y):
    """Les 100 premières images de chaque classe, comme les images de référence d'eval.py."""
    return torch.cat([x[y == c][:100] for c in range(10)])


def main():
    DOSSIER.mkdir(exist_ok=True)
    reel = cent_par_classe(*charger("test"))
    paires = []                                         # (source, classe, graine, position réelle, vraie, générée)
    for j, s in enumerate(SOURCES):
        x = torch.from_numpy(np.load(IMAGES / f"{s}.npz")["images"]).float() / 255
        for c in range(10):
            g, r = 100 * c + POSITION, 100 * c + POSITION + j
            paires.append((s, CLASSES[c], g, r - 100 * c, reel[r], x[g]))

    # numéros et côtés mélangés une fois pour toutes : le fichier de la page ne trahit ni la source ni la vraie
    rng = np.random.default_rng(0)
    ordre = rng.permutation(len(paires))
    vraie_en_premier = rng.integers(0, 2, len(paires))
    lignes, images = [], []
    for i, k in enumerate(ordre):
        s, c, g, r, vraie, gen = paires[k]
        lignes.append([i, s, c, g, r, int(vraie_en_premier[i])])
        images.append([png(vraie), png(gen)] if vraie_en_premier[i] else [png(gen), png(vraie)])
    with open(DOSSIER / "cles.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["numero", "source", "classe", "graine", "position_vraie_image", "vraie_en_premier"])
        w.writerows(lignes)

    xj, yj = charger("juge")
    exemples = [png(xj[yj == c][0]) for c in EXEMPLES]
    page = (RACINE / "test_humain_modele.html").read_text(encoding="utf-8")
    page = page.replace("/*PAIRES*/[]", json.dumps(images)).replace("/*EXEMPLES*/[]", json.dumps(exemples))
    (DOSSIER / "test.html").write_text(page, encoding="utf-8")
    print(f"{len(images)} paires, page : {DOSSIER / 'test.html'}")


if __name__ == "__main__":
    main()
