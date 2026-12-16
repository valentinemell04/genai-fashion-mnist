"""Niveau 3 : diffusion latente sur le VAE du niveau 0.
Le VAE seul tire son code z au hasard dans N(0, 1), alors que les vrais codes ne suivent pas
exactement cette loi : ses images sont floues et peu variées. Ici, la diffusion du niveau 2
apprend la vraie loi des codes (4x4x4 = 64 nombres au lieu de 1 024 pixels), puis le décodeur
du VAE (gelé) les transforme en images.
Un seul changement par rapport au niveau 2 : l'espace. Même U-Net (sauf ses 4 canaux d'entrée),
même planning, même guidage, mêmes 2 000 itérations, même échantillonneur.
    python niveau3_latent.py entrainer 2000
    python niveau3_latent.py generer ddim 50 2
    python niveau3_latent.py entrainer 60000 long     (variante à temps égal avec le niveau 2)
    python niveau3_latent.py generer ddim 50 2 long

Attention : comme au niveau 2 (pixels bornés entre -1 et 1), il faut borner le code propre estimé
aux valeurs des vrais codes. Sans borne, à la première étape on divise par racine(alpha_barre) ~ 5e-5,
l'erreur du réseau est multipliée par 20 000 et les codes explosent (essai raté du 11 décembre).
"""
import sys
import time

import torch
import torch.nn.functional as F

from commun import CLASSE_DEMANDEE, GRAINES, MODELES, bruit, charger, lire_graine, lots, sauver_images
from niveau0_vae import LATENT, VAE
from niveau2_diffusion import SANS_CLASSE, T, UNet, bruiter, echantillonner


def charger_vae(suf=""):
    v = VAE()
    v.load_state_dict(torch.load(MODELES / f"niveau0_vae{suf}.pt"))
    return v.eval().requires_grad_(False)


if __name__ == "__main__":
    GRAINE, SUF = lire_graine()          # graine1 en dernier : VAE et diffusion de graine 1
    action = sys.argv[1]
    suffixe = sys.argv[-1] if sys.argv[-1] == "long" else ""
    fichier = MODELES / f"niveau3_latent{'_' + suffixe if suffixe else ''}{SUF}.pt"
    vae = charger_vae(SUF)
    if action == "entrainer":
        ITERATIONS = int(sys.argv[2])
        torch.manual_seed(GRAINE)
        x, y = charger("generateur")
        t0 = time.time()
        with torch.no_grad():                    # on passe une fois les 30 000 images dans l'encodeur
            z = torch.cat([vae.encoder(a, b)[0] for a, b in zip(x.split(500), y.split(500))])
        echelle = z.std().item()                 # on ramène les codes à un écart-type de 1
        z = z / echelle
        borne = z.abs().max().item()             # plus grand code réel : sert à borner l'échantillonneur
        duree_encodage = time.time() - t0
        print(f"codes : {tuple(z.shape)}, écart-type d'origine {echelle:.3f}, encodage {duree_encodage:.0f} s", flush=True)
        m = UNet(canaux=LATENT[0])
        ema = UNet(canaux=LATENT[0]); ema.load_state_dict(m.state_dict()); ema.requires_grad_(False)
        opt = torch.optim.Adam(m.parameters(), 2e-4)
        print("paramètres :", sum(p.numel() for p in m.parameters()), flush=True)
        it, total = 0, 0
        while it < ITERATIONS:
            for i in lots(len(z), 128):
                z0, c = z[i], y[i].clone()
                c[torch.rand(len(c)) < 0.1] = SANS_CLASSE
                t = torch.randint(0, T, (len(i),))
                eps = torch.randn_like(z0)
                perte = F.mse_loss(m(bruiter(z0, t, eps), t, c), eps)
                opt.zero_grad(); perte.backward(); opt.step()
                with torch.no_grad():
                    for pe, p in zip(ema.parameters(), m.parameters()):
                        pe.lerp_(p, 1 - 0.995)
                total += perte.item(); it += 1
                if it % (500 if ITERATIONS <= 10_000 else 5_000) == 0:
                    print(f"itération {it}/{ITERATIONS}  perte {total/(500 if ITERATIONS <= 10_000 else 5_000):.4f}  {time.time()-t0:.0f} s", flush=True)
                    total = 0
                if it == ITERATIONS:
                    break
        duree = time.time() - t0
        torch.save({"ema": ema.state_dict(), "echelle": echelle, "borne": borne, "iterations": ITERATIONS,
                    "entrainement_s": round(duree, 1)}, fichier)
    else:
        methode, etapes, w = sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
        sauve = torch.load(fichier)
        m = UNet(canaux=LATENT[0]); m.load_state_dict(sauve["ema"]); m.eval()
        t0 = time.time()
        zT = torch.stack([bruit(g, LATENT) for g in GRAINES])
        images = []
        for k, (a, b) in enumerate(zip(zT.split(100), CLASSE_DEMANDEE.split(100))):
            gen = torch.Generator().manual_seed(10_000 + k)
            z = echantillonner(m, a, b, methode, etapes, w, gen, borne=sauve["borne"]) * sauve["echelle"]
            with torch.no_grad():
                images.append(torch.sigmoid(vae.decoder(z, b)))
        t100 = (time.time() - t0) / 10
        w_txt = f"{w:g}".replace(".", "_")
        sauver_images(f"niveau3{suffixe}_{methode}{etapes}_w{w_txt}{SUF}", torch.cat(images),
                      {"graine": GRAINE, "iterations": sauve["iterations"], "entrainement_s": sauve["entrainement_s"],
                       "temps_100_images_s": round(t100, 3), "methode": methode, "etapes": etapes, "w": w})
