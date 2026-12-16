"""Plafond du niveau 3 : de vraies images passent dans le VAE (encodeur puis décodeur), sans diffusion.
Ce que le VAE abîme ici, la diffusion latente ne peut pas le rattraper.
    python plafond_vae.py && python eval.py reel_bis niveau3_plafond
"""
import torch

from commun import CLASSE_DEMANDEE, charger, sauver_images
from niveau3_latent import charger_vae

x, y = charger("test")
# 101e à 200e image de chaque classe : ni vues par le VAE, ni dans les images de référence d'eval.py
x = x[torch.cat([torch.where(y == c)[0][100:200] for c in range(10)])]
vae = charger_vae()
with torch.no_grad():
    recon = torch.cat([torch.sigmoid(vae.decoder(vae.encoder(a, b)[0], b))
                       for a, b in zip(x.split(100), CLASSE_DEMANDEE.split(100))])
sauver_images("reel_bis", x, {})
sauver_images("niveau3_plafond", recon, {})
