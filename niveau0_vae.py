"""Niveau 0 : VAE conditionnel. L'espace latent fait 4x4x4 = 64 nombres (il resservira au niveau 3)."""
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from commun import CLASSE_DEMANDEE, GRAINES, MODELES, bruit, charger, lire_graine, lots, sauver_images

LATENT = (4, 4, 4)


def ajouter_classe(x, y):
    """Colle la classe à l'image : 10 canaux, celui de la classe vaut 1, les autres 0."""
    c = F.one_hot(y, 10).float()[:, :, None, None].expand(-1, -1, *x.shape[2:])
    return torch.cat([x, c], 1)


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(11, 32, 4, 2, 1), nn.ReLU(),                          # 32 -> 16
            nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),      # 16 -> 8
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.ReLU(),    # 8 -> 4
            nn.Conv2d(128, 2 * LATENT[0], 1))                               # moyenne et log-variance
        self.dec = nn.Sequential(
            nn.Conv2d(LATENT[0] + 10, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, 2, 1))

    def encoder(self, x, y):
        return self.enc(ajouter_classe(x, y)).chunk(2, dim=1)

    def decoder(self, z, y):
        return self.dec(ajouter_classe(z, y))       # avant sigmoïde

    def forward(self, x, y):
        mu, logvar = self.encoder(x, y)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)     # reparamétrisation
        return self.decoder(z, y), mu, logvar


def perte_vae(sortie, x, mu, logvar):
    """Écrite à la main, par image.
    Reconstruction = entropie croisée binaire par pixel : -[x log p + (1-x) log(1-p)],
    avec p = sigmoide(sortie), ce qui se simplifie en softplus(sortie) - x * sortie.
    KL = distance entre N(mu, sigma²) et N(0, 1)."""
    reconstruction = (torch.log1p(torch.exp(-sortie.abs())) + sortie.clamp(min=0) - x * sortie).sum((1, 2, 3))
    kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum((1, 2, 3))
    return reconstruction.mean(), kl.mean()


if __name__ == "__main__":
    (GRAINE, SUF), EPOQUES = lire_graine(), 30      # python niveau0_vae.py [graine1]
    torch.manual_seed(GRAINE)
    x, y = charger("generateur")
    m = VAE()
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    t0 = time.time()
    for e in range(EPOQUES):
        tr = tk = 0
        for i in lots(len(x), 128):
            sortie, mu, logvar = m(x[i], y[i])
            r, k = perte_vae(sortie, x[i], mu, logvar)
            opt.zero_grad(); (r + k).backward(); opt.step()
            tr += r.item() * len(i); tk += k.item() * len(i)
        print(f"époque {e+1}/{EPOQUES}  reconstruction {tr/len(x):.1f}  KL {tk/len(x):.1f}  {time.time()-t0:.0f} s", flush=True)
    duree = time.time() - t0
    torch.save(m.state_dict(), MODELES / f"niveau0_vae{SUF}.pt")

    m.eval()
    t0 = time.time()
    z = torch.stack([bruit(g, LATENT) for g in GRAINES])
    with torch.no_grad():
        images = torch.cat([torch.sigmoid(m.decoder(zz, yy))
                            for zz, yy in zip(z.split(100), CLASSE_DEMANDEE.split(100))])
    t100 = (time.time() - t0) / 10
    sauver_images(f"niveau0_vae{SUF}", images, {"graine": GRAINE, "epoques": EPOQUES, "entrainement_s": round(duree, 1),
                  "temps_100_images_s": round(t100, 4), "parametres": sum(p.numel() for p in m.parameters())})
