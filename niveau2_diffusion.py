"""Niveau 2 : DDPM conditionnel par classe, avec guidage sans classifieur (CFG).
Écrits à la main (sans bibliothèque de diffusion) : le planning de bruit, l'ajout de bruit,
l'échantillonneur DDPM, l'échantillonneur DDIM et le guidage.
    python niveau2_diffusion.py entrainer
    python niveau2_diffusion.py generer ddim 50 2     (méthode, nombre d'étapes, force du guidage w)
Ajouter graine1 à la fin pour une autre graine d'entraînement.
"""
import math
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from commun import CLASSE_DEMANDEE, GRAINES, MODELES, bruit, charger, lire_graine, lots, sauver_images

T = 1000
SANS_CLASSE = 10          # 11e « classe » : on ne dit pas quelle classe (pour le guidage)


# ---------- planning de bruit (cosinus, Nichol et Dhariwal 2021) ----------
def planning_cosinus(T, s=0.008):
    """alpha_barre[t] = part du signal d'origine qui reste à l'étape t (1 au début, ~0 à la fin)."""
    t = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    alpha_barre = f / f[0]
    beta = (1 - alpha_barre[1:] / alpha_barre[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - beta, 0).float()     # alpha_barre[0..T-1]


ALPHA_BARRE = planning_cosinus(T)


def bruiter(x0, t, eps):
    """x_t = racine(alpha_barre) * x0 + racine(1 - alpha_barre) * bruit."""
    a = ALPHA_BARRE[t].view(-1, 1, 1, 1)
    return a.sqrt() * x0 + (1 - a).sqrt() * eps


# ---------- le réseau qui devine le bruit ----------
def plongement_temps(t, dim):
    demi = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(demi) / demi)
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Bloc(nn.Module):
    def __init__(self, e, s, dim_c):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, e), nn.Conv2d(e, s, 3, padding=1)
        self.cond = nn.Linear(dim_c, s)
        self.n2, self.c2 = nn.GroupNorm(8, s), nn.Conv2d(s, s, 3, padding=1)
        self.raccourci = nn.Conv2d(e, s, 1) if e != s else nn.Identity()

    def forward(self, x, c):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.cond(c)[:, :, None, None]       # on injecte l'étape t et la classe
        h = self.c2(F.silu(self.n2(h)))
        return h + self.raccourci(x)


class UNet(nn.Module):
    def __init__(self, ch=(32, 64, 128), dim_c=128, canaux=1):
        super().__init__()
        self.dim_c = dim_c
        self.temps = nn.Sequential(nn.Linear(dim_c, dim_c), nn.SiLU(), nn.Linear(dim_c, dim_c))
        self.classe = nn.Embedding(11, dim_c)
        self.entree = nn.Conv2d(canaux, ch[0], 3, padding=1)
        self.desc = nn.ModuleList([Bloc(ch[0], ch[0], dim_c), Bloc(ch[0], ch[1], dim_c), Bloc(ch[1], ch[2], dim_c)])
        self.milieu = Bloc(ch[2], ch[2], dim_c)
        self.mont = nn.ModuleList([Bloc(ch[2] * 2, ch[1], dim_c), Bloc(ch[1] * 2, ch[0], dim_c), Bloc(ch[0] * 2, ch[0], dim_c)])
        self.sortie = nn.Sequential(nn.GroupNorm(8, ch[0]), nn.SiLU(), nn.Conv2d(ch[0], canaux, 3, padding=1))

    def forward(self, x, t, y):
        c = self.temps(plongement_temps(t, self.dim_c)) + self.classe(y)
        h = self.entree(x)
        sauts = []
        for i, b in enumerate(self.desc):          # 32 -> 16 -> 8
            h = b(h, c)
            sauts.append(h)
            if i < 2:
                h = F.avg_pool2d(h, 2)
        h = self.milieu(h, c)
        for i, b in enumerate(self.mont):          # 8 -> 16 -> 32
            h = b(torch.cat([h, sauts.pop()], 1), c)
            if i < 2:
                h = F.interpolate(h, scale_factor=2, mode="nearest")
        return self.sortie(h)


# ---------- génération ----------
def bruit_predit(m, x, t, y, w):
    """Guidage sans classifieur : eps = eps_sans_classe + (1 + w) * (eps_classe - eps_sans_classe).
    w = 0 : modèle conditionnel seul ; w plus grand : on insiste sur la classe."""
    tt = torch.full((len(x),), t, dtype=torch.long)
    if w == 0:
        return m(x, tt, y)
    e = m(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([y, torch.full_like(y, SANS_CLASSE)]))
    avec, sans = e.chunk(2)
    return sans + (1 + w) * (avec - sans)


@torch.no_grad()
def echantillonner(m, xT, y, methode, etapes, w, gen, borne=1.0):
    """DDPM : on suit la chaîne de Markov pas à pas (etapes = T).
    DDIM (eta = 0) : on saute des étapes, sans tirer de nouveau bruit (déterministe).
    borne : les pixels sont entre -1 et 1, donc on borne l'image propre estimée (None = pas de borne)."""
    x = xT
    pas = torch.linspace(T - 1, 0, etapes).round().long().tolist()
    for i, t in enumerate(pas):
        eps = bruit_predit(m, x, t, y, w)
        a = ALPHA_BARRE[t]
        a_prec = ALPHA_BARRE[pas[i + 1]] if i + 1 < len(pas) else torch.tensor(1.0)
        x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()                    # image propre estimée
        if borne is not None:
            x0 = x0.clamp(-borne, borne)
        eps = (x - a.sqrt() * x0) / (1 - a).sqrt()                     # bruit cohérent avec x0 borné
        if methode == "ddim":
            x = a_prec.sqrt() * x0 + (1 - a_prec).sqrt() * eps
        else:
            # DDPM : moyenne de la loi a posteriori q(x_{t-1} | x_t, x0) + un bruit frais
            beta = 1 - a / a_prec
            moyenne = (a_prec.sqrt() * beta * x0 + (1 - beta).sqrt() * (1 - a_prec) * x) / (1 - a)
            if i + 1 < len(pas):
                variance = beta * (1 - a_prec) / (1 - a)
                x = moyenne + variance.sqrt() * torch.randn(x.shape, generator=gen)
            else:
                x = moyenne
    return x


def generer(m, methode, etapes, w):
    m.eval()
    xT = torch.stack([bruit(g, (1, 32, 32)) for g in GRAINES])
    sorties = []
    for k, (a, b) in enumerate(zip(xT.split(100), CLASSE_DEMANDEE.split(100))):
        gen = torch.Generator().manual_seed(10_000 + k)      # bruits des étapes DDPM, fixés aussi
        sorties.append(echantillonner(m, a, b, methode, etapes, w, gen))
    return (torch.cat(sorties) + 1) / 2


if __name__ == "__main__":
    GRAINE, SUF = lire_graine()
    action = sys.argv[1]
    if action == "entrainer":
        ITERATIONS = int(sys.argv[2])
        torch.manual_seed(GRAINE)
        x, y = charger("generateur")
        x = x * 2 - 1                                  # images entre -1 et 1
        m = UNet()
        ema = UNet(); ema.load_state_dict(m.state_dict()); ema.requires_grad_(False)
        opt = torch.optim.Adam(m.parameters(), 2e-4)
        print("paramètres :", sum(p.numel() for p in m.parameters()), flush=True)
        t0, it, total = time.time(), 0, 0
        while it < ITERATIONS:
            for i in lots(len(x), 128):
                x0, c = x[i], y[i].clone()
                c[torch.rand(len(c)) < 0.1] = SANS_CLASSE     # 10 % sans classe : apprend aussi p(x)
                t = torch.randint(0, T, (len(i),))
                eps = torch.randn_like(x0)
                perte = F.mse_loss(m(bruiter(x0, t, eps), t, c), eps)
                opt.zero_grad(); perte.backward(); opt.step()
                with torch.no_grad():                          # moyenne glissante des poids (EMA)
                    for pe, p in zip(ema.parameters(), m.parameters()):
                        pe.lerp_(p, 1 - 0.995)
                total += perte.item(); it += 1
                if it % 500 == 0:
                    print(f"itération {it}/{ITERATIONS}  perte {total/500:.4f}  {time.time()-t0:.0f} s", flush=True)
                    total = 0
                if it == ITERATIONS:
                    break
        duree = time.time() - t0
        torch.save({"ema": ema.state_dict(), "entrainement_s": round(duree, 1), "iterations": ITERATIONS},
                   MODELES / f"niveau2_diffusion{SUF}.pt")
    else:
        methode, etapes, w = sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
        sauve = torch.load(MODELES / f"niveau2_diffusion{SUF}.pt")
        m = UNet(); m.load_state_dict(sauve["ema"])
        t0 = time.time()
        images = generer(m, methode, etapes, w)
        t100 = (time.time() - t0) / 10
        w_txt = f"{w:g}".replace(".", "_")
        sauver_images(f"niveau2_{methode}{etapes}_w{w_txt}{SUF}", images,
                      {"graine": GRAINE, "iterations": sauve["iterations"], "entrainement_s": sauve["entrainement_s"],
                       "temps_100_images_s": round(t100, 2), "methode": methode, "etapes": etapes, "w": w})
