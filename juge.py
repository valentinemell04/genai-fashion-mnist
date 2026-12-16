"""Le classifieur juge. Entraîné UNE fois sur de vraies images, il note tous les niveaux."""
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from commun import CLASSES, MODELES, charger, lots


class Juge(nn.Module):
    def __init__(self):
        super().__init__()
        def bloc(e, s):
            return [nn.Conv2d(e, s, 3, padding=1), nn.BatchNorm2d(s), nn.ReLU(), nn.MaxPool2d(2)]
        self.conv = nn.Sequential(*bloc(1, 32), *bloc(32, 64), *bloc(64, 128), nn.Flatten(),
                                  nn.Linear(128 * 4 * 4, 128), nn.ReLU())
        self.sortie = nn.Linear(128, 10)

    def caracteristiques(self, x):
        return self.conv(x)

    def forward(self, x):
        return self.sortie(F.dropout(self.conv(x), 0.3, self.training))


def charger_juge():
    m = Juge()
    m.load_state_dict(torch.load(MODELES / "juge.pt"))
    return m.eval()


def par_lots(f, x):
    with torch.no_grad():
        return torch.cat([f(b) for b in x.split(500)])


if __name__ == "__main__":
    if (MODELES / "juge.pt").exists():
        raise SystemExit("Le juge existe déjà : on ne le réentraîne pas (protocole).")
    torch.manual_seed(0)
    x, y = charger("juge")
    m = Juge()
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    EPOQUES = 10
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOQUES)
    t0 = time.time()
    for e in range(EPOQUES):
        m.train()
        total = 0
        for i in lots(len(x), 128):
            perte = F.cross_entropy(m(x[i]), y[i])
            opt.zero_grad(); perte.backward(); opt.step()
            total += perte.item() * len(i)
        plan.step()
        print(f"époque {e+1}/{EPOQUES}  perte {total/len(x):.3f}  {time.time()-t0:.0f} s", flush=True)
    m.eval()
    xt, yt = charger("test")
    ok = par_lots(m, xt).argmax(1) == yt
    print(f"précision sur les 10 000 vraies images de test : {ok.float().mean():.1%}")
    for c, nom in enumerate(CLASSES):
        print(f"  {nom:10s} {ok[yt == c].float().mean():.1%}")
    torch.save(m.state_dict(), MODELES / "juge.pt")
