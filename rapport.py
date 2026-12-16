"""Fabrique le rapport : tous les chiffres viennent des fichiers de mesure, aucun n'est tapé à la main dans les tableaux.
    python figures_rapport.py && python rapport.py   ->  rapport.html (à imprimer en PDF)
"""
import base64
import csv
import io
import re

import numpy as np
from PIL import Image

from commun import CLASSES, FIGURES, IMAGES, RACINE


def lire(f):
    return list(csv.DictReader(open(RACINE / f, encoding="utf-8")))


R = {l["essai"]: l for l in lire("results.csv")}
H = {l["source"]: l for l in lire("test_humain/resultats.csv")}
C = {l["essai"]: l for l in lire("copies.csv")}
virgule = lambda s: s.replace(".", ",")
pct = lambda v: virgule(f"{100 * float(v):.1f}") + " %"
dec = lambda v, n=2: virgule(f"{float(v):.{n}f}")


def duree(s):
    s = round(float(s))
    return f"{s // 60} min {s % 60:02d}"


def ok(nom):
    return [l["ok"] == "1" for l in csv.DictReader(open(IMAGES / f"{nom}_cas.csv", encoding="utf-8"))]


def cas(a, b):
    x, y = ok(a), ok(b)
    return sum(j and not i for i, j in zip(x, y)), sum(i and not j for i, j in zip(x, y))


def png64(chemin):
    return "data:image/png;base64," + base64.b64encode(chemin.read_bytes()).decode()


def vignette(nom, g):
    x = Image.fromarray(np.load(IMAGES / f"{nom}.npz")["images"][g, 0]).resize((128, 128), Image.NEAREST)
    t = io.BytesIO(); x.save(t, "PNG")
    return "data:image/png;base64," + base64.b64encode(t.getvalue()).decode()


VAE, GAN, N2, N3, N3L = "niveau0_vae", "niveau1_gan_R1", "niveau2_ddim50_w2", "niveau3_ddim50_w2", "niveau3long_ddim50_w2"

# ---------- tableau principal ----------
noms = [("reel", "Vraies images"), (VAE, "<b>0</b> · VAE"), (GAN, "<b>1</b> · GAN (R1)"), (N2, "<b>2</b> · Diffusion"),
        (N3, "<b>3</b> · Latente"), (N3L, "3 long (variante)")]
lignes = []
for n, t in noms:
    r, g1 = R[n], R.get(n + "_graine1")
    entr = duree(r["entrainement_s"]) if r["entrainement_s"] else "–"
    if n in (N3, N3L):
        entr += " <small>+ VAE</small>"
    tps = r["temps_100_images_s"]
    lignes.append(f"<tr class='{'ref' if n == 'reel' else 'var' if n == N3L else ''}'><td>{t}</td><td>{pct(r['precision'])}</td>"
                  f"<td>{pct(g1['precision']) if g1 else '–'}</td><td>{100 * float(r['prec_Chemise']):.0f} %</td><td>{r['classes_couvertes']}</td>"
                  f"<td>{dec(r['diversite'])}</td><td>{dec(r['couverture'])}</td><td>{dec(abs(float(r['kid'])), 3)}</td>"
                  f"<td>{dec(g1['kid'], 3) if g1 else '–'}</td>"
                  f"<td>{H[n]['pct_trompe'].split('.')[0] + ' %' if n in H else '–'}</td><td>{entr}</td>"
                  f"<td>{(dec(tps, 1 if float(tps) > 1 else 2) + ' s') if tps else '–'}</td></tr>")
TABLEAU = "\n".join(lignes)

# ---------- améliorés / dégradés ----------
CAS = "\n".join(f"<tr><td>{t}</td><td class='plus'>+{cas(a, b)[0]}</td><td class='moins'>−{cas(a, b)[1]}</td></tr>" for t, a, b in [
    ("0 → 1 (VAE → GAN R1)", VAE, GAN), ("1 → 2 (GAN → diffusion)", GAN, N2), ("2 → 3 (pixels → latent)", N2, N3),
    ("3 → 3 long", N3, N3L)])

# ---------- DDPM / DDIM ----------
def ligne_pas(m, e):
    a, b = R[f"niveau2_{m}{e}_w2"], R.get(f"niveau3_{m}{e}_w2")
    return (f"<tr><td>{m.upper()} {e}</td><td>{pct(a['precision'])}</td><td>{dec(a['kid'], 3)}</td><td>{dec(a['temps_100_images_s'], 0)} s</td>"
            f"<td>{pct(b['precision'])}</td><td>{dec(b['kid'], 3)}</td></tr>")
PAS = "\n".join(ligne_pas(m, e) for m, e in [("ddim", 10), ("ddim", 50), ("ddim", 250), ("ddpm", 10), ("ddpm", 50), ("ddpm", 1000)])

# ---------- erreurs commentées ----------
COMM = {l.split("|")[0]: l.split("|")[1] for l in (RACINE / "rapport_commentaires.txt").read_text(encoding="utf-8").splitlines() if "|" in l}
TITRES = {VAE: "0 · VAE", GAN: "1 · GAN", N2: "2 · Diffusion", N3: "3 · Latente"}
ERREURS, vu = "", None
for l in lire("rapport_erreurs.csv"):
    if l["essai"] != vu:
        ERREURS += "</div>" if vu else ""
        vu = l["essai"]; ERREURS += f"<div class='errs'><div class='niv'>{TITRES[vu]}</div>"
    cle = f"{l['essai']}/{l['graine_montree']}"
    ERREURS += (f"<div class='err'><img src='{vignette(l['essai'], int(l['graine_montree']))}'><p><b>{l['demandee']} → {l['vue_par_le_juge']}</b> "
                f"({l['nombre']})<br>{COMM[cle]}</p></div>")

ERREURS += "</div>"

page = (RACINE / "rapport_modele.html").read_text(encoding="utf-8")
for k, v in {"TABLEAU": TABLEAU, "CAS": CAS, "PAS": PAS, "ERREURS": ERREURS,
             "FIG_NIVEAUX": png64(FIGURES / "rapport_niveaux.png")}.items():
    page = page.replace("{{" + k + "}}", v)
# chiffres dans le texte : {{p:essai}} précision, {{k:essai}} KID, {{v:essai}} variété, {{c:essai}} couverture, {{d:essai}} durée, {{t:essai}} temps
for lettre, champ, f in [("p", "precision", pct), ("k", "kid", lambda v: dec(v, 3)), ("v", "diversite", dec), ("c", "couverture", dec),
                         ("d", "entrainement_s", duree), ("t", "temps_100_images_s", lambda v: dec(v, 1 if float(v) > 1 else 2) + " s")]:
    page = re.sub(r"\{\{" + lettre + r":(\w+)\}\}", lambda m: f(R[m[1]][champ]), page)
page = re.sub(r"\{\{copie:(\w+)\}\}", lambda m: virgule(C[m[1]]["pct_suspectes_pixels"]) + " %", page)
reste = re.findall(r"\{\{.*?\}\}", page)
# espaces insécables à la française, dans le corps seulement
tete, corps = page.split("<body>")
corps = re.sub(r" ([:;?!»%])", "\u00a0\\1", corps).replace("« ", "«\u00a0")
corps = re.sub(r"(\d) (\d{3}|s\b|min\b|étapes|images)", "\\1\u00a0\\2", corps).replace("p. ", "p.\u00a0")
page = tete + "<body>" + corps
(RACINE / "rapport.html").write_text(page, encoding="utf-8", newline="\n")
print("rapport.html écrit", "| manquant :" if reste else "", reste)
