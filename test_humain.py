"""Dépouille le test humain : lit test_humain/reponses.txt (un code par ligne) et la clé cles.csv.

python eval.py test_humain   (ou python test_humain.py)
-> tableau par source, test_humain/resultats.csv
"""
import csv
import itertools
import re
import statistics

from commun import RACINE

DOSSIER = RACINE / "test_humain"
FORME = re.compile(r"HP1-([0-9a-z]{4})-([on])-([0-9a-f]{13})-([0-9a-z]{2})")


def lire_code(code):
    """Code -> (identifiant, connait Fashion-MNIST, 50 choix : image 0 ou 1 de la paire dans le fichier), ou None."""
    m = FORME.fullmatch(code.strip())
    if not m:
        return None
    corps = code.strip()[:-3]
    if int(m.group(4), 36) != sum(map(ord, corps)) % 1296:
        return None                                    # code mal recopié
    bits = "".join(f"{int(h, 16):04b}" for h in m.group(3))
    return m.group(1), m.group(2) == "o", [int(b) for b in bits[:50]]


def p_signes(ecarts):
    """Test exact par changement de signe : si l'écart de chaque personne pouvait aussi bien être
    dans l'autre sens, quelle part des 2^n combinaisons donne un total au moins aussi grand ?"""
    vu = abs(sum(ecarts)) - 1e-9
    tous = list(itertools.product((1, -1), repeat=len(ecarts)))
    return sum(abs(sum(s * e for s, e in zip(signes, ecarts))) >= vu for signes in tous) / len(tous)


def holm(ps):
    """Correction de Holm : on fait plusieurs comparaisons, donc on est plus exigeant."""
    corrigees, maxi = [0.0] * len(ps), 0.0
    for rang, i in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        maxi = max(maxi, min(1.0, (len(ps) - rang) * ps[i]))
        corrigees[i] = maxi
    return corrigees


def analyser():
    with open(DOSSIER / "cles.csv", encoding="utf-8") as f:
        cles = list(csv.DictReader(f))
    from preparer_test_humain import SOURCES
    sources = [s for s in SOURCES if any(c["source"] == s for c in cles)]
    chemin = DOSSIER / "reponses.txt"
    lignes = [l for l in chemin.read_text(encoding="utf-8").splitlines() if l.strip()] if chemin.exists() else []

    personnes, vus = [], set()
    for l in lignes:
        r = lire_code(l)
        if r is None:
            print(f"code illisible, ignoré : {l.strip()}")
        elif r[0] in vus:
            print(f"code en double, ignoré : {l.strip()}")
        else:
            vus.add(r[0]); personnes.append(r)
    n = len(personnes)
    print(f"{n} personne(s), dont {sum(p[1] for p in personnes)} qui connaissent Fashion-MNIST")
    if n < 10:
        print("ATTENTION : il faut au moins 10 personnes (consigne).")
    if n == 0:
        return

    # trompe[i] = 1 si la personne a pris l'image générée de la paire i pour la vraie
    vraie_pos = [0 if c["vraie_en_premier"] == "1" else 1 for c in cles]
    for p in personnes:
        p[2][:] = [int(choix != v) for choix, v in zip(p[2], vraie_pos)]

    def taux(groupe, source):
        """% de paires de la source où l'image générée a été prise pour la vraie, par personne."""
        idx = [i for i, c in enumerate(cles) if c["source"] == source]
        return [100 * sum(p[2][i] for i in idx) / len(idx) for p in groupe]

    connait = [p for p in personnes if p[1]]
    ne_connait_pas = [p for p in personnes if not p[1]]
    resultats = []
    print(f"\n{'source':24s} {'% trompés':>12s} {'écart-type':>11s} {'connaît':>8s} {'ne connaît pas':>15s}")
    for s in sources:
        t = taux(personnes, s)
        ligne = {"source": s, "personnes": n, "pct_trompe": round(statistics.mean(t), 1),
                 "ecart_type": round(statistics.stdev(t), 1) if n > 1 else "",
                 "pct_trompe_connait": round(statistics.mean(taux(connait, s)), 1) if connait else "",
                 "pct_trompe_ne_connait_pas": round(statistics.mean(taux(ne_connait_pas, s)), 1) if ne_connait_pas else ""}
        resultats.append(ligne)
        print(f"{s:24s} {ligne['pct_trompe']:>11}% {ligne['ecart_type']:>11} "
              f"{ligne['pct_trompe_connait']:>8} {ligne['pct_trompe_ne_connait_pas']:>15}")

    # paire par paire : utile pour commenter les erreurs dans le rapport
    with open(DOSSIER / "par_paire.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["numero", "source", "classe", "graine", "position_vraie_image", "pct_trompe"])
        for i, c in enumerate(cles):
            w.writerow([i, c["source"], c["classe"], c["graine"], c["position_vraie_image"],
                        round(100 * sum(p[2][i] for p in personnes) / n, 1)])
    with open(DOSSIER / "resultats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, resultats[0].keys()); w.writeheader(); w.writerows(resultats)
    # solidité : chaque générateur contre le hasard (50 %), puis les générateurs deux à deux
    t = {s: taux(personnes, s) for s in sources}
    justes = [100 - sum(p[2]) * 100 / len(cles) for p in personnes]
    print(f"\nbonnes réponses : {statistics.mean(justes):.1f} % (de {min(justes):.0f} à {max(justes):.0f} %), "
          f"p contre 50 % = {p_signes([j - 50 for j in justes]):.3f}")
    lignes_p = []
    for groupe in ([(s, "50 %") for s in sources], list(itertools.combinations(sources, 2))):
        ecarts = [[x - (50 if b == "50 %" else t[b][i]) for i, x in enumerate(t[a])] for a, b in groupe]
        ps = [p_signes(e) for e in ecarts]
        for (a, b), e, p, pc in zip(groupe, ecarts, ps, holm(ps)):
            lignes_p.append({"a": a, "b": b, "ecart_points": round(statistics.mean(e), 1),
                             "p": round(p, 4), "p_holm": round(pc, 4)})
            print(f"{a:24s} contre {b:24s} {statistics.mean(e):+6.1f} points  p = {p:.3f}  corrigé = {pc:.3f}")
    with open(DOSSIER / "comparaisons.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, lignes_p[0].keys()); w.writeheader(); w.writerows(lignes_p)
    print("\n% trompés = paires où l'image générée a été prise pour la vraie. 50 % = indiscernable, 0 % = toujours repérée.")


if __name__ == "__main__":
    analyser()
