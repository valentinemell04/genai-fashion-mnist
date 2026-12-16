"""Compare deux niveaux cas par cas (même graine, même classe) :  python comparer.py niveau0_vae niveau1_gan"""
import csv
import sys

from commun import CLASSES, IMAGES


def lire(nom):
    with open(IMAGES / f"{nom}_cas.csv", encoding="utf-8") as f:
        return [(r["demandee"], r["ok"] == "1") for r in csv.DictReader(f)]


a, b = lire(sys.argv[1]), lire(sys.argv[2])
print(f"{'classe':10s} {'améliorés':>10s} {'dégradés':>10s}")
for c in [*CLASSES, "TOTAL"]:
    paires = [(o1, o2) for (d, o1), (_, o2) in zip(a, b) if c in (d, "TOTAL")]
    print(f"{c:10s} {sum(o2 and not o1 for o1, o2 in paires):10d} {sum(o1 and not o2 for o1, o2 in paires):10d}")
