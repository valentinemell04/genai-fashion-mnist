#!/bin/sh
# Niveau 3 en entier : entraînement, toutes les variantes, mesures, comparaisons.
set -e
export PYTHONUTF8=1
python niveau3_latent.py entrainer 2000
for v in "ddim 50 2" "ddim 10 2" "ddpm 10 2" "ddpm 50 2" "ddim 50 0" "ddim 50 1" "ddim 50 4" "ddim 250 2" "ddpm 1000 2"; do
  set -- $v
  python niveau3_latent.py generer $1 $2 $3
  python eval.py "niveau3_$1$2_w$3" 2>&1 | grep -E "^(essai|precision|diversite|couverture|kid |temps_100|prec_Chemise)"
done
python comparer.py niveau2_ddim50_w2 niveau3_ddim50_w2
python comparer.py niveau0_vae niveau3_ddim50_w2 | tail -1
