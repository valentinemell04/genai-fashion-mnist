#!/bin/sh
# Niveau 2 en entier : entraînement, puis toutes les variantes de génération, puis les mesures.
set -e
export PYTHONUTF8=1
python niveau2_diffusion.py entrainer 2000
for v in "ddim 50 2" "ddim 10 2" "ddpm 10 2" "ddpm 50 2" "ddim 50 0" "ddim 50 1" "ddim 50 4" "ddim 250 2" "ddpm 1000 2"; do
  set -- $v
  python niveau2_diffusion.py generer $1 $2 $3
  python eval.py "niveau2_$1$2_w$3" 2>&1 | grep -E "^(essai|precision|diversite|couverture|kid |temps_100|prec_Chemise)"
done
