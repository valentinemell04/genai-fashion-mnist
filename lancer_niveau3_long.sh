#!/bin/sh
# Variante longue du niveau 3 : 60 000 itérations (35 min visées, 58 min mesurées, voir PROTOCOLE.md).
set -e
export PYTHONUTF8=1
python niveau3_latent.py entrainer 60000 long
for v in "ddim 50 2" "ddpm 50 2" "ddim 10 2" "ddpm 10 2"; do
  set -- $v
  python niveau3_latent.py generer $1 $2 $3 long
  python eval.py "niveau3long_$1$2_w$3" 2>&1 | grep -E "^(essai|precision|diversite|couverture|kid |temps_100|prec_Chemise)"
done
python comparer.py niveau3_ddim50_w2 niveau3long_ddim50_w2
python comparer.py niveau2_ddim50_w2 niveau3long_ddim50_w2
