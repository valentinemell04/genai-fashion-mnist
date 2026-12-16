#!/bin/sh
# Deuxième graine d'entraînement pour les 4 niveaux (mêmes réglages, essai officiel seulement).
set -e
export PYTHONUTF8=1
python niveau0_vae.py graine1
python niveau3_latent.py entrainer 2000 graine1
python niveau3_latent.py generer ddim 50 2 graine1
python niveau2_diffusion.py entrainer 2000 graine1
python niveau2_diffusion.py generer ddim 50 2 graine1
python niveau1_gan.py 1 R1
python eval.py niveau0_vae_graine1 niveau1_gan_R1_graine1 niveau2_ddim50_w2_graine1 niveau3_ddim50_w2_graine1 2>&1 | grep -E "^(essai|precision|classes|diversite|couverture|kid |entrainement|prec_Chemise)"
