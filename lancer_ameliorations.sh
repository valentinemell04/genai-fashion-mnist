#!/bin/sh
# Trois ajouts du 17 décembre (voir PROTOCOLE.md), lancés l'un après l'autre.
cd "$(dirname "$0")"
export PYTHONUTF8=1
python niveau3_latent.py entrainer 60000 long graine1
python niveau3_latent.py generer ddim 50 2 long graine1
python niveau1_gan.py 0 R1g1
python niveau1_gan.py 0 R1g100
python eval.py niveau3long_ddim50_w2_graine1 niveau1_gan_R1g1 niveau1_gan_R1g100
python kid_juge.py
echo FINI
