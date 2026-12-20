# « Habille-moi » : générer des vêtements par classe
Projet IA générative, Valentine Mellone et Adam Jouini. Données : Fashion-MNIST (licence MIT). Règles de mesure : `PROTOCOLE.md`.

## Tout relancer (Python 3.12, CPU)
```
pip install -r requirements.txt
python juge.py            # classifieur juge, 3 min (refuse de se réentraîner si modeles/juge.pt existe)
python niveau0_vae.py     # niveau 0, 9 min
python eval.py reel niveau0_vae
python niveau1_gan.py 0 R1  # niveau 1 retenu, 28 min (les variantes ratées : voir PROTOCOLE.md)
python eval.py niveau1_gan_R1
python comparer.py niveau0_vae niveau1_gan_R1   # cas améliorés / dégradés
sh lancer_niveau2.sh        # niveau 2 : entraînement (35 min) + 9 variantes + mesures, environ 2 h 30 sur CPU
python figures_niveau2.py 2 && python figures_niveau2.py 3   # DDPM vs DDIM et guidage
sh lancer_niveau3.sh        # niveau 3 : diffusion latente, 71 s + 9 variantes + mesures, environ 30 min
sh lancer_niveau3_long.sh   # variante du niveau 3 : 60 000 itérations (58 min mesurées) + 4 variantes + mesures
sh lancer_graine1.sh        # deuxième graine d'entraînement des 4 niveaux, environ 2 h
python plafond_vae.py && python eval.py reel_bis niveau3_plafond   # plafond du niveau 3 : vraies images passées dans le VAE
sh lancer_ameliorations.sh  # niveau 3 long graine 1, GAN avec R1 de force 1 et 100, KID du juge (environ 2 h 30)
python kid_juge.py          # KID dans l'espace du juge -> kid_juge.csv
python copies.py            # les modèles recopient-ils l'entraînement ? -> copies.csv, figures/copies.png
python preparer_test_humain.py   # test humain : fabrique test_humain/test.html (50 paires vraie / générée, clé dans cles.csv)
python eval.py test_humain       # dépouille les codes collés dans test_humain/reponses.txt
```
Sous Windows, si les accents posent problème : `set PYTHONUTF8=1` (cmd) ou `$env:PYTHONUTF8=1` (PowerShell).

`eval.py` écrit une ligne par essai dans `results.csv`, le détail image par image dans `images/*_cas.csv` et les grilles dans `figures/`.

## Recalculer les chiffres sans réentraîner
Les images générées (`images/*.npz`) et les modèles (`modeles/`) sont dans le dépôt : `python eval.py <essai>` recalcule sa ligne de `results.csv`. Fashion-MNIST et les poids d'Inception (KID) se téléchargent au premier lancement.

Exception : les lignes `niveau3bug_*` gardent la trace du premier essai raté du niveau 3 (voir `PROTOCOLE.md`). Leurs images ont été remplacées, elles ne se recalculent donc pas.

## Refaire le rapport

```
python figures_rapport.py    # figures du rapport et choix des erreurs montrées
python rapport.py            # remplit rapport_modele.html avec les CSV -> rapport.html
```

Le rapport rendu est `Rapport_Mellone_Valentine_Jouini_Adam.pdf` (4 pages). Il vient de `Rapport_final_Mellone_Valentine_Jouini_Adam.docx` : `python rapport_word.py` refait une version Word depuis `rapport.html`, qu'on a ensuite relue et retouchée dans Word.

## Vidéo

`video_GenAI_Mellone_Jouini.mp4` (4 min 23) : démo en direct de chaque niveau sur les mêmes exemples (`python demo.py`), puis lecture commentée du tableau des résultats.
