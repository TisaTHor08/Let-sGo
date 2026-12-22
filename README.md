# Let'sGo

Catalogue de sets de briques + scanner vidéo de pièces, 100 % local.

- **Lancer l'entraînement** (Windows + GPU NVIDIA) : double-clic sur `LANCER.bat`. S'entraîne et se corrige seul jusqu'à 80 %, filme sa progression (`PROGRESSION.mp4`), coupable et relançable à tout moment.
- **Modèle déjà entraîné** : publié en [Release](https://github.com/TisaTHor08/Let-sGo/releases), téléchargé automatiquement par `LANCER.bat`.
- **Tester sur une vraie vidéo** : double-clic sur `TESTER.bat`. Import, correction des erreurs, réentraînement automatique toutes les 5 vidéos.
- **Catalogue web** : `python server.py`, puis http://127.0.0.1:8080
- **Scanner vidéo** (Blender + YOLO11 + DINOv2 + ONNX) : voir [ml/README.md](ml/README.md)

Données : [Rebrickable](https://rebrickable.com/downloads/) (catalogue) et [LDraw](https://www.ldraw.org/) (géométries 3D, téléchargées à l'installation).
LEGO® est une marque du groupe LEGO, qui ne sponsorise ni n'approuve ce projet.

<!-- SCORE -->
## Avancement de l'entraînement

Mis à jour automatiquement le 22/12/2026 à 08:05 (examen du tour 4).

| Examen (scènes jamais vues à l'entraînement) | |
|---|---|
| Pièces bien identifiées | **78.9%** (objectif 80 %) |
| Pièces trouvées | 95.8% |
| Bonne pièce et bonne couleur | 33.1% |
| Erreurs : non trouvées / boîtes du suivi / reconnaissance | 4.2% / 6.2% / 10.7% |
| Pièces en orange (hésitation signalée, à refilmer) | 23.7% ; vertes justes à 91.7% |
| Pièces connues | 1000 |
| Évolution | 41% → 74% → 75% → 78% → 78% |

Scènes synthétiques, pas de vraies vidéos. Vert : bonne pièce, orange : hésite entre des pièces de même forme vue d'ici, rouge : trouvée mais mal identifiée, gris : pas trouvée.

![apercu-examen.jpg](docs/apercu-examen.jpg)

![apercu-difficile.jpg](docs/apercu-difficile.jpg)

<!-- /SCORE -->

## Licence

Logiciel libre sous [GNU AGPL-3.0](LICENSE) : utilisation, modification et redistribution autorisées, y compris commerciales, à condition de publier sous la même licence le code des versions modifiées que vous distribuez ou proposez en service en ligne.

Les composants et données tiers gardent leurs propres licences (Ultralytics YOLO11 : AGPL-3.0, LDraw : CC BY, données Rebrickable : voir leurs conditions).
