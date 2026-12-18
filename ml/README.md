# Scanner de briques (100 % local)

Vidéo de 5 s d'une table -> pièces détectées et comptées -> sets compatibles de `catalog.db`.

## Prérequis

- Windows 10/11, Python 3.12 (`py -3.12`)
- Pour l'entraînement réel : GPU NVIDIA avec pilote à jour (tout tourne aussi en CPU, lentement)

Rien d'autre à installer à la main.

## Clé en main

Double-clic sur **`LANCER.bat`** à la racine du projet. Il installe ce qui manque, importe les modèles
et les pièces, génère les données, entraîne les deux modèles et construit l'index.

Pour mettre en pause, ferme la fenêtre. Pour reprendre, double-clique à nouveau :
les étapes finies sont sautées, la génération reprend à la scène/pièce en cours,
les entraînements reprennent à la dernière epoch terminée.

## L'entraînement automatique

Après l'entraînement initial, `LANCER.bat` enchaîne des **tours d'amélioration** tant que l'examen est sous l'objectif (80 %) :
nouvelles scènes, repérage des erreurs (la vérité des scènes synthétiques est connue), réentraînement, nouvel examen.

- **Examen** : 30 scènes jamais utilisées pour apprendre. Score = pièces trouvées *et* bien identifiées / pièces présentes.
- **`PROGRESSION.mp4`** (à la racine) : une scène difficile filmée, chaque image est un moment de l'apprentissage.
  Vert = juste, rouge = mauvaise pièce, gris = non détectée. Mise à jour après chaque epoch.
- Les scènes contiennent des pièces translucides et des briques clipsées entre elles.

```
LANCER.bat --objectif 90     viser plus haut
LANCER.bat --pieces 500      se limiter aux 500 pièces les plus utiles (objectif atteint bien plus vite)
LANCER.bat --jobs 2          moins de Blender en parallèle (si la mémoire sature)
```

Il n'y a pas d'arrêt automatique avant l'objectif : ferme la fenêtre pour mettre en pause.
80 % sur des images de synthèse ne garantit pas 80 % sur tes vidéos : pour ça, voir ci-dessous.

## Utilisation du matériel

Détecté à chaque lancement, à partir de la mémoire vidéo libre :

| Étape | Réglage automatique |
| --- | --- |
| Rendu Blender | plusieurs processus (2,5 Go de vidéo, 5 Go de RAM et 3 fils chacun), répartis sur toutes les cartes |
| Détecteur | lot ajusté pour remplir 80 % de la mémoire vidéo (une seule carte) |
| Reconnaissance | lot proportionnel à la mémoire, toutes les cartes ; divisé par deux en cas de débordement |
| Index et correction d'erreurs | gros lots, lectures en parallèle |

L'entraînement demande une carte NVIDIA.

## Partager le modèle entraîné

Les modèles sont publiés dans la [Release `modeles`](https://github.com/TisaTHor08/Let-sGo/releases/tag/modeles)
(trop gros pour l'historique git).

- **Propriétaire du dépôt** : double-clic une fois sur `PUBLIER.bat` (connexion GitHub). Ensuite `LANCER.bat`
  publie automatiquement après chaque tour qui améliore le score.
- **Tout le monde** : sur une installation neuve, `LANCER.bat` télécharge le modèle publié au lieu de l'entraîner.
  `LANCER.bat --continuer` l'améliore, `LANCER.bat --depuis-zero` l'ignore.

Jamais envoyés : tes vidéos, tes photos, les images de tes corrections. L'index publié contient en revanche les
vecteurs numériques calculés à partir des pièces que tu as corrigées.

## Tester et améliorer

Double-clic sur **`TESTER.bat`** : la page http://127.0.0.1:8081 s'ouvre.

1. « Importer une vidéo » : progression et pièces trouvées s'affichent en direct.
2. Valide ou corrige chaque pièce, encadre celles qui ont été oubliées, enregistre.
3. Les corrections entrent tout de suite dans l'index. Toutes les 5 vidéos, le détecteur et l'encodeur
   sont réentraînés automatiquement (coupable, ça reprend au prochain lancement).
4. Le score est la part de pièces justes **avant correction**, sur les 5 dernières vidéos jamais vues.
   Arrivé à 99 %, le réentraînement automatique s'arrête.

Les images réelles ne servent au détecteur que si la case « Toutes les pièces sont encadrées » est cochée.
Les modèles précédents sont gardés dans `ml/data/models-versions/`.

---

Le reste de cette page décrit les étapes une par une, pour qui veut les lancer à la main.

## Installation

Depuis la racine du projet :

```powershell
powershell -ExecutionPolicy Bypass -File ml\setup.ps1
```

Le script crée `ml\.venv`, choisit PyTorch CUDA ou CPU selon la machine, puis importe :

- Blender 4.2 LTS portable
- la bibliothèque LDraw officielle (`complete.zip`)
- les poids YOLO11s et DINOv2-Small
- la correspondance entre les pièces de `catalog.db` et les géométries LDraw

Tout va dans `ml\data\` (ou dans le dossier désigné par la variable `BRICK_DATA`).
Relancer le script ne retélécharge pas ce qui est déjà là.

## Utilisation

Sur la machine finale (RTX 4060 Ti) :

```powershell
$py = "ml\.venv\Scripts\python.exe"

# 1. Données (reprend où ça s'est arrêté en cas d'interruption)
& $py ml\brick.py generate scenes --count 800
& $py ml\brick.py generate refs --views 24

# 2. Entraînement + export ONNX
& $py ml\brick.py train detector
& $py ml\brick.py train embedder

# 3. Index de recherche
& $py ml\brick.py index

# 4. Scanner
& $py ml\brick.py scan C:\chemin\vers\video.mp4
& $py ml\brick.py serve        # ou en API : POST http://127.0.0.1:8081/scan, champ "video"
```

### Essai rapide (quelques minutes, même sans GPU)

Pour vérifier que la chaîne fonctionne avant un vrai run. Les modèles obtenus ne reconnaîtront rien,
et les données se mélangeront aux suivantes : supprimer ensuite `data\scenes`, `data\refs`, `data\runs`, `data\models`.

```powershell
& $py ml\brick.py generate scenes --count 10 --frames 6 --width 384 --height 216 --samples 4 --max-parts 8 --min-objects 8 --max-objects 12
& $py ml\brick.py generate refs --max-parts 8 --views 6 --width 128 --height 128 --samples 4
& $py ml\brick.py train detector --epochs 1 --batch 4 --imgsz 320 --workers 0
& $py ml\brick.py train embedder --epochs 1 --batch 8 --workers 0
& $py ml\brick.py index
```

## Quelles pièces sont reconnues ?

Toute pièce Rebrickable **non imprimée présente dans au moins 2 sets**, plus tout ce que contient `catalog.db`.
Sont exclus : autocollants, livrets/porte-clés et décors en carton.
Les références de même forme (variantes de moule, assemblages de couleurs différentes) partagent une entrée.
Les références sans modèle 3D LDraw restent sélectionnables dans la page de correction et s'apprennent
à partir de tes vidéos.

Pour mettre à jour une ancienne installation : remplace les fichiers, relance `LANCER.bat`.
La liste est reconstruite et seules les étapes concernées sont refaites.

## Réglages utiles

| Besoin | Option |
| --- | --- |
| Commencer par les N pièces les plus fréquentes du catalogue | `--max-parts 300` (sur `generate`) |
| Forcer le GPU (erreur s'il n'est pas vu) | `--device gpu` (sur `generate`) |
| VRAM insuffisante | `--batch 8` / `--batch 32` (sur `train detector` / `train embedder`) |
| Détecteur plus léger | `brick.py assets --detector yolo11n` puis `train detector --model yolo11n` |
| Encodeur ConvNeXt-Tiny | `brick.py assets --backbone convnext` puis `train embedder --backbone convnext` |

## Fichiers

| Fichier | Rôle |
| --- | --- |
| `brick.py` | point d'entrée |
| `fetch_assets.py` | import automatique + mapping catalogue -> LDraw |
| `blender/generate_scene.py` | parseur `.dat`, physique, caméra, rendu Cycles, labels YOLO |
| `train_detector.py` | étage A : YOLO11, 1 classe |
| `train_embedder.py` | étage B : DINOv2 / ConvNeXt + ArcFace |
| `build_index.py` | index usearch |
| `scan.py` | ByteTrack, reconnaissance, couleur CIELAB, matching des sets |
| `api.py` | API FastAPI locale |
