# Mesures : moteurs d'inférence, RAM et vitesse

Mesures du 19 décembre 2026 avec `yolo26n.onnx` (2,45 M de paramètres, 10 Mo,
export brut `1×84×8400`), en 640×640 et FP32.

- **Machine** : Intel Core Ultra 7 265K, AVX2 (pas d'AVX-512), Linux.
- **Méthode** : un programme minimal par moteur, un seul à la fois, fixé sur 1 ou
  4 cœurs rapides. Deux tours, aux résultats concordants. Temps = inférence seule.
- **RAM** : mémoire résidente (RSS) du processus. Les tableaux « Docker » donnent
  la valeur de `docker stats`.

Les temps absolus changent d'une machine à l'autre. Ce sont surtout les rapports
qui comptent.

## Conclusion

`rten` est retenu : c'est le meilleur compromis RAM/vitesse parmi les moteurs
Rust testés. ONNX Runtime reste environ 1,7 fois plus rapide sur 4 threads, mais
consomme 2,4 fois plus de RAM dans son réglage normal.

## Moteurs

| Moteur | Version | 1 thread | 4 threads | RAM | Pic |
|---|---|---|---|---|---|
| ONNX Runtime (C++, via `ort`) | 1.30.0 | 45 ms | **14,5 ms** | 128 Mo | 128 Mo |
| `ultralytics-inference` (ONNX Runtime 1.31.0) | 0.0.71 | 45 ms | 15,4 ms | 136 Mo | 136 Mo |
| ONNX Runtime sans arena | 1.30.0 | 54 ms | 20 ms | 54 Mo | 89 Mo |
| `tract` | 0.23.12 | 65 ms | 24 ms | 64 Mo | 64 Mo |
| **`rten`** | 0.28.0 | 63 ms | 25 ms | **53 Mo** | **53 Mo** |
| `burn` (backend `flex`) | 0.23.0-pre.3 | 119 ms | 120 ms | 38 Mo | 51 Mo |
| `candle` | 0.11.1 | échec | échec | – | – |

- Les sorties d'ONNX Runtime, `rten` et `burn` concordent (somme et maximum). Celles
  de `tract` n'ont pas été comparées de cette façon.
- `burn` n'a pas profité des 4 threads dans la configuration testée.
- `candle` plante à l'exécution de ce modèle ; la cause n'a pas été cherchée.
- `ultralytics-inference`, la crate officielle, repose sur `ort`, donc sur ONNX
  Runtime : même vitesse à 1 ms près et un peu plus de RAM. Mesurée avec
  `with_threads(n)`, sans ses fonctions optionnelles, sur `bus.jpg` et non sur
  l'entrée synthétique des autres moteurs. L'appel `predict_image` complet, avec pré et
  post-traitement mais sans le décodage JPEG, prend 16 ms sur 4 threads. Elle
  trouve les mêmes 5 objets que ce serveur (1 bus, 4 personnes).
  ONNX Runtime et `rten`, remesurés en même temps, donnent les mêmes valeurs que
  dans le tableau.

## Serveur complet : Go et Rust

Dans Docker, avec `POOL_SIZE=1` et `INTRA_THREADS=4`. Go utilise ONNX Runtime.

Conteneurs limités à 4 cœurs, inférence médiane, deux tours :

| | Go | Rust |
|---|---|---|
| Inférence, une image à la fois | **15 ms** | 27 ms |
| Inférence, 4 images 4K simultanées | 42–43 ms | **33 ms** |
| RAM, une image à la fois | 152–160 Mo | **19–26 Mo** |
| RAM, 4 images 4K simultanées | 193–204 Mo | **20–27 Mo** |
| Pic (RSS), 4 images 4K simultanées | 254–267 Mo | **100–102 Mo** |

Sans limite de cœurs, avec `GOGC=25` côté Go :

| | Go | Rust |
|---|---|---|
| RAM après 400 analyses | 121 Mo | **19 Mo** |
| Requête complète (810×1080) | **38 ms** | 45 ms |
| Image Docker | 145 Mo | **42 Mo** |

La version Rust occupe moins dans Docker (~20 Mo) que le programme minimal
(53 Mo) car l'allocateur de musl rend la mémoire au système après chaque analyse.

## Où `rten` passe son temps

| | 1 thread | 4 threads | Gain |
|---|---|---|---|
| Convolutions | 52,8 ms | 19,8 ms | ×2,7 |
| Tout le reste | ~10 ms | ~7,5 ms | ×1,4 |

Le coût est réparti sur des dizaines de convolutions ; la plus longue prend
1,5 ms. Pour refaire la mesure : `RTEN_TIMING=1`, ou `RTEN_TIMING="by-shape=1"`
pour le détail par couche.

## Pourquoi ONNX Runtime est plus rapide

ONNX Runtime avec ses optimisations désactivées par paliers :

| | 1 thread | dont convolutions | 4 threads |
|---|---|---|---|
| ONNX Runtime, toutes optimisations | **45 ms** | 35,5 ms | **14,4 ms** |
| sans réorganisation des données (niveau `extended`) | 55 ms | 47,5 ms | 19 ms |
| sans optimisation du graphe | 58 ms | 47,5 ms | 20,7 ms |
| `rten` | 63 ms | 52,8 ms | 25 ms |

1. **Organisation des données en mémoire : la cause principale.** ONNX Runtime
   regroupe les canaux par blocs de 8 (format NCHWc, pour AVX2). Un registre du
   processeur charge alors 8 canaux d'un coup et la convolution se calcule
   directement. `rten` garde le format d'origine (NCHW) et transforme ses
   convolutions générales en multiplications de matrices (`im2col` + GEMM), ce qui
   demande de recopier et réordonner les données. Cet effet représente environ
   10 ms sur les 18 ms d'écart avec 1 thread, et 4,6 ms sur 10,5 avec 4 threads.
2. **Partage entre threads.** De 1 à 4 threads, ONNX Runtime va 3,1 fois plus vite et
   `rten` 2,5 fois. Hors convolutions, `rten` n'accélère presque pas.
3. **Routines de calcul.** À organisation comparable, les convolutions d'ONNX Runtime
   restent environ 10 % plus rapides (47,5 contre 52,8 ms).
4. **Mémoire conservée.** L'arena d'ONNX Runtime lui fait gagner 5 à 9 ms en gardant
   ses tampons entre deux analyses, au prix d'environ 75 Mo.

La fusion d'opérations compte peu : `rten` fusionne lui aussi Sigmoid + Mul en
SiLU. L'attente active des threads d'ONNX Runtime ne joue que pour 0,6 ms.

## Réglages essayés sans intérêt

| Essai | Résultat |
|---|---|
| `prepack_weights` (`rten`) | aucun gain |
| Allocateur `mimalloc` | 7 % plus rapide, mais ~135 Mo au lieu de ~20 |

## Pistes

- **Entrée plus petite** : 416×416 représente environ 2,4 fois moins de calcul,
  320×320 4 fois moins, au prix des petits objets. Nécessite un nouvel export.
  Non mesuré.
- **ONNX Runtime sans arena** si la vitesse prime : 20 ms pour 54 Mo.
- **YOLO27** est annoncé, mais ses poids ne sont
  [pas publiés](https://docs.ultralytics.com/models/yolo27) à cette date.

Non vérifié : ARM, processeurs AVX-512, `yolo26s`, export `e2e`.
