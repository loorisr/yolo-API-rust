# yolo-API-rust

Détection d'objets YOLO26 sur CPU : un snapshot JPEG/PNG en entrée, du JSON en
sortie. Même API HTTP que [yolo-API](https://github.com/loorisr/yolo-API) (Go),
avec le moteur [rten](https://github.com/robertknight/rten) à la place d'ONNX
Runtime pour réduire la RAM.

```bash
docker run -d -p 8080:8080 -e POOL_SIZE=1 -e INTRA_THREADS=4 ghcr.io/loorisr/yolo-api-rust:latest
curl -F image=@tests/testdata/bus.jpg "localhost:8080/v1/detect?min_conf=0.3&classes=person,bus"
```

Ou avec `docker-compose.yml` : `docker compose up -d` (ajouter `--build` pour
compiler localement). L'image est publiée pour amd64 uniquement.

Le contrat complet est dans `openapi.yaml`.

## Comparaison avec la version Go

Mesuré en local dans Docker, avec `POOL_SIZE=1` et `INTRA_THREADS=4` :

| | Go + ONNX Runtime (`GOGC=25`) | Rust + rten |
|---|---|---|
| RAM après 400 analyses (810×1080) | 121 Mo | 19 Mo |
| Pic (RSS), images 4K, 4 requêtes simultanées | 196 Mo | 89 Mo |
| Inférence | ~15 ms | ~30 ms |
| Requête complète (810×1080) | 38 ms | 45 ms |
| Image Docker | 145 Mo | 29 Mo |

Détails, autres moteurs testés et explications : [BENCHMARKS.md](BENCHMARKS.md).

## Différences

- `MODEL_URL` et `MODEL_SHA256` ne sont pas pris en charge : le serveur refuse
  de démarrer s'ils sont définis.
- `ORT_LIB_PATH` est ignoré et `ort_version` vaut toujours `"rten"` dans `/ready`.
- Les poids du modèle et les threads (`POOL_SIZE × INTRA_THREADS`) sont partagés
  entre les analyses simultanées. Une analyse seule peut utiliser tous les threads.
- Les scores varient légèrement sur les JPEG, car le décodeur reconstruit les
  couleurs autrement. L'écart n'est visible que sur de très petites images.
- Le texte détaillé après `bad image (jpeg/png required):` est différent.

## Développement

```bash
cargo test
cargo clippy --all-targets -- -D warnings
scripts/test-api.sh -u http://localhost:8080   # contre un serveur lancé
```

Licence AGPL-3.0, comme la version Go.
