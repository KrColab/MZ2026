# Zhlukovanie slovenských správ

TF-IDF + KMeans vs. embeddingy (e5-sk-small, multilingual-e5-large-instruct) + UMAP + HDBSCAN
na datasete SMESum (protokol SkMTEB `SMESumCategoryClustering`) a 20 Newsgroups ako kontrola pipeline.

## Spustenie

```bash
uv sync
uv run python -m src.run --dataset sme     # hlavný experiment
uv run python -m src.run --dataset 20ng    # kontrola pipeline
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # záznam behov
```

Voliteľne len jeden model: `--models e5-sk-small`.

Doplnkové analýzy (AMI, koherencia NPMI, férové porovnanie KMeans vs. HDBSCAN, HDBSCAN naprieč seedmi,
silhouette TF-IDF pre k = 2..60) — spúšťať po hlavnom behu, výstup v `outputs/<dataset>/extra/`:

```bash
uv run python -m src.extra --dataset sme
uv run python -m src.extra --dataset 20ng
```

Test vniknutého slova: hodnotiteľ vyplní stĺpec `rater_answer` v kópii hárkov `outputs/<dataset>/intruder/*_hodnotitel.csv`
a uloží ich do `outputs/<dataset>/intruder/answers/<meno>/`. Vyhodnotenie (presnosť a zhoda hodnotiteľov):

```bash
uv run python -m src.intruder_score --dataset sme
uv run python -m src.intruder_score --dataset sme --answers answers_llm   # automatizovaný hodnotiteľ (LLM), oddelene
```

## Čo beh vytvorí (`outputs/<dataset>/`)

| Súbor | Obsah |
|---|---|
| `report_tables.md` | vyplnené tabuľky do správy (časti 2, 3, 6, 8, citlivosť, prefix) |
| `metrics.csv` | všetky metriky pre každú metódu |
| `clusters_<metóda>.csv` | veľkosť, c-TF-IDF slová, reprezentatívne titulky, dominantná kategória |
| `stability.csv` | V-measure a ARI pre 10 seedov, párové ARI |
| `sensitivity.csv` | UMAP + HDBSCAN pri rôznych n_neighbors, min_cluster_size, EOM/leaf |
| `prefix_ablation.csv` | e5-sk-small bez prefixu vs. `query: ` |
| `intruder/` | test vniknutého slova: hárky pre hodnotiteľov a kľúč (VO3) |
| `figures/` | Plotly grafy, HTML (interaktívne) aj PDF (statické) |

Natrénované modely (KMeans, UMAP, HDBSCAN s `prediction_data=True`) sú v `data/models/<dataset>/`.

## Reprodukovateľnosť

- Všetky parametre sú v `config.yaml`, vrátane revízie datasetu a modelov (HF commit).
- Seed pre vzorkovanie, SVD, KMeans aj UMAP. UMAP so seedom beží na jednom vlákne.
- Embeddingy sa počítajú raz: `data/embeddings/<model>_<revízia>_<hash-dát>.npy` (+ `.json` s časom výpočtu).
- Lematizácia Stanza sa cachuje v `data/processed/`.
- PDF export cez Kaleido 1.x potrebuje Chrome (v Dockeri `uv run plotly_get_chrome`).

## Moduly

`src/data.py` načítanie · `src/preprocess.py` čistenie a lematizácia · `src/embed.py` TF-IDF/LSA a embeddingy ·
`src/cluster.py` KMeans, UMAP + HDBSCAN, priradenie nových dokumentov · `src/describe.py` c-TF-IDF a test vniknutého slova ·
`src/evaluate.py` metriky · `src/viz.py` grafy · `src/run.py` celý experiment ·
`src/extra.py` doplnkové analýzy · `src/intruder_score.py` vyhodnotenie testu vniknutého slova.

LLM názvy zhlukov (`describe.llm_name`) sú zatiaľ stub, stĺpec „Názov“ sa dopĺňa ručne.
