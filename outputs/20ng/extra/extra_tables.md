# Doplnkové analýzy

## AMI a NPMI koherencia

| method                                 |   n_clusters |   v_measure |   ami |   npmi_mean |   npmi_median |   ami_no_noise |
|:---------------------------------------|-------------:|------------:|------:|------------:|--------------:|---------------:|
| tfidf + KMeans (k=20, známe)           |           20 |       0.410 | 0.408 |       0.340 |         0.296 |        nan     |
| tfidf + KMeans (k=28, silhouette)      |           28 |       0.411 | 0.408 |       0.356 |         0.306 |        nan     |
| e5-sk-small + KMeans (k=20, známe)     |           20 |       0.533 | 0.531 |       0.239 |         0.258 |        nan     |
| e5-sk-small + KMeans (k=2, silhouette) |            2 |       0.224 | 0.224 |       0.024 |         0.024 |        nan     |
| e5-sk-small + UMAP + HDBSCAN (eom)     |           91 |       0.504 | 0.495 |       0.327 |         0.366 |          0.666 |
| e5-sk-small + UMAP + HDBSCAN (leaf)    |          148 |       0.331 | 0.308 |       0.328 |         0.368 |          0.599 |

## Férové porovnanie KMeans vs. HDBSCAN

| representation   | vs             | variant                                                  |   n_docs |   homogeneity |   v_measure |   ari |   ami |
|:-----------------|:---------------|:---------------------------------------------------------|---------:|--------------:|------------:|------:|------:|
| e5-sk-small      | HDBSCAN (eom)  | HDBSCAN (eom), bez šumu                                  |    11572 |         0.737 |       0.675 | 0.553 | 0.666 |
| e5-sk-small      | HDBSCAN (eom)  | KMeans k=20, tie isté dokumenty                          |    11572 |         0.621 |       0.622 | 0.548 | 0.620 |
| e5-sk-small      | HDBSCAN (eom)  | KMeans k=91 (= počet zhlukov HDBSCAN), všetky dokumenty  |    18174 |         0.608 |       0.489 | 0.185 | 0.482 |
| e5-sk-small      | HDBSCAN (eom)  | KMeans k=91, tie isté dokumenty                          |    11572 |         0.716 |       0.576 | 0.270 | 0.566 |
| e5-sk-small      | HDBSCAN (leaf) | HDBSCAN (leaf), bez šumu                                 |     6627 |         0.810 |       0.624 | 0.243 | 0.599 |
| e5-sk-small      | HDBSCAN (leaf) | KMeans k=20, tie isté dokumenty                          |     6627 |         0.600 |       0.602 | 0.467 | 0.598 |
| e5-sk-small      | HDBSCAN (leaf) | KMeans k=148 (= počet zhlukov HDBSCAN), všetky dokumenty |    18174 |         0.631 |       0.477 | 0.121 | 0.466 |
| e5-sk-small      | HDBSCAN (leaf) | KMeans k=148, tie isté dokumenty                         |     6627 |         0.755 |       0.578 | 0.199 | 0.552 |

## HDBSCAN naprieč seedmi (súhrn)

| representation   | selection   |   n_clusters_min |   n_clusters_max |   n_clusters_median |   runs_with_2_clusters |   v_measure_mean |   ami_mean |
|:-----------------|:------------|-----------------:|-----------------:|--------------------:|-----------------------:|-----------------:|-----------:|
| e5-sk-small      | eom         |               82 |               97 |              87.000 |                      0 |            0.504 |      0.496 |
| e5-sk-small      | leaf        |              139 |              149 |             143.000 |                      0 |            0.333 |      0.311 |

## HDBSCAN naprieč seedmi (detail)

| representation   | selection   |   seed | fit_on            |   n_clusters |   noise_share |   v_measure |   ami |
|:-----------------|:------------|-------:|:------------------|-------------:|--------------:|------------:|------:|
| e5-sk-small      | eom         |     42 | všetky dáta       |           91 |         0.363 |       0.504 | 0.495 |
| e5-sk-small      | leaf        |     42 | všetky dáta       |          148 |         0.635 |       0.331 | 0.308 |
| e5-sk-small      | eom         |      0 | všetky dáta       |           97 |         0.390 |       0.477 | 0.466 |
| e5-sk-small      | leaf        |      0 | všetky dáta       |          140 |         0.627 |       0.339 | 0.317 |
| e5-sk-small      | eom         |      1 | všetky dáta       |           95 |         0.381 |       0.495 | 0.485 |
| e5-sk-small      | leaf        |      1 | všetky dáta       |          149 |         0.640 |       0.329 | 0.306 |
| e5-sk-small      | eom         |      2 | všetky dáta       |           89 |         0.370 |       0.503 | 0.494 |
| e5-sk-small      | leaf        |      2 | všetky dáta       |          141 |         0.637 |       0.331 | 0.310 |
| e5-sk-small      | eom         |      3 | všetky dáta       |           86 |         0.321 |       0.504 | 0.495 |
| e5-sk-small      | leaf        |      3 | všetky dáta       |          141 |         0.646 |       0.327 | 0.305 |
| e5-sk-small      | eom         |      4 | všetky dáta       |           82 |         0.315 |       0.528 | 0.520 |
| e5-sk-small      | leaf        |      4 | všetky dáta       |          145 |         0.608 |       0.344 | 0.323 |
| e5-sk-small      | eom         |      5 | všetky dáta       |           82 |         0.307 |       0.520 | 0.513 |
| e5-sk-small      | leaf        |      5 | všetky dáta       |          145 |         0.647 |       0.329 | 0.306 |
| e5-sk-small      | eom         |      6 | všetky dáta       |           89 |         0.333 |       0.502 | 0.493 |
| e5-sk-small      | leaf        |      6 | všetky dáta       |          143 |         0.628 |       0.334 | 0.313 |
| e5-sk-small      | eom         |      7 | všetky dáta       |           86 |         0.319 |       0.512 | 0.503 |
| e5-sk-small      | leaf        |      7 | všetky dáta       |          147 |         0.639 |       0.334 | 0.312 |
| e5-sk-small      | eom         |      8 | všetky dáta       |           87 |         0.330 |       0.506 | 0.497 |
| e5-sk-small      | leaf        |      8 | všetky dáta       |          139 |         0.620 |       0.343 | 0.323 |
| e5-sk-small      | eom         |      9 | všetky dáta       |           85 |         0.335 |       0.498 | 0.490 |
| e5-sk-small      | leaf        |      9 | všetky dáta       |          142 |         0.646 |       0.324 | 0.302 |
| e5-sk-small      | eom         |     42 | holdout: 80 % dát |           70 |         0.302 |       0.512 | 0.503 |
| e5-sk-small      | leaf        |     42 | holdout: 80 % dát |          122 |         0.624 |       0.343 | 0.320 |

## Silhouette TF-IDF, k = 2..60

Maximum: k = 58, silhouette = 0.139

|      k |   silhouette |
|-------:|-------------:|
|  2.000 |        0.055 |
|  3.000 |        0.052 |
|  4.000 |        0.052 |
|  5.000 |        0.052 |
|  6.000 |        0.055 |
|  7.000 |        0.059 |
|  8.000 |        0.061 |
|  9.000 |        0.066 |
| 10.000 |        0.070 |
| 11.000 |        0.073 |
| 12.000 |        0.074 |
| 13.000 |        0.081 |
| 14.000 |        0.084 |
| 15.000 |        0.083 |
| 16.000 |        0.087 |
| 17.000 |        0.091 |
| 18.000 |        0.094 |
| 19.000 |        0.098 |
| 20.000 |        0.095 |
| 21.000 |        0.101 |
| 22.000 |        0.094 |
| 23.000 |        0.100 |
| 24.000 |        0.099 |
| 25.000 |        0.099 |
| 26.000 |        0.101 |
| 27.000 |        0.105 |
| 28.000 |        0.108 |
| 29.000 |        0.103 |
| 30.000 |        0.105 |
| 31.000 |        0.108 |
| 32.000 |        0.111 |
| 33.000 |        0.117 |
| 34.000 |        0.113 |
| 35.000 |        0.114 |
| 36.000 |        0.123 |
| 37.000 |        0.121 |
| 38.000 |        0.119 |
| 39.000 |        0.120 |
| 40.000 |        0.120 |
| 41.000 |        0.120 |
| 42.000 |        0.125 |
| 43.000 |        0.128 |
| 44.000 |        0.129 |
| 45.000 |        0.129 |
| 46.000 |        0.126 |
| 47.000 |        0.131 |
| 48.000 |        0.130 |
| 49.000 |        0.132 |
| 50.000 |        0.126 |
| 51.000 |        0.128 |
| 52.000 |        0.130 |
| 53.000 |        0.129 |
| 54.000 |        0.133 |
| 55.000 |        0.134 |
| 56.000 |        0.134 |
| 57.000 |        0.136 |
| 58.000 |        0.139 |
| 59.000 |        0.134 |
| 60.000 |        0.136 |
