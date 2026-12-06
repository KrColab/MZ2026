# Doplnkové analýzy

## AMI a NPMI koherencia

| method                                        |   n_clusters |   v_measure |   ami |   npmi_mean |   npmi_median |   ami_no_noise |
|:----------------------------------------------|-------------:|------------:|------:|------------:|--------------:|---------------:|
| tfidf + KMeans (k=12, známe)                  |           12 |       0.157 | 0.153 |      -0.078 |        -0.038 |        nan     |
| tfidf + KMeans (k=30, silhouette)             |           30 |       0.164 | 0.156 |      -0.070 |        -0.066 |        nan     |
| e5-sk-small + KMeans (k=12, známe)            |           12 |       0.350 | 0.347 |       0.060 |         0.056 |        nan     |
| e5-sk-small + KMeans (k=3, silhouette)        |            3 |       0.313 | 0.312 |       0.015 |        -0.005 |        nan     |
| e5-sk-small + UMAP + HDBSCAN (eom)            |           56 |       0.363 | 0.351 |       0.051 |         0.079 |          0.472 |
| e5-sk-small + UMAP + HDBSCAN (leaf)           |           70 |       0.294 | 0.276 |       0.041 |         0.052 |          0.447 |
| me5-large-instruct + KMeans (k=12, známe)     |           12 |       0.426 | 0.423 |      -0.002 |         0.048 |        nan     |
| me5-large-instruct + KMeans (k=2, silhouette) |            2 |       0.313 | 0.313 |       0.037 |         0.037 |        nan     |
| me5-large-instruct + UMAP + HDBSCAN (eom)     |          109 |       0.317 | 0.296 |      -0.038 |        -0.052 |          0.366 |
| me5-large-instruct + UMAP + HDBSCAN (leaf)    |          118 |       0.311 | 0.289 |      -0.046 |        -0.054 |          0.366 |

## Férové porovnanie KMeans vs. HDBSCAN

| representation     | vs             | variant                                                  |   n_docs |   homogeneity |   v_measure |   ari |   ami |
|:-------------------|:---------------|:---------------------------------------------------------|---------:|--------------:|------------:|------:|------:|
| e5-sk-small        | HDBSCAN (eom)  | HDBSCAN (eom), bez šumu                                  |     4152 |         0.701 |       0.487 | 0.278 | 0.472 |
| e5-sk-small        | HDBSCAN (eom)  | KMeans k=12, tie isté dokumenty                          |     4152 |         0.500 |       0.436 | 0.335 | 0.432 |
| e5-sk-small        | HDBSCAN (eom)  | KMeans k=56 (= počet zhlukov HDBSCAN), všetky dokumenty  |     7233 |         0.532 |       0.330 | 0.058 | 0.319 |
| e5-sk-small        | HDBSCAN (eom)  | KMeans k=56, tie isté dokumenty                          |     4152 |         0.658 |       0.422 | 0.097 | 0.406 |
| e5-sk-small        | HDBSCAN (leaf) | HDBSCAN (leaf), bez šumu                                 |     3300 |         0.754 |       0.469 | 0.093 | 0.447 |
| e5-sk-small        | HDBSCAN (leaf) | KMeans k=12, tie isté dokumenty                          |     3300 |         0.500 |       0.427 | 0.279 | 0.421 |
| e5-sk-small        | HDBSCAN (leaf) | KMeans k=70 (= počet zhlukov HDBSCAN), všetky dokumenty  |     7233 |         0.554 |       0.330 | 0.047 | 0.317 |
| e5-sk-small        | HDBSCAN (leaf) | KMeans k=70, tie isté dokumenty                          |     3300 |         0.694 |       0.424 | 0.078 | 0.401 |
| me5-large-instruct | HDBSCAN (eom)  | HDBSCAN (eom), bez šumu                                  |     5264 |         0.684 |       0.388 | 0.050 | 0.366 |
| me5-large-instruct | HDBSCAN (eom)  | KMeans k=12, tie isté dokumenty                          |     5264 |         0.527 |       0.447 | 0.271 | 0.444 |
| me5-large-instruct | HDBSCAN (eom)  | KMeans k=109 (= počet zhlukov HDBSCAN), všetky dokumenty |     7233 |         0.643 |       0.359 | 0.045 | 0.342 |
| me5-large-instruct | HDBSCAN (eom)  | KMeans k=109, tie isté dokumenty                         |     5264 |         0.687 |       0.387 | 0.050 | 0.364 |
| me5-large-instruct | HDBSCAN (leaf) | HDBSCAN (leaf), bez šumu                                 |     4979 |         0.699 |       0.392 | 0.048 | 0.366 |
| me5-large-instruct | HDBSCAN (leaf) | KMeans k=12, tie isté dokumenty                          |     4979 |         0.527 |       0.447 | 0.267 | 0.444 |
| me5-large-instruct | HDBSCAN (leaf) | KMeans k=118 (= počet zhlukov HDBSCAN), všetky dokumenty |     7233 |         0.650 |       0.358 | 0.041 | 0.340 |
| me5-large-instruct | HDBSCAN (leaf) | KMeans k=118, tie isté dokumenty                         |     4979 |         0.704 |       0.392 | 0.047 | 0.367 |

## HDBSCAN naprieč seedmi (súhrn)

| representation     | selection   |   n_clusters_min |   n_clusters_max |   n_clusters_median |   runs_with_2_clusters |   v_measure_mean |   ami_mean |
|:-------------------|:------------|-----------------:|-----------------:|--------------------:|-----------------------:|-----------------:|-----------:|
| e5-sk-small        | eom         |                2 |               56 |               2.000 |                     10 |            0.300 |      0.299 |
| e5-sk-small        | leaf        |               67 |               76 |              71.000 |                      0 |            0.288 |      0.270 |
| me5-large-instruct | eom         |              104 |              109 |             107.000 |                      0 |            0.320 |      0.300 |
| me5-large-instruct | leaf        |              116 |              124 |             119.000 |                      0 |            0.312 |      0.290 |

## HDBSCAN naprieč seedmi (detail)

| representation     | selection   |   seed | fit_on            |   n_clusters |   noise_share |   v_measure |   ami |
|:-------------------|:------------|-------:|:------------------|-------------:|--------------:|------------:|------:|
| e5-sk-small        | eom         |     42 | všetky dáta       |           56 |         0.426 |       0.363 | 0.351 |
| e5-sk-small        | leaf        |     42 | všetky dáta       |           70 |         0.544 |       0.294 | 0.276 |
| e5-sk-small        | eom         |      0 | všetky dáta       |            2 |         0.000 |       0.296 | 0.295 |
| e5-sk-small        | leaf        |      0 | všetky dáta       |           76 |         0.584 |       0.280 | 0.261 |
| e5-sk-small        | eom         |      1 | všetky dáta       |            2 |         0.000 |       0.296 | 0.295 |
| e5-sk-small        | leaf        |      1 | všetky dáta       |           73 |         0.561 |       0.278 | 0.259 |
| e5-sk-small        | eom         |      2 | všetky dáta       |            2 |         0.000 |       0.294 | 0.293 |
| e5-sk-small        | leaf        |      2 | všetky dáta       |           70 |         0.540 |       0.294 | 0.277 |
| e5-sk-small        | eom         |      3 | všetky dáta       |            2 |         0.000 |       0.293 | 0.293 |
| e5-sk-small        | leaf        |      3 | všetky dáta       |           75 |         0.551 |       0.291 | 0.272 |
| e5-sk-small        | eom         |      4 | všetky dáta       |            2 |         0.000 |       0.292 | 0.292 |
| e5-sk-small        | leaf        |      4 | všetky dáta       |           73 |         0.540 |       0.299 | 0.281 |
| e5-sk-small        | eom         |      5 | všetky dáta       |            2 |         0.000 |       0.294 | 0.294 |
| e5-sk-small        | leaf        |      5 | všetky dáta       |           71 |         0.545 |       0.283 | 0.265 |
| e5-sk-small        | eom         |      6 | všetky dáta       |            2 |         0.000 |       0.290 | 0.290 |
| e5-sk-small        | leaf        |      6 | všetky dáta       |           71 |         0.567 |       0.285 | 0.267 |
| e5-sk-small        | eom         |      7 | všetky dáta       |            2 |         0.000 |       0.295 | 0.295 |
| e5-sk-small        | leaf        |      7 | všetky dáta       |           67 |         0.552 |       0.284 | 0.267 |
| e5-sk-small        | eom         |      8 | všetky dáta       |            2 |         0.000 |       0.296 | 0.295 |
| e5-sk-small        | leaf        |      8 | všetky dáta       |           73 |         0.548 |       0.289 | 0.271 |
| e5-sk-small        | eom         |      9 | všetky dáta       |            2 |         0.000 |       0.293 | 0.293 |
| e5-sk-small        | leaf        |      9 | všetky dáta       |           70 |         0.564 |       0.294 | 0.276 |
| e5-sk-small        | eom         |     42 | holdout: 80 % dát |            2 |         0.000 |       0.290 | 0.290 |
| e5-sk-small        | leaf        |     42 | holdout: 80 % dát |           60 |         0.550 |       0.289 | 0.270 |
| me5-large-instruct | eom         |     42 | všetky dáta       |          109 |         0.272 |       0.317 | 0.296 |
| me5-large-instruct | leaf        |     42 | všetky dáta       |          118 |         0.312 |       0.311 | 0.289 |
| me5-large-instruct | eom         |      0 | všetky dáta       |          106 |         0.252 |       0.320 | 0.301 |
| me5-large-instruct | leaf        |      0 | všetky dáta       |          119 |         0.315 |       0.314 | 0.292 |
| me5-large-instruct | eom         |      1 | všetky dáta       |          105 |         0.243 |       0.319 | 0.299 |
| me5-large-instruct | leaf        |      1 | všetky dáta       |          118 |         0.320 |       0.311 | 0.288 |
| me5-large-instruct | eom         |      2 | všetky dáta       |          109 |         0.265 |       0.321 | 0.301 |
| me5-large-instruct | leaf        |      2 | všetky dáta       |          124 |         0.332 |       0.314 | 0.291 |
| me5-large-instruct | eom         |      3 | všetky dáta       |          109 |         0.255 |       0.323 | 0.303 |
| me5-large-instruct | leaf        |      3 | všetky dáta       |          122 |         0.321 |       0.312 | 0.289 |
| me5-large-instruct | eom         |      4 | všetky dáta       |          108 |         0.263 |       0.320 | 0.300 |
| me5-large-instruct | leaf        |      4 | všetky dáta       |          118 |         0.302 |       0.314 | 0.292 |
| me5-large-instruct | eom         |      5 | všetky dáta       |          104 |         0.250 |       0.321 | 0.302 |
| me5-large-instruct | leaf        |      5 | všetky dáta       |          119 |         0.314 |       0.313 | 0.290 |
| me5-large-instruct | eom         |      6 | všetky dáta       |          106 |         0.237 |       0.321 | 0.301 |
| me5-large-instruct | leaf        |      6 | všetky dáta       |          121 |         0.316 |       0.306 | 0.283 |
| me5-large-instruct | eom         |      7 | všetky dáta       |          107 |         0.264 |       0.317 | 0.297 |
| me5-large-instruct | leaf        |      7 | všetky dáta       |          116 |         0.303 |       0.312 | 0.290 |
| me5-large-instruct | eom         |      8 | všetky dáta       |          105 |         0.255 |       0.321 | 0.302 |
| me5-large-instruct | leaf        |      8 | všetky dáta       |          118 |         0.327 |       0.313 | 0.291 |
| me5-large-instruct | eom         |      9 | všetky dáta       |          108 |         0.255 |       0.317 | 0.297 |
| me5-large-instruct | leaf        |      9 | všetky dáta       |          120 |         0.311 |       0.314 | 0.291 |
| me5-large-instruct | eom         |     42 | holdout: 80 % dát |           94 |         0.257 |       0.347 | 0.326 |
| me5-large-instruct | leaf        |     42 | holdout: 80 % dát |          104 |         0.300 |       0.318 | 0.293 |

## Silhouette TF-IDF, k = 2..60

Maximum: k = 59, silhouette = 0.195

|      k |   silhouette |
|-------:|-------------:|
|  2.000 |        0.027 |
|  3.000 |        0.038 |
|  4.000 |        0.047 |
|  5.000 |        0.056 |
|  6.000 |        0.061 |
|  7.000 |        0.069 |
|  8.000 |        0.076 |
|  9.000 |        0.080 |
| 10.000 |        0.083 |
| 11.000 |        0.086 |
| 12.000 |        0.092 |
| 13.000 |        0.095 |
| 14.000 |        0.097 |
| 15.000 |        0.100 |
| 16.000 |        0.106 |
| 17.000 |        0.109 |
| 18.000 |        0.112 |
| 19.000 |        0.114 |
| 20.000 |        0.115 |
| 21.000 |        0.117 |
| 22.000 |        0.120 |
| 23.000 |        0.123 |
| 24.000 |        0.127 |
| 25.000 |        0.130 |
| 26.000 |        0.133 |
| 27.000 |        0.137 |
| 28.000 |        0.141 |
| 29.000 |        0.142 |
| 30.000 |        0.144 |
| 31.000 |        0.146 |
| 32.000 |        0.149 |
| 33.000 |        0.148 |
| 34.000 |        0.154 |
| 35.000 |        0.150 |
| 36.000 |        0.156 |
| 37.000 |        0.160 |
| 38.000 |        0.164 |
| 39.000 |        0.163 |
| 40.000 |        0.167 |
| 41.000 |        0.165 |
| 42.000 |        0.169 |
| 43.000 |        0.166 |
| 44.000 |        0.171 |
| 45.000 |        0.175 |
| 46.000 |        0.171 |
| 47.000 |        0.173 |
| 48.000 |        0.177 |
| 49.000 |        0.180 |
| 50.000 |        0.182 |
| 51.000 |        0.184 |
| 52.000 |        0.183 |
| 53.000 |        0.186 |
| 54.000 |        0.187 |
| 55.000 |        0.187 |
| 56.000 |        0.190 |
| 57.000 |        0.189 |
| 58.000 |        0.187 |
| 59.000 |        0.195 |
| 60.000 |        0.192 |
