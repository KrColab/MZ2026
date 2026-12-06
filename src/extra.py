"""Doplnkové analýzy k hlavnému behu: uv run python -m src.extra --dataset sme

Predpokladá, že už prebehol `src.run` (číta k zo `outputs/<dataset>/metrics.csv`) a používa
rovnaké funkcie, seed aj cache, takže zhluky sú identické s hlavným behom.

1. AMI (Adjusted Mutual Information) a NPMI koherencia popisov pre všetky varianty.
   V-measure ani homogenita nie sú korigované na náhodu a rastú s počtom zhlukov, AMI áno.
2. Férové porovnanie s HDBSCAN: KMeans s rovnakým počtom zhlukov ako HDBSCAN a KMeans (k známe)
   hodnotený iba na dokumentoch, ktoré HDBSCAN nezaradil do šumu.
3. HDBSCAN naprieč seedmi (42 + 0..9) vrátane počtu zhlukov a modelu z holdoutu (80 %).
4. Silhouette pre TF-IDF na širšom rozsahu k (hlavný beh má maximum na hranici k = 30).
"""
from __future__ import annotations

import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.model_selection import train_test_split

from src import cluster, describe, embed, evaluate, preprocess
from src.config import load_config
from src.data import load_dataset
from src.run import fit_method


def ami(y_true, y_pred) -> float:
    return float(adjusted_mutual_info_score(y_true, y_pred))


def npmi_coherence(top_words: dict[int, list[str]], tfidf_texts: list[str]) -> dict[int, float]:
    """NPMI (Bouma, 2009; Röder et al., 2015) nad výskytmi termov v dokumentoch korpusu.
    Term môže byť unigram alebo bigram (rovnako ako v c-TF-IDF). Pár, ktorý sa nikdy nevyskytne spolu, má −1."""
    docs = []
    for t in tfidf_texts:
        toks = t.split()
        docs.append(set(toks) | {f"{a} {b}" for a, b in zip(toks, toks[1:])})
    n = len(docs)
    vocab = {w for ws in top_words.values() for w in ws}
    occ = {w: np.fromiter((w in d for d in docs), dtype=bool, count=n) for w in vocab}
    out = {}
    for c, ws in top_words.items():
        vals = []
        for a, b in combinations(ws, 2):
            pa, pb = occ[a].mean(), occ[b].mean()
            pab = (occ[a] & occ[b]).mean()
            if pab == 0 or pa == 0 or pb == 0:
                vals.append(-1.0)
            elif pab == 1:
                vals.append(1.0)
            else:
                vals.append(float(np.log(pab / (pa * pb)) / -np.log(pab)))
        out[c] = float(np.mean(vals)) if vals else np.nan
    return out


def variants_from_metrics(metrics: pd.DataFrame) -> list[tuple[str, str, int | None, dict, str]]:
    """(reprezentácia, druh, k, overrides, názov) presne podľa hlavného behu."""
    out = []
    for r in metrics.itertuples():
        if r.algorithm == "kmeans":
            out.append((r.representation, "kmeans", int(r.k), {}, r.method))
        else:
            method = "leaf" if "leaf" in r.method else "eom"
            out.append((r.representation, "hdbscan", None, {"cluster_selection_method": method}, r.method))
    return out


def run(dataset: str, cfg: dict) -> None:
    seed = cfg["seed"]
    out = cfg["paths"]["outputs"] / dataset
    ex = out / "extra"
    ex.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(out / "metrics.csv")

    df, _ = preprocess.clean_common(load_dataset(dataset, cfg), cfg)
    lang = cfg["datasets"][dataset]["language"]
    texts, y = df["text"].tolist(), df["label"].to_numpy()
    tfidf_texts = preprocess.for_tfidf(texts, lang, cfg)
    emb_texts = preprocess.for_embedding(texts, cfg)
    k_true = len(set(y))

    reps = {"tfidf": embed.tfidf_lsa(tfidf_texts, cfg, seed)[3]}
    for rep in metrics["representation"].unique():
        if rep != "tfidf":
            reps[rep] = embed.embed(emb_texts, rep, cfg)[0]

    # 1. AMI + NPMI pre všetky varianty hlavného behu
    rows, labels_of = [], {}
    for rep, kind, k, ov, name in variants_from_metrics(metrics):
        print(f"→ {name}", flush=True)
        labels, _, _ = fit_method(kind, reps[rep], cfg, seed, k, **ov)
        labels_of[name] = labels
        noise = labels == -1
        words = describe.ctfidf(tfidf_texts, labels, cfg["describe"]["top_n_words"])
        coh = npmi_coherence(words, tfidf_texts)
        ref = metrics.loc[metrics["method"] == name].iloc[0]
        row = {"method": name, "n_clusters": int(len(set(labels[~noise]))),
               "v_measure": evaluate.external(y, labels)["v_measure"],
               "v_measure_main_run": float(ref["v_measure"]),
               "ami": ami(y, labels),
               "npmi_mean": float(np.nanmean(list(coh.values()))),
               "npmi_median": float(np.nanmedian(list(coh.values())))}
        if noise.any():
            row["ami_no_noise"] = ami(y[~noise], labels[~noise])
        rows.append(row)
    t1 = pd.DataFrame(rows)
    t1.to_csv(ex / "ami_npmi.csv", index=False)
    if not np.allclose(t1["v_measure"], t1["v_measure_main_run"], atol=1e-6):
        print("POZOR: zhluky sa nezhodujú s hlavným behom (iné verzie knižníc alebo cache).", flush=True)

    # 2. Férové porovnanie KMeans vs. HDBSCAN
    rows = []
    for rep in [r for r in reps if r != "tfidf"]:
        km_true = labels_of[f"{rep} + KMeans (k={k_true}, známe)"]
        for method in ["eom", "leaf"]:
            hname = f"{rep} + UMAP + HDBSCAN ({method})"
            if hname not in labels_of:
                continue
            h = labels_of[hname]
            keep = h != -1
            n_h = int(len(set(h[keep])))
            km_n = cluster.fit_kmeans(reps[rep], n_h, cfg, seed).labels_
            for label, lab, mask in [
                (f"HDBSCAN ({method}), bez šumu", h, keep),
                (f"KMeans k={k_true}, tie isté dokumenty", km_true, keep),
                (f"KMeans k={n_h} (= počet zhlukov HDBSCAN), všetky dokumenty", km_n, np.ones_like(keep)),
                (f"KMeans k={n_h}, tie isté dokumenty", km_n, keep),
            ]:
                e = evaluate.external(y[mask], lab[mask])
                rows.append({"representation": rep, "vs": f"HDBSCAN ({method})", "variant": label,
                             "n_docs": int(mask.sum()), "homogeneity": e["homogeneity"],
                             "v_measure": e["v_measure"], "ari": e["ari"], "ami": ami(y[mask], lab[mask])})
    pd.DataFrame(rows).to_csv(ex / "fair_comparison.csv", index=False)

    # 3. HDBSCAN naprieč seedmi + holdout model
    rows = []
    seeds = [seed] + [s for s in cfg["evaluation"]["seeds"] if s != seed]
    idx = np.arange(len(y))
    tr, _ = train_test_split(idx, test_size=cfg["evaluation"]["holdout"], random_state=seed, stratify=y)
    for rep in [r for r in reps if r != "tfidf"]:
        X = reps[rep]
        for s in seeds:
            U = cluster.fit_umap(X, cfg, s).embedding_
            for method in ["eom", "leaf"]:
                h_cfg = {**cfg, "hdbscan": {**cfg["hdbscan"], "cluster_selection_method": method}}
                lab = cluster.fit_hdbscan(U, h_cfg).labels_
                keep = lab != -1
                rows.append({"representation": rep, "selection": method, "seed": s, "fit_on": "všetky dáta",
                             "n_clusters": int(len(set(lab[keep]))), "noise_share": float((~keep).mean()),
                             "v_measure": evaluate.external(y, lab)["v_measure"], "ami": ami(y, lab)})
        U = cluster.fit_umap(X[tr], cfg, seed).embedding_
        for method in ["eom", "leaf"]:
            h_cfg = {**cfg, "hdbscan": {**cfg["hdbscan"], "cluster_selection_method": method}}
            lab = cluster.fit_hdbscan(U, h_cfg).labels_
            keep = lab != -1
            rows.append({"representation": rep, "selection": method, "seed": seed, "fit_on": "holdout: 80 % dát",
                         "n_clusters": int(len(set(lab[keep]))), "noise_share": float((~keep).mean()),
                         "v_measure": evaluate.external(y[tr], lab)["v_measure"], "ami": ami(y[tr], lab)})
    pd.DataFrame(rows).to_csv(ex / "hdbscan_seeds.csv", index=False)

    # 4. Silhouette TF-IDF na širšom rozsahu k
    k_wide = {**cfg, "kmeans": {**cfg["kmeans"], "k_max": 60}}
    curve = pd.DataFrame(cluster.silhouette_curve(reps["tfidf"], k_wide, seed))
    curve.to_csv(ex / "silhouette_tfidf_k2_60.csv", index=False)

    write_tables(ex)


def write_tables(ex) -> None:
    f = lambda d: d.to_markdown(index=False, floatfmt=".3f")
    t1 = pd.read_csv(ex / "ami_npmi.csv").drop(columns=["v_measure_main_run"])
    fair = pd.read_csv(ex / "fair_comparison.csv")
    seeds = pd.read_csv(ex / "hdbscan_seeds.csv")
    summ = (seeds[seeds["fit_on"] == "všetky dáta"]
            .groupby(["representation", "selection"])
            .agg(n_clusters_min=("n_clusters", "min"), n_clusters_max=("n_clusters", "max"),
                 n_clusters_median=("n_clusters", "median"),
                 runs_with_2_clusters=("n_clusters", lambda v: int((v <= 2).sum())),
                 v_measure_mean=("v_measure", "mean"), ami_mean=("ami", "mean")).reset_index())
    curve = pd.read_csv(ex / "silhouette_tfidf_k2_60.csv")
    best = curve.loc[curve["silhouette"].idxmax()]
    L = ["# Doplnkové analýzy", "", "## AMI a NPMI koherencia", "", f(t1), "",
         "## Férové porovnanie KMeans vs. HDBSCAN", "", f(fair), "",
         "## HDBSCAN naprieč seedmi (súhrn)", "", f(summ), "", "## HDBSCAN naprieč seedmi (detail)", "", f(seeds), "",
         "## Silhouette TF-IDF, k = 2..60", "",
         f"Maximum: k = {int(best['k'])}, silhouette = {best['silhouette']:.3f}", "", f(curve), ""]
    (ex / "extra_tables.md").write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["sme", "20ng"])
    args = ap.parse_args()
    run(args.dataset, load_config())


if __name__ == "__main__":
    main()
