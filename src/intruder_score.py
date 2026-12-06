"""Vyhodnotenie testu vniknutého slova (VO3): uv run python -m src.intruder_score --dataset sme

Každý hodnotiteľ dostane kópiu hárkov outputs/<dataset>/intruder/<metóda>_hodnotitel.csv a do stĺpca
rater_answer vpíše slovo, ktoré podľa neho do zhluku nepatrí. Vyplnené hárky uložte ako
outputs/<dataset>/intruder/answers/<hodnotiteľ>/<metóda>_hodnotitel.csv.

Výstup: presnosť (model precision, Chang et al., 2009) pre každú metódu a hodnotiteľa,
priemer cez hodnotiteľov a zhoda hodnotiteľov (podiel zhlukov, kde všetci odpovedali rovnako).

Automatizovaný hodnotiteľ (LLM) má odpovede oddelene v outputs/<dataset>/intruder/answers_llm/<model>/
a vyhodnocuje sa zvlášť: --answers answers_llm (Stammbach et al., 2023). Nenahrádza ľudské hodnotenie.
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.config import load_config


def score(dataset: str, answers_dir: str = "answers") -> pd.DataFrame:
    cfg = load_config()
    base = cfg["paths"]["outputs"] / dataset / "intruder"
    raters = sorted(p for p in (base / answers_dir).glob("*") if p.is_dir())
    if not raters:
        raise SystemExit(f"Žiadne vyplnené hárky v {base / answers_dir}/<hodnotiteľ>/")
    rows, answers = [], {}
    for key_path in sorted(base.glob("*_kluc.csv")):
        method = key_path.name.removesuffix("_kluc.csv")
        key = pd.read_csv(key_path).set_index("cluster")["intruder"]
        for r in raters:
            f = r / f"{method}_hodnotitel.csv"
            if not f.exists():
                continue
            raw = pd.read_csv(f, dtype={"rater_answer": str}).set_index("cluster")["rater_answer"]
            a = raw.reindex(key.index).fillna("").str.strip().str.lower()
            answers.setdefault(method, {})[r.name] = a
            rows.append({"method": method, "rater": r.name, "n_clusters": len(key),
                         "answered": int((a != "").sum()),
                         "precision": float((a == key.str.lower()).mean())})
    res = pd.DataFrame(rows)
    summary = res.groupby("method").agg(raters=("rater", "nunique"), precision_mean=("precision", "mean"),
                                        precision_std=("precision", "std")).reset_index()
    summary["agreement"] = summary["method"].map(
        lambda m: float(pd.DataFrame(answers[m]).nunique(axis=1).eq(1).mean()) if len(answers[m]) > 1 else None)
    suffix = "" if answers_dir == "answers" else f"_{answers_dir}"
    res.to_csv(base / f"scores_per_rater{suffix}.csv", index=False)
    summary.to_csv(base / f"scores{suffix}.csv", index=False)
    return summary.sort_values("precision_mean", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["sme", "20ng"])
    ap.add_argument("--answers", default="answers", help="priečinok s odpoveďami (answers alebo answers_llm)")
    args = ap.parse_args()
    print(score(args.dataset, args.answers).to_string(index=False))


if __name__ == "__main__":
    main()
