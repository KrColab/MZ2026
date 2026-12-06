"""Vygeneruje notebooks/report.ipynb (iba volania funkcií a zobrazenie výsledkov)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb.cells = [
    md("# Zhlukovanie slovenských správ — report\nVýsledky vznikajú príkazom `uv run python -m src.run --dataset sme` "
       "(a `--dataset 20ng --models e5-sk-small`). Notebook načíta výstupy z `outputs/` a zobrazí ich."),
    code("import sys, json\nsys.path.insert(0, '..')\nimport pandas as pd\nfrom IPython.display import Markdown, IFrame, display\n"
         "from src.config import load_config\ncfg = load_config()\nDATASET = 'sme'\nout = cfg['paths']['outputs'] / DATASET"),
    md("## Dáta a predspracovanie (SMESum)"),
    code("info = json.loads((out / 'info.json').read_text())\ninfo['stats'], info['preprocess']"),
    md("## Metriky (SMESum)"),
    code("m = pd.read_csv(out / 'metrics.csv')\nm.set_index('method').T"),
    md("## Popis zhlukov a prehľadné tabuľky (SMESum)"),
    code("display(Markdown((out / 'report_tables.md').read_text()))"),
    md("## Grafy (SMESum)"),
    code("for f in sorted((out / 'figures').glob('*.html')):\n    print(f.name)"),
    code("IFrame('../' + str((out / 'figures' / 'mapa_me5-large-instruct_kmeans_k12.html').relative_to(out.parents[1])), width=1000, height=650)"),
    code("IFrame('../' + str((out / 'figures' / 'mapa_e5-sk-small_hdbscan_leaf.html').relative_to(out.parents[1])), width=1000, height=650)"),
    code("IFrame('../' + str((out / 'figures' / 'stabilita.html').relative_to(out.parents[1])), width=1000, height=500)"),
    md("## Citlivosť UMAP + HDBSCAN a ablácia prefixu (SMESum)"),
    code("pd.read_csv(out / 'sensitivity.csv')"),
    code("pd.read_csv(out / 'prefix_ablation.csv')"),
    md("## Doplnkové analýzy: AMI, NPMI, férové porovnanie, HDBSCAN naprieč seedmi (SMESum)"),
    code("extra = out / 'extra' / 'extra_tables.md'\n"
         "display(Markdown(extra.read_text())) if extra.exists() else print('Spustite: uv run python -m src.extra --dataset sme')"),
    md("## Kontrolný benchmark: 20 Newsgroups"),
    code("out_20ng = cfg['paths']['outputs'] / '20ng'\n"
         "if (out_20ng / 'metrics.csv').exists():\n"
         "    display(pd.read_csv(out_20ng / 'metrics.csv').set_index('method').T)\n"
         "else:\n"
         "    print('Výstupy pre 20ng zatiaľ neboli vygenerované.')"),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/report.ipynb")
