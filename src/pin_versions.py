"""Write requirements.txt with the exact versions installed in the current environment.

Run it in the same environment that ran the notebooks (the one where the models were saved):
    python src/pin_versions.py
Exact versions matter: scikit-learn can refuse to load a model saved by a different version.
"""
from importlib.metadata import version
from pathlib import Path

PACKAGES = ["pandas", "numpy", "scipy", "scikit-learn", "matplotlib", "seaborn",
            "plotly", "pyarrow", "joblib", "streamlit", "jupyter", "nbformat", "nbconvert"]

lines = []
for name in PACKAGES:
    try:
        lines.append(f"{name}=={version(name)}")
    except Exception:
        print(f"skipped {name}: not installed")      # e.g. nbformat on a minimal install
out = Path(__file__).resolve().parents[1] / "requirements.txt"
out.write_text("\n".join(lines) + "\n")
print(f"wrote {out}\n" + "\n".join(lines))
