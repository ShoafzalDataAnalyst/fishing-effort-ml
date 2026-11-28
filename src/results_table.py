"""Print the results tables (markdown) from reports/cv_results.json and reports/test_results.json.
Copy the output into the README and the report so every number comes straight from the notebooks.
    python src/results_table.py
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "reports"
cv = json.load(open(R / "cv_results.json"))
te = json.load(open(R / "test_results.json"))

print("### Test results (held-out geographic blocks, used once)\n")
print("| Task | Model | Metric | Value |\n|---|---|---|---|")
for name, m in te["A"].items():
    print(f"| Occurrence | {name} | ROC-AUC / PR-AUC | {m['roc_auc']:.3f} / {m['pr_auc']:.3f} |")
    print(f"| Occurrence | {name} | F1 at 0.5 / F1 at tuned threshold | {m['f1_default']:.3f} / {m['f1_tuned']:.3f} |")
for name, m in te["B"].items():
    print(f"| Hours | {name} | RMSE / MAE / R-squared | {m['rmse']:.3f} / {m['mae']:.3f} / {m['r2']:.3f} |")
c = te["C"]
print(f"| Gear (16 classes) | Hist gradient boosting | macro-F1 (95% CI) / accuracy | "
      f"{c['macro_f1']:.3f} ({c['macro_f1_ci'][0]:.3f} to {c['macro_f1_ci'][1]:.3f}) / {c['accuracy']:.3f} |")

print("\n### Cross-validation on training blocks (occurrence, set A)\n")
print("| Model | ROC-AUC | PR-AUC | F1 at 0.5 |\n|---|---|---|---|")
for name, m in cv["A_baseline_cv"].items():
    print(f"| {name} | {m['roc_auc']:.3f} | {m['pr_auc']:.3f} | {m['f1']:.3f} |")
print("\n### Cross-validation on training blocks (hours, set A)\n")
print("| Model | RMSE | MAE | R-squared |\n|---|---|---|---|")
for name, m in cv["B_baseline_cv"].items():
    print(f"| {name} | {m['rmse']:.3f} | {m['mae']:.3f} | {m['r2']:.3f} |")
