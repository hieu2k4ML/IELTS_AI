"""
Overall-band models trained on the Kaggle (S-GRADES) essays instead of Writing9.

    python -m writing.baseline.run_kaggle

Protocol: 30% of the essays (whole prompt groups) are held out. Models are compared by grouped
cross-validation on the other 70%; the winner is the one with the best CV QWK. The held-out part
is scored once, for every model, and plays no role in the choice.

Formatting is normalised first. In this dataset most band 8-9 essays come from a source that lost
its line breaks, so paragraph counts and missing spaces reveal the band without any reading.

Writes results/writing_task2/KAGGLE.md and kaggle_metrics.json. Not used by the API.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from evaluation.metrics import round_half_array
from evaluation.predictions import load_split
from evaluation.run_eval import RESULTS_DIR, _table, bootstrap_ci, errors_by_band, score
from writing.baseline.models import INPUT_COLUMNS, SurfaceFeatures, build_baselines
from writing.inference.task2_scorer import load_model

SEED = 42
TEST_FRACTION = 0.30
LEAKY = "surface lgbm, original formatting (inflated)"
TRANSFER_MODELS = ("tfidf", "lgbm", "t5")  # Writing9-trained models reused as input features
TRANSFER_COLUMNS = [f"w9_{m}" for m in TRANSFER_MODELS]


def predict_in_batches(model, X: pd.DataFrame, size: int = 8):
    for start in range(0, len(X), size):
        yield model.predict(X.iloc[start:start + size])


def normalise_format(text: str) -> str:
    """Remove layout traces of the source: line breaks, spacing around punctuation, quote style."""
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,.;:!?])(?=[A-Za-z])", r"\1 ", text)
    return re.sub(r"\s+", " ", text).strip()


class SurfaceAndTransfer(SurfaceFeatures):
    """Surface features plus the overall band predicted by the Writing9-trained baselines."""

    def __init__(self, columns: list[str] = TRANSFER_COLUMNS) -> None:
        self.columns = columns

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return np.hstack([super().transform(X).to_numpy(float),
                          X[self.columns].to_numpy(float)])


def build_models() -> dict:
    base = build_baselines(SEED)
    ridge = RidgeCV(np.logspace(-1, 4, 16))
    lgbm = LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=20,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                         random_state=SEED, n_jobs=2, verbose=-1)
    return {
        "mean": base["mean"],
        "length": base["length"],
        "tfidf": base["tfidf"],
        "surface ridge": make_pipeline(SurfaceFeatures(), StandardScaler(), ridge),
        "surface lgbm": make_pipeline(SurfaceFeatures(), lgbm),
        "Writing9 transfer only": make_pipeline(
            FunctionTransformer(lambda X: X[TRANSFER_COLUMNS]), StandardScaler(), clone(ridge)),
        "surface + tfidf/lgbm transfer lgbm": make_pipeline(
            SurfaceAndTransfer(TRANSFER_COLUMNS[:2]), clone(lgbm)),
        "surface + transfer ridge": make_pipeline(
            SurfaceAndTransfer(), StandardScaler(), clone(ridge)),
        "surface + transfer lgbm": make_pipeline(SurfaceAndTransfer(), clone(lgbm)),
    }


def _bands(raw: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"overall": round_half_array(raw)})


def main() -> None:
    df = load_split("external")
    df["original_essay"] = df.essay
    df["essay"] = df.essay.map(normalise_format)
    for m, column in zip(TRANSFER_MODELS, TRANSFER_COLUMNS):
        df[column] = np.concatenate([
            part.mean(axis=1) for part in predict_in_batches(load_model(m), df[INPUT_COLUMNS])])
    splitter = GroupShuffleSplit(1, test_size=TEST_FRACTION, random_state=SEED)
    dev_idx, test_idx = next(splitter.split(df, groups=df.group))
    dev, test = (df.iloc[i].reset_index(drop=True) for i in (dev_idx, test_idx))

    rows = []
    models = build_models()
    runs = [(name, model, dev, test) for name, model in models.items()]
    runs.append((LEAKY, clone(models["surface lgbm"]),
                 *(part.assign(essay=part.original_essay) for part in (dev, test))))
    for name, model, dev, test in runs:
        oof = cross_val_predict(model, dev, dev.overall, groups=dev.group, cv=GroupKFold(5))
        pred = _bands(model.fit(dev, dev.overall).predict(test))
        rows.append({
            "model": name,
            "cv": score(dev, _bands(oof), ["overall"])["overall"],
            "test": score(test, pred, ["overall"])["overall"],
            "ci": bootstrap_ci(test, pred),
            "errors_by_band": errors_by_band(test.overall, pred.overall),
        })
        print(f"{name:50} cv {rows[-1]['cv']['qwk']:.3f}  test {rows[-1]['test']['qwk']:.3f}",
              flush=True)
    best = max((r for r in rows if r["model"] != LEAKY), key=lambda r: r["cv"]["qwk"])
    result = {"n_dev": len(dev), "n_test": len(test), "dev_groups": int(dev.group.nunique()),
              "test_groups": int(test.group.nunique()), "selected": best["model"], "models": rows}
    (RESULTS_DIR / "kaggle_metrics.json").write_text(json.dumps(result, indent=2, default=float))

    comparison = [[
        f"**{r['model']}** (selected)" if r is best else r["model"], f"{r['cv']['qwk']:.3f}",
        f"{r['test']['qwk']:.3f} [{r['ci']['qwk'][0]:.3f}, {r['ci']['qwk'][1]:.3f}]",
        f"{r['test']['mae']:.3f} [{r['ci']['mae'][0]:.3f}, {r['ci']['mae'][1]:.3f}]",
        f"{r['test']['acc_05']:.1%}", f"{r['test']['acc_10']:.1%}"] for r in rows]
    bands = [[b["band"], str(b["n"]), f"{b['bias']:+.2f}", f"{b['mae']:.2f}", f"{b['acc_05']:.0%}"]
             for b in best["errors_by_band"]]
    (RESULTS_DIR / "KAGGLE.md").write_text(f"""# Overall band trained on the Kaggle essays

Generated by `python -m writing.baseline.run_kaggle`. Do not edit by hand.

{len(dev)} essays for training and cross-validation, {len(test)} held out; the two share no prompt.
The labels are overall bands only, and who assigned them is undocumented. These numbers are not
comparable with RESULTS.md, which uses different essays and labels.

{_table(["Model", "CV QWK", "Test QWK", "Test MAE", "±0.5", "±1.0"], comparison)}

Brackets are 95% intervals from resampling prompts. The model is selected on CV QWK only.
"Transfer" means the predictions of the Writing9-trained tfidf, lgbm
and t5 models are used as input features.

**The "original formatting" row is not a valid result.** Most band 8-9 essays here come from a source
that lost its line breaks (about 2 paragraphs instead of 4, no space after full stops), so a model can
spot them from layout alone. All other rows use text with the layout normalised. Less visible source
differences may remain. This problem was found after a first run had already scored the held-out set.

The choice to try this dataset was made after seeing cross-validation scores on all of it, so the
held-out estimate may be slightly optimistic.

## Errors of the selected model by labelled band (test)

{_table(["Labelled band", "n", "Bias", "MAE", "±0.5"], bands)}
""", encoding="utf-8")


if __name__ == "__main__":
    main()
