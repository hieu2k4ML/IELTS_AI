"""
Calibrate every model on the calib split and compare them on the held-out test split.

    python -m evaluation.run_eval

Protocol
    - models are fit on `train`, T5 early-stopped on `val`;
    - isotonic calibration is fit on `calib`;
    - the shipped (model, calibration) pair is chosen on `val` overall QWK, never on `test`;
    - confidence intervals resample PROMPTS, because essays on one prompt are not independent.

Writes results/writing_task2/{metrics.json,RESULTS.md,*.png} and checkpoints/writing_calibration/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation.metrics import (
    band_accuracy,
    mae,
    quadratic_weighted_kappa,
    round_half_array,
    to_integer_bands,
)
from evaluation.predictions import (
    CRITERIA,
    available_models,
    load_predictions,
    load_split,
    save_ensemble,
)
from scoring.calibration import CalibrationSuite

RESULTS_DIR = Path("results/writing_task2")
CALIBRATION_DIR = Path("checkpoints/writing_calibration")
TARGETS = (*CRITERIA, "overall")
BAND_GROUPS = [(0, 4.5, "≤ 4.5"), (5, 5.5, "5.0–5.5"), (6, 6.5, "6.0–6.5"),
               (7, 7.5, "7.0–7.5"), (8, 9, "≥ 8.0")]
N_BOOTSTRAP = 500


def finalise(raw: pd.DataFrame, suite: CalibrationSuite | None = None) -> pd.DataFrame:
    """Raw criterion scores -> (calibrated) half bands + overall, exactly as the API reports."""
    scores = {c: raw[c].to_numpy(float) for c in CRITERIA}
    if suite is not None:
        scores = suite.transform(scores, context="task2")
    out = pd.DataFrame({c: round_half_array(scores[c]) for c in CRITERIA})
    out["overall"] = round_half_array(out[list(CRITERIA)].mean(axis=1))
    return out


def qwk(true, pred) -> float:
    return quadratic_weighted_kappa(to_integer_bands(true), to_integer_bands(pred))


def score(true: pd.DataFrame, pred: pd.DataFrame, targets=TARGETS) -> dict[str, dict[str, float]]:
    return {t: {"qwk": qwk(true[t], pred[t]), "mae": mae(true[t], pred[t]),
                "acc_05": band_accuracy(true[t], pred[t], 0.5),
                "acc_10": band_accuracy(true[t], pred[t], 1.0)} for t in targets}


def bootstrap_ci(true: pd.DataFrame, pred: pd.DataFrame, seed: int = 0) -> dict[str, list[float]]:
    """95% CI of overall QWK and MAE, resampling prompt groups."""
    rng = np.random.default_rng(seed)
    rows = [np.flatnonzero(true.group.to_numpy() == g) for g in true.group.unique()]
    t, p = true.overall.to_numpy(), pred.overall.to_numpy()
    stats = []
    for _ in range(N_BOOTSTRAP):
        idx = np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])
        stats.append((qwk(t[idx], p[idx]), mae(t[idx], p[idx])))
    lo, hi = np.percentile(stats, [2.5, 97.5], axis=0)
    return {"qwk": [lo[0], hi[0]], "mae": [lo[1], hi[1]]}


def errors_by_band(true: pd.Series, pred: pd.Series) -> list[dict]:
    rows = []
    for lo, hi, label in BAND_GROUPS:
        mask = ((true >= lo) & (true <= hi)).to_numpy()
        if not mask.any():
            continue
        err = pred[mask].to_numpy() - true[mask].to_numpy()
        rows.append({"band": label, "n": int(mask.sum()), "bias": err.mean(),
                     "mae": np.abs(err).mean(), "acc_05": (np.abs(err) <= 0.5).mean(),
                     "over_by_1": (err >= 1).mean(), "under_by_1": (err <= -1).mean()})
    return rows


def plot_errors(true: pd.DataFrame, pred: pd.DataFrame, title: str, path: Path) -> None:
    """Predicted vs labelled overall band, as row-normalised percentages."""
    bands = np.arange(4, 9.5, 0.5)
    clip = lambda s: np.clip(s, 4, 9)  # noqa: E731
    table = pd.crosstab(clip(true.overall), clip(pred.overall)).reindex(
        index=bands, columns=bands, fill_value=0)
    counts = table.sum(axis=1)
    share = table.div(counts.clip(lower=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(share, cmap="Blues", vmin=0, origin="lower")
    for i in range(len(bands)):
        for j in range(len(bands)):
            v = share.iat[i, j]
            if v >= 1:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if v > share.to_numpy().max() * 0.6 else "#222")
    ax.plot([-0.5, len(bands) - 0.5], [-0.5, len(bands) - 0.5], color="#888", lw=1, ls="--")
    ax.set_xticks(range(len(bands)), [f"{b:.1f}" for b in bands])
    ax.set_yticks(range(len(bands)), [f"{b:.1f} (n={n})" for b, n in zip(bands, counts)])
    ax.set_xlabel("Predicted overall band")
    ax.set_ylabel("Labelled overall band")
    ax.set_title(title)
    fig.colorbar(im, label="% of essays with this label")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_reliability(true: pd.DataFrame, raw: pd.DataFrame, suite: CalibrationSuite,
                     path: Path) -> None:
    """Mean label per decile of continuous prediction, before and after calibration."""
    cal = suite.transform({c: raw[c].to_numpy(float) for c in CRITERIA}, context="task2")
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharey=True)
    for ax, c in zip(axes, CRITERIA):
        for name, values, colour in (("raw", raw[c].to_numpy(), "#9aa0a6"),
                                     ("calibrated", cal[c], "#1f5fbf")):
            bins = pd.qcut(values, 10, duplicates="drop")
            g = pd.DataFrame({"p": values, "t": true[c].to_numpy()}).groupby(bins, observed=True)
            ax.plot(g.p.mean(), g.t.mean(), "o-", color=colour, label=name)
        ax.plot([4, 9], [4, 9], "--", color="#888", lw=1)
        ax.set(title=c.upper(), xlabel="Mean prediction", xlim=(4, 9), ylim=(4, 9))
    axes[0].set_ylabel("Mean label")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(r) + " |" for r in lines)


def render_markdown(r: dict) -> str:
    """RESULTS.md is generated only from computed numbers; edit this function, not the file."""
    shipped = r["shipped"]
    comparison = []
    for v in r["variants"]:
        m, ci = v["test"]["overall"], v["ci"]
        name = f"{v['model']}{' + isotonic' if v['calibrated'] else ''}"
        if (v["model"], v["calibrated"]) == (shipped["model"], shipped["calibrated"]):
            name = f"**{name}** (shipped)"
        comparison.append([
            name, f"{m['qwk']:.3f} [{ci['qwk'][0]:.3f}, {ci['qwk'][1]:.3f}]",
            f"{m['mae']:.3f} [{ci['mae'][0]:.3f}, {ci['mae'][1]:.3f}]",
            f"{m['acc_05']:.1%}", f"{m['acc_10']:.1%}",
            *(f"{v['test'][c]['qwk']:.3f}" for c in CRITERIA)])
    per_criterion = [[t.upper(), *(f"{m[k]:.3f}" for k in ("qwk", "mae")),
                      f"{m['acc_05']:.1%}", f"{m['acc_10']:.1%}"]
                     for t, m in shipped["test"].items()]
    by_band = [[b["band"], str(b["n"]), f"{b['bias']:+.2f}", f"{b['mae']:.2f}",
                f"{b['acc_05']:.0%}", f"{b['over_by_1']:.0%}", f"{b['under_by_1']:.0%}"]
               for b in shipped["errors_by_band"]]
    other = [[name, str(m["n"]), f"{m['qwk']:.3f}", f"{m['mae']:.3f}", f"{m['acc_05']:.1%}"]
             for name, m in shipped["other_sets"].items()]
    d = r["data"]
    dup = d["near_duplicate_label_agreement"]
    return f"""# Writing Task 2 results

Generated by `python -m evaluation.run_eval`. Do not edit by hand.

> **The training and test labels come from the Writing9 automatic grader, not from IELTS
> examiners.** These numbers measure agreement with that grader on unseen prompts. They are not
> evidence of agreement with human examiners.

## Data

{d['splits']['train']['essays']} train / {d['splits']['val']['essays']} val / {d['splits']['calib']['essays']} calibration / {r['n_test']} test essays.
Splits share no prompt (near-duplicate prompts are grouped first) and no near-duplicate essay.
The test split covers {d['splits']['test']['prompt_groups']} prompt groups.

The overall label is the IELTS-rounded mean of the four criterion labels. The overall band published
by Writing9 is not used: it subtracts 1 to 5 bands from essays under 250 words by a fixed rule
({d['published_overall_lowered_by_length_rule']} of {d['after_length_and_exact_dedup']} essays), which would reward a model for counting words.

**Label noise.** Among {dup['pairs']} pairs of essays that are at least {dup['min_similarity']:.0%} similar, the two overall labels
agree with QWK {dup['overall_qwk']:.2f} and differ by {dup['overall_mae']:.2f} bands on average. Some pairs are
revised drafts, so this is a reference point for how noisy the labels are, not a strict ceiling.

## Model comparison (test, overall band)

Brackets are 95% intervals from resampling prompts. TR/CC/LR/GR columns are QWK.

{_table(["Model", "QWK", "MAE", "±0.5", "±1.0", "TR", "CC", "LR", "GR"], comparison)}

"ensemble" is the plain average of tfidf, lgbm and t5. The shipped variant was selected by validation QWK (overall), before looking at test.

## Shipped model per criterion (test)

{_table(["Target", "QWK", "MAE", "±0.5", "±1.0"], per_criterion)}

## Errors by labelled band (test, overall)

Bias is predicted minus labelled: positive means the model is too generous.

{_table(["Labelled band", "n", "Bias", "MAE", "±0.5", "Too high by ≥1", "Too low by ≥1"], by_band)}

![Predicted vs labelled band](overall_confusion.png)

![Reliability before and after calibration](reliability.png)

## Other evaluation sets (overall)

{_table(["Set", "n", "QWK", "MAE", "±0.5"], other)}

The external set is a Kaggle dataset (S-GRADES copy) whose grading process is undocumented.
"""


def main() -> None:
    test, val, calib, external = map(load_split, ("test", "val", "calib", "external"))

    save_ensemble()
    variants, suites = [], {}
    for model in available_models():
        raw_cal = load_predictions(model, "calib")
        suites[model] = CalibrationSuite().fit(
            {c: raw_cal[c].to_numpy(float) for c in CRITERIA},
            {c: calib[c].to_numpy(float) for c in CRITERIA}, context="task2")
        raw_test = load_predictions(model, "test")
        for calibrated in (False, True):
            suite = suites[model] if calibrated else None
            pred = finalise(raw_test, suite)
            variants.append({
                "model": model, "calibrated": calibrated,
                "val": score(val, finalise(load_predictions(model, "val"), suite)),
                "test": score(test, pred), "ci": bootstrap_ci(test, pred),
            })
    variants.sort(key=lambda v: v["val"]["overall"]["qwk"])
    best = variants[-1]
    model, suite = best["model"], suites[best["model"]] if best["calibrated"] else None

    def overall_on(df: pd.DataFrame, raw: pd.DataFrame) -> dict:
        return {"n": len(df), **score(df, finalise(raw, suite), ["overall"])["overall"]}

    raw_test = load_predictions(model, "test")
    pred = finalise(raw_test, suite)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_errors(test, pred, f"{model}: % of each labelled band", RESULTS_DIR / "overall_confusion.png")
    plot_reliability(test, raw_test, suites[model], RESULTS_DIR / "reliability.png")

    for old in CALIBRATION_DIR.glob("*_calibrator.pkl"):
        old.unlink()
    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    if suite is not None:
        suite.save(str(CALIBRATION_DIR))
    (CALIBRATION_DIR / "shipped.json").write_text(
        json.dumps({"model": model, "calibrated": best["calibrated"]}))

    results = {
        "label_source": "Writing9 automatic grader (not human examiners)",
        "data": json.loads(Path("data/processed/writing_task2/data_report.json").read_text()),
        "n_test": len(test), "variants": variants,
        "shipped": {**best, "errors_by_band": errors_by_band(test.overall, pred.overall),
                    "other_sets": {
                        "Test vs. Writing9 published overall": overall_on(
                            test.assign(overall=test.published_overall), raw_test),
                        "External (Kaggle / S-GRADES)": overall_on(
                            external, load_predictions(model, "external"))}},
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    markdown = render_markdown(results)
    (RESULTS_DIR / "RESULTS.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
