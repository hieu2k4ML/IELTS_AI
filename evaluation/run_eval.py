"""
Calibrate every model on the calib split and compare them on the held-out test split.

    python -m evaluation.run_eval

Protocol
    - models are fit on `train`, T5 early-stopped on `val`;
    - isotonic calibration is fit on `calib`;
    - per-criterion (model, calibration) choices are made on `val` QWK, never on `test`;
    - safety rules (too short, repetition, off-topic and second-half topic drift) match the API;
    - confidence intervals resample PROMPTS, because essays on one prompt are not independent.

Writes results/writing_task2/{metrics.json,RESULTS.md,*.png} and checkpoints/writing_calibration/.
"""
from __future__ import annotations

import json
from collections import Counter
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
from evaluation.writing_relevance import (
    OFF_TOPIC_SIM,
    PARTIAL_MIN_WORDS,
    PARTIAL_SECOND_HALF_SIM,
    classify_topic,
    load_cache,
)
from scoring.aggregator import round_half
from scoring.calibration import CalibrationSuite
from scoring.safety_rules import DEFAULT_WRITING_RULES, SafetyRuleEngine
from speaking.features.speech_features import SpeechFeatureExtractor

RESULTS_DIR = Path("results/writing_task2")
CALIBRATION_DIR = Path("checkpoints/writing_calibration")
T5_TOKENIZER_DIR = Path("checkpoints/writing_t5/best")
MAX_INPUT_LENGTH = 512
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


def apply_safety_rules(
    scores: dict[str, float],
    metadata: dict,
    engine: SafetyRuleEngine | None = None,
) -> tuple[dict[str, float], list[str]]:
    """Apply the writing safety rules in the same order used by Task2Scorer."""
    rules = engine or SafetyRuleEngine(DEFAULT_WRITING_RULES)
    return rules.apply(scores, metadata)


def _relevance_lookup(split_cache: dict, sample_ids) -> tuple[np.ndarray, np.ndarray]:
    pos = {sid: i for i, sid in enumerate(split_cache["sample_id"])}
    idx = [pos[sid] for sid in sample_ids]
    whole = np.array([split_cache["whole"][i] for i in idx], dtype=float)
    second = np.array([split_cache["second_half"][i] for i in idx], dtype=float)
    return whole, second


def apply_rules_to_frame(
    df: pd.DataFrame,
    pred: pd.DataFrame,
    relevance_split: dict | None = None,
    engine: SafetyRuleEngine | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply DEFAULT_WRITING_RULES row-by-row, returning adjusted predictions and trigger counts."""
    rules = engine or SafetyRuleEngine(DEFAULT_WRITING_RULES)
    extractor = SpeechFeatureExtractor()
    whole, second = (
        _relevance_lookup(relevance_split, df.sample_id)
        if relevance_split is not None else (None, None)
    )
    rows = []
    counts: Counter[str] = Counter()
    for i, essay in enumerate(df.essay):
        wc = len(essay.split())
        flag = (
            classify_topic(float(whole[i]), float(second[i]), wc)
            if whole is not None else "on_topic"
        )
        metadata = {
            "word_count": wc,
            "repetition_ratio": extractor.extract(essay)["repetition_ratio"],
            "task_response_flag": flag,
        }
        adjusted, applied = apply_safety_rules(
            {c: float(pred[c].iat[i]) for c in CRITERIA}, metadata, rules)
        adjusted["overall"] = round_half(sum(adjusted.values()) / len(CRITERIA))
        rows.append(adjusted)
        seen = set()
        for rule in applied:
            reason = rule.split(":", 2)[2].split("=")[0]
            if reason not in seen:
                counts[reason] += 1
                seen.add(reason)
    return pd.DataFrame(rows, columns=list(TARGETS)), dict(counts)


def qwk(true, pred) -> float:
    return quadratic_weighted_kappa(to_integer_bands(true), to_integer_bands(pred))


def score(true: pd.DataFrame, pred: pd.DataFrame, targets=TARGETS) -> dict[str, dict[str, float]]:
    return {t: {"qwk": qwk(true[t], pred[t]), "mae": mae(true[t], pred[t]),
                "acc_05": band_accuracy(true[t], pred[t], 0.5),
                "acc_10": band_accuracy(true[t], pred[t], 1.0)} for t in targets}


def select_per_criterion(
    val: pd.DataFrame, suites: dict[str, CalibrationSuite], models: list[str]
) -> dict[str, dict]:
    """Choose the best (model, calibrated) for each criterion strictly on `val` QWK."""
    selection: dict[str, dict] = {}
    for c in CRITERIA:
        best_key = None
        best_spec = None
        for model in models:
            for calibrated in (False, True):
                suite = suites[model] if calibrated else None
                pred = finalise(load_predictions(model, "val"), suite)
                val_qwk = qwk(val[c], pred[c])
                # Deterministic tie-break: higher QWK, prefer uncalibrated, then name
                key = (val_qwk, not calibrated, model)
                if best_key is None or key > best_key:
                    best_key = key
                    best_spec = {"model": model, "calibrated": calibrated, "val_qwk": val_qwk}
        assert best_spec is not None
        selection[c] = best_spec
    return selection


def finalise_per_criterion(
    split: str, selection: dict[str, dict], suites: dict[str, CalibrationSuite]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (raw_selected, finalised_selected) aligned with load_split(split)."""
    raw_cols: dict[str, np.ndarray] = {}
    fin_cols: dict[str, np.ndarray] = {}
    for c in CRITERIA:
        spec = selection[c]
        raw = load_predictions(spec["model"], split)
        suite = suites[spec["model"]] if spec["calibrated"] else None
        raw_cols[c] = raw[c].to_numpy(float)
        fin_cols[c] = finalise(raw, suite)[c].to_numpy(float)
    raw_df = pd.DataFrame(raw_cols)
    fin_df = pd.DataFrame(fin_cols)
    fin_df["overall"] = round_half_array(fin_df[list(CRITERIA)].mean(axis=1))
    return raw_df, fin_df


def build_mixed_suite(
    selection: dict[str, dict], suites: dict[str, CalibrationSuite]
) -> CalibrationSuite:
    """Build one CalibrationSuite containing only the calibrators used by calibrated criteria."""
    mixed = CalibrationSuite()
    for c in CRITERIA:
        spec = selection[c]
        if spec["calibrated"]:
            key = f"{c}_task2"
            mixed._calibrators[key] = suites[spec["model"]]._calibrators[key]
    return mixed


def compute_truncation(
    tokenizer_dir: Path = T5_TOKENIZER_DIR, max_length: int = MAX_INPUT_LENGTH
) -> dict[str, dict]:
    """Measure how many essays exceed the T5 input length on every split."""
    if not (tokenizer_dir / "config.json").exists():
        return {}
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    stats: dict[str, dict] = {}
    for name in ("train", "val", "calib", "test", "external"):
        df = load_split(name)
        texts = [f"score writing: task2 {p} [SEP] {e}" for p, e in zip(df.prompt, df.essay)]
        lengths = np.array([
            len(ids) for ids in tokenizer(texts, truncation=False, verbose=False)["input_ids"]
        ])
        n_trunc = int((lengths >= max_length).sum())
        stats[name] = {
            "n": len(df),
            "truncated": n_trunc,
            "rate": float(n_trunc / len(df)),
            "p95": float(np.percentile(lengths, 95)),
            "max": int(lengths.max()),
        }
    return stats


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


_SCENARIO_LABELS = {
    "unrelated_whole": "Unrelated essay (whole)",
    "nearest_prompt_whole": "Nearest other prompt (whole)",
    "quarter_own_whole": "25% own + 75% unrelated (whole)",
    "half_own_whole": "50% own + 50% unrelated (whole)",
    "half_own_second_half": "50% own + 50% unrelated (2nd half)",
}
_RULE_LABELS = {
    "off_topic_essay": f"Off-topic (`whole < {OFF_TOPIC_SIM:.3f}`, cap all ≤ 4.0)",
    "partial_task_response": (
        f"Topic drift (`2nd half < {PARTIAL_SECOND_HALF_SIM:.2f}`, "
        f"≥ {PARTIAL_MIN_WORDS} words, cap TR ≤ 5.5)"
    ),
    "word_count": "Too short (`< 100 words`, cap TR/CC ≤ 4.0)",
    "repetition_ratio": "High repetition (`> 0.60`, cap LR ≤ 4.5)",
}


def render_markdown(r: dict) -> str:
    """RESULTS.md is generated only from computed numbers; edit this function, not the file."""
    shipped = r["shipped"]
    selection = shipped["criteria"]
    comparison = []
    for v in r["variants"]:
        m, ci = v["test"]["overall"], v["ci"]
        name = f"{v['model']}{' + isotonic' if v['calibrated'] else ''}"
        comparison.append([
            name, f"{m['qwk']:.3f} [{ci['qwk'][0]:.3f}, {ci['qwk'][1]:.3f}]",
            f"{m['mae']:.3f} [{ci['mae'][0]:.3f}, {ci['mae'][1]:.3f}]",
            f"{m['acc_05']:.1%}", f"{m['acc_10']:.1%}",
            *(f"{v['test'][c]['qwk']:.3f}" for c in CRITERIA)])
    for label, block in (
        ("per_criterion (no rules)", shipped["no_rules"]),
        ("**per_criterion + safety rules** (shipped)", shipped),
    ):
        m, ci = block["test"]["overall"], block["ci"]
        comparison.append([
            label, f"{m['qwk']:.3f} [{ci['qwk'][0]:.3f}, {ci['qwk'][1]:.3f}]",
            f"{m['mae']:.3f} [{ci['mae'][0]:.3f}, {ci['mae'][1]:.3f}]",
            f"{m['acc_05']:.1%}", f"{m['acc_10']:.1%}",
            *(f"{block['test'][c]['qwk']:.3f}" for c in CRITERIA)])

    per_criterion = []
    for t in TARGETS:
        m = shipped["test"][t]
        m_raw = shipped["no_rules"]["test"][t]
        choice = (
            f"{selection[t]['model']}{' + isotonic' if selection[t]['calibrated'] else ''}"
            if t in selection else "mean of criteria"
        )
        per_criterion.append([
            t.upper(), choice, f"{m_raw['qwk']:.3f}", f"{m['qwk']:.3f}",
            f"{m['mae']:.3f}", f"{m['acc_05']:.1%}", f"{m['acc_10']:.1%}"])

    trunc_rows = [
        [name, str(s["n"]), f"{s['truncated']} ({s['rate']:.1%})",
         f"{s['p95']:.0f}", str(s["max"])]
        for name, s in r.get("truncation", {}).items()
    ]
    rule_rows = [
        [label, str(shipped["val_rule_triggers"].get(key, 0)),
         str(shipped["test_rule_triggers"].get(key, 0))]
        for key, label in _RULE_LABELS.items()
    ]
    rel_bench = r.get("relevance_benchmark", {})
    rel_rows = []
    if "test" in rel_bench:
        for key, label in _SCENARIO_LABELS.items():
            vb = rel_bench["val"]["scenarios"][key]
            tb = rel_bench["test"]["scenarios"][key]
            rel_rows.append([
                label, f"{vb['auc']:.3f}", f"{vb['caught']:.1%}",
                f"{tb['auc']:.3f}", f"{tb['caught']:.1%}"])
    by_band = [[b["band"], str(b["n"]), f"{b['bias']:+.2f}", f"{b['mae']:.2f}",
                f"{b['acc_05']:.0%}", f"{b['over_by_1']:.0%}", f"{b['under_by_1']:.0%}"]
               for b in shipped["errors_by_band"]]
    other = [[name, str(m["n"]), f"{m['qwk']:.3f}", f"{m['mae']:.3f}", f"{m['acc_05']:.1%}"]
             for name, m in shipped["other_sets"].items()]
    d = r["data"]
    dup = d["near_duplicate_label_agreement"]
    trunc_section = (
        "\n## Input truncation at 512 tokens\n\n"
        + _table(["Split", "Essays", "≥ 512 tokens", "p95 tokens", "Max tokens"], trunc_rows)
        + "\n\nT5 silently ignores tokens beyond 512. "
        "Longer essays are affected especially heavily in the external set.\n"
        if trunc_rows else ""
    )
    rel_section = (
        "\n## Safety rules and off-topic detection\n\n"
        "The shipped evaluation applies the exact same `DEFAULT_WRITING_RULES` as `Task2Scorer`. "
        "Thresholds were chosen on `val`, never on `test`.\n\n"
        + _table(["Rule", "Val triggers", "Test triggers"], rule_rows)
        + f"\n\nOff-topic detection uses `granite-embedding-small-english-r2` (`RelevanceModel`). "
        f"On `val`, {rel_bench['val']['off_topic_rate']:.1%} of essays are flagged off-topic "
        f"and {rel_bench['val']['partial_rate']:.1%} as topic drift; on `test`, "
        f"{rel_bench['test']['off_topic_rate']:.1%} and {rel_bench['test']['partial_rate']:.1%}. "
        f"Note that Writing9 itself contains mispaired/Task-1/spam essays scored up to Band 7+, "
        f"so capping them reflects intended safety behavior even when it changes agreement with "
        f"those noisy labels.\n\n"
        + _table(["Scenario", "Val AUC", "Val caught", "Test AUC", "Test caught"], rel_rows)
        + "\n\nWhole-essay similarity catches unrelated essays well, but misses mid-essay topic "
        "drift (half own + half unrelated). Checking the second half separately raises topic-drift "
        "detection sharply.\n"
        if rel_rows else ""
    )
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
{trunc_section}
## Model comparison (test, overall band)

Brackets are 95% intervals from resampling prompts. TR/CC/LR/GR columns are QWK.

{_table(["Model", "QWK", "MAE", "±0.5", "±1.0", "TR", "CC", "LR", "GR"], comparison)}

"ensemble" is the plain average of tfidf, lgbm and t5. "per_criterion" selects the best
`(model, calibration)` for each criterion strictly on `val` QWK, before looking at `test`.
The shipped row applies the API safety rules on top.

## Shipped model per criterion (test)

{_table(["Target", "Selected on val", "QWK (no rules)", "QWK (shipped)", "MAE", "±0.5", "±1.0"], per_criterion)}
{rel_section}
## Errors by labelled band (test, overall, shipped)

Bias is predicted minus labelled: positive means the model is too generous.

{_table(["Labelled band", "n", "Bias", "MAE", "±0.5", "Too high by ≥1", "Too low by ≥1"], by_band)}

![Predicted vs labelled band](overall_confusion.png)

![Reliability before and after calibration](reliability.png)

## Other evaluation sets (overall, shipped)

{_table(["Set", "n", "QWK", "MAE", "±0.5"], other)}

The external set is a Kaggle dataset (S-GRADES copy) whose grading process is undocumented.
"""


def main() -> None:
    test, val, calib, external = map(load_split, ("test", "val", "calib", "external"))
    relevance = load_cache()
    truncation = compute_truncation()

    save_ensemble()
    models = available_models()
    variants, suites = [], {}
    for model in models:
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

    selection = select_per_criterion(val, suites, models)
    mixed_suite = build_mixed_suite(selection, suites)

    raw_val, pred_val_raw = finalise_per_criterion("val", selection, suites)
    raw_test, pred_test_raw = finalise_per_criterion("test", selection, suites)
    _, pred_ext_raw = finalise_per_criterion("external", selection, suites)

    pred_val, val_triggers = apply_rules_to_frame(val, pred_val_raw, relevance["splits"]["val"])
    pred_test, test_triggers = apply_rules_to_frame(
        test, pred_test_raw, relevance["splits"]["test"])
    pred_ext, ext_triggers = apply_rules_to_frame(
        external, pred_ext_raw, relevance["splits"]["external"])

    no_rules = {
        "val": score(val, pred_val_raw),
        "test": score(test, pred_test_raw),
        "ci": bootstrap_ci(test, pred_test_raw),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_errors(test, pred_test, "per_criterion + safety rules: % of each labelled band",
                RESULTS_DIR / "overall_confusion.png")
    # Reliability diagram compares each criterion's raw selected model vs its calibrator
    raw_rel_suite = CalibrationSuite().fit(
        {c: load_predictions(selection[c]["model"], "calib")[c].to_numpy(float) for c in CRITERIA},
        {c: calib[c].to_numpy(float) for c in CRITERIA}, context="task2")
    plot_reliability(test, raw_test, raw_rel_suite, RESULTS_DIR / "reliability.png")

    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    for old in CALIBRATION_DIR.glob("*_calibrator.pkl"):
        old.unlink()
    mixed_suite.save(str(CALIBRATION_DIR))
    (CALIBRATION_DIR / "shipped.json").write_text(json.dumps({
        "model": "per_criterion",
        "calibrated": any(spec["calibrated"] for spec in selection.values()),
        "criteria": {
            c: {"model": selection[c]["model"], "calibrated": selection[c]["calibrated"]}
            for c in CRITERIA
        },
        "relevance_thresholds": relevance["thresholds"],
    }, indent=2))

    shipped = {
        "model": "per_criterion",
        "calibrated": any(spec["calibrated"] for spec in selection.values()),
        "criteria": selection,
        "safety_rules": True,
        "val": score(val, pred_val),
        "test": score(test, pred_test),
        "ci": bootstrap_ci(test, pred_test),
        "val_rule_triggers": val_triggers,
        "test_rule_triggers": test_triggers,
        "external_rule_triggers": ext_triggers,
        "no_rules": no_rules,
        "errors_by_band": errors_by_band(test.overall, pred_test.overall),
        "other_sets": {
            "Test vs. Writing9 published overall": {
                "n": len(test),
                **score(test.assign(overall=test.published_overall), pred_test, ["overall"])[
                    "overall"],
            },
            "External (Kaggle / S-GRADES)": {
                "n": len(external),
                **score(external, pred_ext, ["overall"])["overall"],
            },
        },
    }

    results = {
        "label_source": "Writing9 automatic grader (not human examiners)",
        "data": json.loads(Path("data/processed/writing_task2/data_report.json").read_text()),
        "n_test": len(test),
        "truncation": truncation,
        "relevance_benchmark": relevance["benchmarks"],
        "variants": variants,
        "shipped": shipped,
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    markdown = render_markdown(results)
    (RESULTS_DIR / "RESULTS.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
