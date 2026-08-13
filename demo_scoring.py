"""
demo_scoring.py — Demo toàn bộ scoring layer mà không cần GPU, model weights,
hay external API keys. Chạy được ngay sau khi pip install.

Chạy:
    python demo_scoring.py
"""
import sys
import numpy as np
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text

console = Console(force_terminal=True, highlight=False)


# ─────────────────────────────────────────────────────────────────────────────
# 1. IELTS Aggregation Demo
# ─────────────────────────────────────────────────────────────────────────────
def demo_aggregation():
    console.rule("[bold cyan]1. IELTS Score Aggregation")

    from scoring.aggregator import IELTSAggregator, round_half

    # Ví dụ: thí sinh có Task1 thấp hơn Task2
    task1 = {"tr": 5.5, "cc": 6.0, "lr": 5.5, "gr": 6.0}
    task2 = {"tr": 7.0, "cc": 6.5, "lr": 7.0, "gr": 6.5}

    result = IELTSAggregator.aggregate_writing(task1, task2)

    t = Table(title="Writing Score Aggregation", show_header=True, header_style="bold magenta")
    t.add_column("Task",   style="cyan")
    t.add_column("TR",     justify="right")
    t.add_column("CC",     justify="right")
    t.add_column("LR",     justify="right")
    t.add_column("GR",     justify="right")
    t.add_column("Task Overall", justify="right", style="yellow")
    t.add_row("Task 1", str(task1["tr"]), str(task1["cc"]), str(task1["lr"]), str(task1["gr"]),
              str(result.task1_overall))
    t.add_row("Task 2 (×2)", str(task2["tr"]), str(task2["cc"]), str(task2["lr"]), str(task2["gr"]),
              str(result.task2_overall))
    console.print(t)
    console.print(
        Panel(
            f"[bold green]Writing Band Overall: {result.band_overall}[/bold green]\n"
            f"Formula: (Task1 × 1 + Task2 × 2) / 3 → rounded to 0.5",
            title="Result", border_style="green"
        )
    )

    # Speaking
    console.print()
    parts = {
        "part1": {"pr": 5.5, "fc": 5.0, "lr": 5.5, "gr": 5.0},
        "part2": {"pr": 6.5, "fc": 6.0, "lr": 6.0, "gr": 6.0},
        "part3": {"pr": 7.0, "fc": 7.0, "lr": 6.5, "gr": 6.5},
    }
    spk = IELTSAggregator.aggregate_speaking(parts)

    t2 = Table(title="Speaking Score Aggregation", show_header=True, header_style="bold magenta")
    t2.add_column("Part",  style="cyan")
    t2.add_column("Weight", justify="right")
    t2.add_column("PR",    justify="right")
    t2.add_column("FC",    justify="right")
    t2.add_column("LR",    justify="right")
    t2.add_column("GR",    justify="right")
    weights = {"part1": 0.25, "part2": 0.35, "part3": 0.40}
    for p, scores in parts.items():
        t2.add_row(p.capitalize(), f"{weights[p]:.2f}",
                   str(scores["pr"]), str(scores["fc"]),
                   str(scores["lr"]), str(scores["gr"]))
    console.print(t2)
    console.print(
        Panel(
            f"[bold green]Speaking Band Overall: {spk.band_overall}[/bold green]\n"
            f"Weighted criteria: " +
            ", ".join(f"{c.upper()}={v:.2f}" for c, v in spk.weighted_criteria.items()),
            title="Result", border_style="green"
        )
    )


# ─────────────────────────────────────────────────────────────────────────────
# 2. Safety Rules Demo
# ─────────────────────────────────────────────────────────────────────────────
def demo_safety_rules():
    console.rule("[bold cyan]2. Safety Rule Engine")

    from scoring.safety_rules import SafetyRuleEngine, DEFAULT_WRITING_RULES, DEFAULT_SPEAKING_RULES

    cases = [
        {
            "label": "Normal on-topic essay (7.0)",
            "scores": {"tr": 7.0, "cc": 7.0, "lr": 7.0, "gr": 7.0},
            "meta":   {"task_response_flag": "on_topic", "word_count": 310, "repetition_ratio": 0.1},
            "rules":  DEFAULT_WRITING_RULES,
        },
        {
            "label": "Off-topic essay → capped at 4.0",
            "scores": {"tr": 7.0, "cc": 7.0, "lr": 7.0, "gr": 7.0},
            "meta":   {"task_response_flag": "off_topic", "word_count": 310, "repetition_ratio": 0.1},
            "rules":  DEFAULT_WRITING_RULES,
        },
        {
            "label": "Too short essay (55 words) → TR/CC capped",
            "scores": {"tr": 6.0, "cc": 6.0, "lr": 6.5, "gr": 6.5},
            "meta":   {"task_response_flag": "on_topic", "word_count": 55, "repetition_ratio": 0.1},
            "rules":  DEFAULT_WRITING_RULES,
        },
        {
            "label": "Speaking: silence-dominated (70% pause) → FC capped",
            "scores": {"pr": 7.0, "fc": 7.0, "lr": 7.0, "gr": 7.0},
            "meta":   {"audio_duration_s": 60.0, "pause_ratio": 0.70, "filler_ratio": 0.05},
            "rules":  DEFAULT_SPEAKING_RULES,
        },
    ]

    for case in cases:
        engine = SafetyRuleEngine(rules=case["rules"])
        adjusted, applied = engine.apply(case["scores"], case["meta"])
        console.print(f"\n[bold]{case['label']}[/bold]")

        t = Table(show_header=True, header_style="dim")
        t.add_column("Criterion")
        t.add_column("Before", justify="right")
        t.add_column("After",  justify="right", style="yellow")
        for c in case["scores"]:
            before = case["scores"][c]
            after  = adjusted[c]
            style  = "red bold" if after < before else "green"
            t.add_row(c.upper(), str(before), Text(str(after), style=style))
        console.print(t)

        if applied:
            console.print(f"  [red]Rules applied:[/red] {', '.join(applied)}")
        else:
            console.print(f"  [green]No rules triggered[/green]")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Evaluation Metrics Demo
# ─────────────────────────────────────────────────────────────────────────────
def demo_metrics():
    console.rule("[bold cyan]3. Evaluation Metrics")

    from evaluation.metrics import multi_criterion_report, quadratic_weighted_kappa, to_integer_bands

    rng = np.random.default_rng(42)

    # Simulate realistic AES predictions (human: 5.0-8.0, model ≈ ±0.5 band)
    n = 200
    human = rng.uniform(4.5, 8.5, (n, 4))
    human = np.round(human * 2) / 2  # snap to bands
    noise = rng.normal(0, 0.4, (n, 4))
    pred = np.clip(np.round((human + noise) * 2) / 2, 0, 9)

    criteria = ["tr", "cc", "lr", "gr"]
    y_true_dict = {c: human[:, i] for i, c in enumerate(criteria)}
    y_pred_dict = {c: pred[:, i]  for i, c in enumerate(criteria)}

    metrics = multi_criterion_report(y_true_dict, y_pred_dict)

    t = Table(title=f"Evaluation Report ({n} simulated samples)",
              show_header=True, header_style="bold magenta")
    t.add_column("Metric",    style="cyan")
    t.add_column("Value",     justify="right")
    t.add_column("Target",    justify="right", style="dim")
    t.add_column("Status",    justify="center")

    targets = {
        "qwk":    ("≥ 0.80", 0.80, True),
        "acc_05": ("≥ 85%",  0.85, True),
        "acc_10": ("≥ 97%",  0.97, True),
        "mae":    ("≤ 0.40", 0.40, False),
    }

    for key, val in sorted(metrics.items()):
        for suffix, (tgt_str, tgt_val, higher_better) in targets.items():
            if key.endswith(suffix):
                ok = (val >= tgt_val) if higher_better else (val <= tgt_val)
                status = "✅" if ok else "⚠️"
                t.add_row(key, f"{val:.4f}", tgt_str, status)
                break

    console.print(t)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Speech Feature Extraction Demo (local only, no services)
# ─────────────────────────────────────────────────────────────────────────────
def demo_speech_features():
    console.rule("[bold cyan]4. Speech Feature Extraction (Local)")

    from speaking.features.speech_features import SpeechFeatureExtractor

    transcript = (
        "Well, I think, uh, the main advantage is that, you know, "
        "people can communicate more easily. However, there are some disadvantages. "
        "For instance, it can lead to miscommunication. Moreover, people might rely "
        "too heavily on technology. Nevertheless, I believe the benefits outweigh the drawbacks "
        "because, um, technology has improved our lives significantly."
    )

    extractor = SpeechFeatureExtractor()
    feats = extractor.extract(transcript)

    t = Table(title="Extracted Speech Features", show_header=True, header_style="bold magenta")
    t.add_column("Feature",  style="cyan", no_wrap=True)
    t.add_column("Value",    justify="right", style="yellow")

    important = [
        "filler_ratio", "total_word_count", "mean_sentence_length",
        "sentence_length_cv", "subordinate_clause_ratio", "passive_voice_ratio",
        "discourse_marker_ratio", "pronoun_density", "repetition_ratio",
        "content_word_density", "idea_density",
    ]
    for k in important:
        if k in feats:
            t.add_row(k, f"{feats[k]:.4f}")
    console.print(t)
    console.print(f"  [dim]Total features extracted: {len(feats)}[/dim]")


# ─────────────────────────────────────────────────────────────────────────────
# 5. QC Filter Demo
# ─────────────────────────────────────────────────────────────────────────────
def demo_qc_filter():
    console.rule("[bold cyan]5. Label QC Filter Demo")

    from data.schemas.writing_sample import WritingCriteriaScores, WritingSample
    from data_pipeline.label_qc.vote_aggregator import DivergenceReport, VoteStats, VoteAggregator
    from data_pipeline.label_qc.qc_filter import QCFilter, QCFilterConfig

    # Simulate 4 essays with different QC outcomes
    scenarios = [
        ("essay_001", 6.0, 0.2, 0.3, "Low divergence → AGREE"),
        ("essay_002", 7.0, 1.0, 0.9, "Medium divergence → REVIEW"),
        ("essay_003", 5.5, 2.2, 2.1, "High divergence → REJECT"),
        ("essay_004", 8.0, 0.1, 0.1, "Perfect agreement → AGREE"),
    ]

    qc = QCFilter(QCFilterConfig())
    t = Table(title="QC Filter Results", show_header=True, header_style="bold magenta")
    t.add_column("Essay ID",    style="cyan")
    t.add_column("Band",        justify="right")
    t.add_column("Divergence",  justify="right")
    t.add_column("Max Δ",       justify="right")
    t.add_column("QC Label",    style="bold")
    t.add_column("Note",        style="dim")

    for sid, band, div, max_d, note in scenarios:
        human = WritingCriteriaScores(tr=band, cc=band, lr=band, gr=band)
        stats = VoteStats(
            mean=human,
            std={"tr": 0.2, "cc": 0.2, "lr": 0.2, "gr": 0.2},
            inter_model_std={"tr": 0.1, "cc": 0.1, "lr": 0.1, "gr": 0.1},
            intra_model_std={"tr": 0.05, "cc": 0.05, "lr": 0.05, "gr": 0.05},
            overall_mean=band,
            overall_std=0.2,
            n_votes=6,
        )
        report = DivergenceReport(
            vote_stats=stats,
            human_scores=human,
            human_overall=band,
            mean_abs_delta=div * 0.7,
            max_abs_delta=max_d,
            within_ensemble_dispersion=div * 0.3,
            divergence_score=div,
        )
        s = WritingSample(
            sample_id=sid, task_type="task2",
            prompt="Discuss the advantages and disadvantages.",
            essay="Test essay. " * 30,
            human_scores=human, human_overall=band,
        )
        qc.label_sample(s, report)
        label = s.qc_label.value if hasattr(s.qc_label, "value") else str(s.qc_label)
        colour = {"agree": "green", "review": "yellow", "reject": "red"}.get(label, "white")
        t.add_row(sid, str(band), f"{div:.2f}", f"{max_d:.2f}",
                  f"[{colour}]{label.upper()}[/{colour}]", note)

    console.print(t)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    console = Console(force_terminal=True)
    console.print(Panel(
        "[bold white]IELTS AES -- Demo Script[/bold white]\n"
        "Chay toan bo scoring layer ma khong can GPU, model weights hay API keys.",
        title="IELTS Automated Scoring System",
        border_style="bright_blue",
    ))

    try:
        demo_aggregation()
    except Exception as e:
        console.print(f"[red]Aggregation demo failed: {e}[/red]")

    try:
        demo_safety_rules()
    except Exception as e:
        console.print(f"[red]Safety rules demo failed: {e}[/red]")

    try:
        demo_metrics()
    except Exception as e:
        console.print(f"[red]Metrics demo failed: {e}[/red]")

    try:
        demo_speech_features()
    except Exception as e:
        console.print(f"[red]Speech features demo failed: {e}[/red]")

    try:
        demo_qc_filter()
    except Exception as e:
        console.print(f"[red]QC filter demo failed: {e}[/red]")

    console.print(Panel(
        "[bold green]Demo hoan thanh![/bold green]\n\n"
        "Buoc tiep theo:\n"
        "  [cyan]pytest tests/scoring/ -v[/cyan]           -- chay unit tests\n"
        "  [cyan]python demo_speaking_async.py[/cyan]      -- demo Speaking voi mock services\n"
        "  [cyan]pip install torch transformers[/cyan]     -- cai them de dung Writing T5 model\n"
        "  [cyan]mlflow ui[/cyan]                          -- mo MLflow tracking UI",
        title="Next Steps",
        border_style="green",
    ))
