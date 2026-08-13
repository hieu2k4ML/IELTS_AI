"""
demo_speaking_async.py — Demo Speaking scoring pipeline với Mock services.
Chạy hoàn toàn offline, không cần API keys.

    python demo_speaking_async.py
"""
import asyncio
from rich.console import Console
from rich.table import Table

console = Console()


async def main():
    from data.schemas.speaking_sample import (
        SpeakingCriteriaScores, SpeakingPart, SpeakingSample,
    )
    from speaking.features.feature_extractor import FeatureExtractor, FeatureExtractorConfig
    from speaking.features.feature_registry import FeatureGroup, FeatureRegistry

    samples = [
        SpeakingSample(
            sample_id="spk_part1_001",
            part=SpeakingPart.PART1,
            prompt="What do you like to do in your free time?",
            transcript=(
                "Well, um, I usually spend my free time, you know, reading books "
                "or watching movies. I like, uh, science fiction films because they "
                "are, sort of, interesting and imaginative. Also, I sometimes go to "
                "the park with my friends. It is, basically, a good way to relax."
            ),
            audio_duration_seconds=35.0,
            human_scores=SpeakingCriteriaScores(pr=5.5, fc=5.0, lr=5.5, gr=5.5),
            human_overall=5.5,
        ),
        SpeakingSample(
            sample_id="spk_part3_001",
            part=SpeakingPart.PART3,
            prompt="How has technology changed the way people communicate?",
            transcript=(
                "Technology has fundamentally transformed communication patterns in contemporary society. "
                "Whereas people previously relied on face-to-face interaction or handwritten correspondence, "
                "digital platforms now enable instantaneous global communication. "
                "Nevertheless, this technological advancement has introduced certain drawbacks; "
                "for instance, interpersonal relationships may become superficial when mediated through screens. "
                "Moreover, the proliferation of misinformation represents a significant challenge. "
                "Consequently, society must strike a balance between embracing technological benefits "
                "while mitigating the associated risks through digital literacy education."
            ),
            audio_duration_seconds=75.0,
            human_scores=SpeakingCriteriaScores(pr=7.0, fc=7.5, lr=7.5, gr=7.0),
            human_overall=7.5,
        ),
    ]

    console.rule("[bold cyan]Speaking Feature Extraction Demo")
    extractor = FeatureExtractor(
        config=FeatureExtractorConfig(use_mock_services=True)
    )

    for sample in samples:
        console.print(f"\n[bold]{sample.sample_id}[/bold] — {sample.part.value}")
        console.print(f"[dim]{sample.prompt}[/dim]")

        features = await extractor.extract(sample)

        # Show features grouped by category
        registry = FeatureRegistry()
        for group in FeatureGroup:
            group_feats = [(f.name, features.get(f.name, 0.0))
                           for f in registry.features_by_group(group)
                           if f.name in features]
            if not group_feats:
                continue

            t = Table(title=f"{group.value.upper()} Features",
                      show_header=True, header_style="dim")
            t.add_column("Feature", style="cyan", no_wrap=True)
            t.add_column("Value", justify="right", style="yellow")
            for name, val in group_feats:
                t.add_row(name, f"{val:.4f}")
            console.print(t)

        console.print(f"[green]✅ {len(features)} features extracted[/green]")
        console.print(
            f"   Human scores — "
            f"PR:{sample.human_scores.pr} FC:{sample.human_scores.fc} "
            f"LR:{sample.human_scores.lr} GR:{sample.human_scores.gr} "
            f"Overall:{sample.human_overall}"
        )


if __name__ == "__main__":
    asyncio.run(main())
