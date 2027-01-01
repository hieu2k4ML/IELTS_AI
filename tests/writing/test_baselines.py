import numpy as np
import pandas as pd
import pytest

from writing.baseline.models import SurfaceFeatures, build_baselines
from writing.baseline.run_kaggle import normalise_format


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    vocab = [f"{a}{b}" for a in ("lo", "mi", "ra", "te") for b in ("gan", "ton", "ver", "sil")]
    essays = [" ".join(rng.choice(vocab, rng.integers(60, 200))) + "." for _ in range(120)]
    return pd.DataFrame({"prompt": "logan miton", "essay": essays})


@pytest.mark.parametrize("name", ["mean", "length", "tfidf", "lgbm"])
def test_baseline_fits_and_predicts_four_criteria(name, frame):
    y = np.tile(np.linspace(4, 9, len(frame))[:, None], (1, 4))
    pred = build_baselines()[name].fit(frame, y).predict(frame.head(3))
    assert pred.shape == (3, 4) and np.isfinite(pred).all()


def test_surface_features_on_edge_cases(frame):
    features = SurfaceFeatures().fit(frame)
    X = pd.DataFrame({"prompt": ["", "a b"], "essay": ["", "!!! ... 123"]})
    assert np.isfinite(features.transform(X).to_numpy(float)).all()


def test_subordinators_match_whole_words_only(frame):
    features = SurfaceFeatures().fit(frame)
    X = pd.DataFrame({"prompt": ["x"], "essay": ["The class has assets."]})
    assert features.transform(X)["subordinator_per_100w"][0] == 0


def test_normalise_format_hides_source_layout():
    clean = "It is good. However, we don't agree."
    assert normalise_format("It is good.However , we don\u2019t agree.") == clean
    assert normalise_format("It is good.\n\nHowever, we don't agree.") == clean
