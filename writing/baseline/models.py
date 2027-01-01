"""
Baselines for Writing Task 2. Anything fine-tuned has to beat these to be worth its cost.

    mean   : always predicts the training mean
    length : ridge on word count only (how far does "longer = better" go?)
    tfidf  : ridge on word + character n-grams
    lgbm   : LightGBM on interpretable surface features
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from speaking.features.speech_features import DISCOURSE_MARKERS, SUBORDINATORS

CRITERIA = ("tr", "cc", "lr", "gr")
INPUT_COLUMNS = ["prompt", "essay"]
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
_MARKERS = re.compile(r"\b(" + "|".join(sorted(DISCOURSE_MARKERS, key=len, reverse=True)) + r")\b")
_SUBORDINATORS = re.compile(
    r"\b(" + "|".join(sorted(SUBORDINATORS, key=len, reverse=True)) + r")\b")


class SurfaceFeatures(BaseEstimator, TransformerMixin):
    """Length, lexical diversity, rarity, misspelling proxy, punctuation and cohesion counts."""

    def fit(self, X: pd.DataFrame, y=None) -> SurfaceFeatures:
        doc_freq: Counter[str] = Counter()
        for essay in X["essay"]:
            doc_freq.update(set(_WORD.findall(essay.lower())))
        self.doc_freq_ = dict(doc_freq)
        self.n_docs_ = len(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame([self._row(p, e) for p, e in zip(X["prompt"], X["essay"])])

    def _row(self, prompt: str, essay: str) -> dict[str, float]:
        low = essay.lower()
        words = _WORD.findall(low)
        n = max(len(words), 1)
        types = set(words)
        sentences = [s for s in re.split(r"[.!?]+", essay) if s.strip()]
        sent_len = [len(s.split()) for s in sentences] or [0]
        paragraphs = [p for p in re.split(r"\n+", essay) if p.strip()]
        prompt_words = set(_WORD.findall(prompt.lower()))
        df = np.array([self.doc_freq_.get(w, 0) for w in words] or [0])
        bigrams = list(zip(words, words[1:]))
        return {
            "n_words": n,
            "n_sentences": len(sentences),
            "n_paragraphs": len(paragraphs),
            "mean_sentence_len": float(np.mean(sent_len)),
            "std_sentence_len": float(np.std(sent_len)),
            "mean_word_len": sum(map(len, words)) / n,
            "long_word_ratio": sum(len(w) >= 8 for w in words) / n,
            "root_ttr": len(types) / n ** 0.5,
            # Seen in at most 1 training essay: mostly misspellings in learner text
            "unseen_word_ratio": float((df <= 1).mean()),
            "rare_word_ratio": float((df <= 0.005 * self.n_docs_).mean()),
            "bigram_repetition": 1 - len(set(bigrams)) / max(len(bigrams), 1),
            "marker_per_100w": len(_MARKERS.findall(low)) / n * 100,
            "subordinator_per_100w": len(_SUBORDINATORS.findall(low)) / n * 100,
            "comma_per_100w": essay.count(",") / n * 100,
            "space_before_punct": len(re.findall(r"\s[,.;:!?]", essay)) / n * 100,
            "no_space_after_punct": len(re.findall(r"[,.;:!?][A-Za-z]", essay)) / n * 100,
            "lowercase_sentence_start": sum(s.strip()[0].islower() for s in sentences),
            "lowercase_i": len(re.findall(r"\bi\b", essay)),
            "contractions": low.count("'") / n * 100,
            "prompt_overlap": len(types & prompt_words) / max(len(prompt_words), 1),
            "prompt_copy_ratio": sum(w in prompt_words for w in words) / n,
        }


def _n_words(X: pd.DataFrame) -> np.ndarray:
    counts = X["essay"].str.split().str.len().to_numpy(float)
    return np.column_stack([counts, counts**2])


class WordCount(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None) -> WordCount:
        self.fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return _n_words(X)


def build_baselines(seed: int = 42) -> dict[str, Pipeline]:
    tfidf = ColumnTransformer([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=40_000,
                                 sublinear_tf=True), "essay"),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=10,
                                 max_features=40_000, sublinear_tf=True), "essay"),
    ])
    lgbm = LGBMRegressor(
        n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
        random_state=seed, n_jobs=4, verbose=-1,
    )
    return {
        "mean": make_pipeline(WordCount(), DummyRegressor()),
        "length": make_pipeline(WordCount(), StandardScaler(), Ridge(1.0)),
        "tfidf": make_pipeline(tfidf, Ridge(3.0)),
        "lgbm": make_pipeline(SurfaceFeatures(), MultiOutputRegressor(lgbm)),
    }
