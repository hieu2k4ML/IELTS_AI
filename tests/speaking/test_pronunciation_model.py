"""Scoring model, training and the scorer for long recordings. No downloads needed."""
import numpy as np
import pytest

from speaking.pronunciation import scorer as scorer_module
from speaking.pronunciation.dataset import Clip
from speaking.pronunciation.features import (
    DURATION,
    EXTRA,
    MARGIN,
    OWN,
    PHONE_ID_COLUMNS,
    SILENCE,
    UTTERANCE_FEATURES,
    PhoneTable,
    phone_features,
    utterance_features,
    word_features,
)
from speaking.pronunciation.lexicon import Lexicon
from speaking.pronunciation.model import ASPECTS, Prediction, PronunciationModel
from speaking.pronunciation.scorer import PronunciationScorer, split_text
from speaking.pronunciation.train import correlations, fit, speaker_folds
from speaking.services.local_apa import LocalAPAClient
from tests.speaking.test_alignment import VOCAB, spoken


def _clip(rng, speaker="a", n_words=4) -> Clip:
    """Good phones are probable, good words have no bad phone, good speakers are good at all."""
    word = np.repeat(np.arange(n_words), rng.integers(1, 5, n_words))
    quality = np.clip(rng.uniform(0, 1) + rng.normal(0, 0.2, len(word)), 0, 1)
    measures = rng.normal(0, 0.1, (len(word), 5)).astype(np.float32)
    measures[:, OWN] = measures[:, MARGIN] = 4 * quality
    measures[:, DURATION] += 2
    measures[:, SILENCE] = 0
    words = np.array([quality[word == w].min() for w in range(n_words)])
    return Clip(
        PhoneTable(rng.integers(1, 40, len(word)), word,
                   rng.normal(size=(len(word), 40)).astype(np.float32), measures),
        speaker, 20, np.full(len(ASPECTS), 10 * quality.mean(), np.float32),
        (10 * words).astype(np.float32), (2 * quality).astype(np.float32),
    )


@pytest.fixture(scope="module")
def trained():
    rng = np.random.default_rng(0)
    clips = [_clip(rng, speaker=str(i % 12), n_words=int(rng.integers(2, 7))) for i in range(150)]
    return clips, *fit(clips)


def test_training_learns_every_level(trained):
    clips, model, held_out = trained
    new = [_clip(np.random.default_rng(1 + i)) for i in range(50)]
    for scores in (correlations(clips, held_out),
                   correlations(new, model.predict([c.table for c in new]))):
        assert set(scores) == {*ASPECTS, "words", "phones"}
        assert min(scores.values()) > 0.9


def test_held_out_scores_come_from_models_that_never_heard_the_speaker():
    rng = np.random.default_rng(0)
    clips = [_clip(rng, speaker=s) for s in "aabbccddeeffgg"]
    folds = speaker_folds(clips)
    assert sorted(np.concatenate(folds)) == list(range(len(clips)))
    for fold in folds:
        others = set(range(len(clips))) - set(fold)
        assert not {clips[i].speaker for i in fold} & {clips[i].speaker for i in others}


def test_utterances_are_scored_one_by_one(trained):
    clips, model, _ = trained
    tables = [c.table for c in clips[:5]]
    for table, together in zip(tables, model.predict(tables)):
        alone = model.predict([table])[0]
        assert len(alone.phones) == len(table) and len(alone.words) == table.word[-1] + 1
        for field in ("utterance", "words", "phones"):
            values = getattr(alone, field)
            assert values == pytest.approx(getattr(together, field))
            assert values.min() >= 0 and values.max() <= 100


def test_checkpoint_round_trip(trained, tmp_path):
    clips, model, _ = trained
    model.save(tmp_path / "model.joblib")
    loaded = PronunciationModel.load(tmp_path / "model.joblib")
    table = clips[0].table
    assert loaded.predict([table])[0].phones == pytest.approx(model.predict([table])[0].phones)
    with pytest.raises(FileNotFoundError, match="speaking.pronunciation.train"):
        PronunciationModel.load(tmp_path / "missing.joblib")


def _table(phones=(5, 6, 7), word=(0, 0, 1), **columns) -> PhoneTable:
    measures = np.zeros((len(phones), 5), np.float32)
    index = {"margin": MARGIN, "duration": DURATION, "silence": SILENCE, "extra": EXTRA}
    for column, values in columns.items():
        measures[:, index[column]] = values
    return PhoneTable(
        np.array(phones), np.array(word), np.zeros((len(phones), 40), np.float32), measures)


def test_phone_features_include_the_neighbours():
    rows = phone_features(_table())
    assert len(rows) == 3
    np.testing.assert_array_equal(
        rows[:, PHONE_ID_COLUMNS], [[5, np.nan, 6], [6, 5, 7], [7, 6, np.nan]])


def test_a_word_is_as_good_as_its_worst_phone():
    assert word_features(_table(), np.array([2.0, 0.5, 1.5])).tolist() == [[0.5], [1.5]]


def test_utterance_features_grow_with_quality_and_ignore_length():
    good = {"margin": 3, "duration": np.log(8)}
    scores = np.array([2.0, 2.0, 2.0])
    best = utterance_features(_table(**good), scores)
    assert len(best) == len(UTTERANCE_FEATURES)
    worse = [
        utterance_features(_table(**{**good, "margin": 1}), scores),
        utterance_features(_table(**good), np.array([2.0, 1.0, 2.0])),
        utterance_features(_table(**good), np.array([2.0, 1.0, 2.0])),
        utterance_features(_table(**good, silence=[0, 0, 3]), scores),
        utterance_features(_table(**{**good, "duration": np.log(20)}), scores),
        utterance_features(_table(**{**good, "duration": np.log([4, 8, 20])}), scores),
    ]
    for i, changed in enumerate(worse):
        assert changed[i] < best[i], UTTERANCE_FEATURES[i]
    unscripted = utterance_features(_table(**good, extra=[0, 0, 3]), scores)
    assert unscripted == pytest.approx(worse[3])  # an "um" that is missing from the transcript
    twice = _table((5, 6, 7) * 2, (0, 0, 1, 2, 2, 3), **good)
    assert utterance_features(twice, np.tile(scores, 2)) == pytest.approx(best, abs=1e-6)


@pytest.mark.parametrize("text, pieces", [
    ("I like tea. Do you? Well, it is good!", ["i like tea", "do you well it is good"]),
    ("No punctuation at all", ["no punctuation at all"]),
    ("I like tea very much. Yes.", ["i like tea very much yes"]),
    ("Yes.", ["yes"]),
    ("...", []),
    ("", []),
    ("When I was a child, I lived near the sea, which was nice.",
     ["when i was a child i lived near the sea", "which was nice"]),
    ("one two three four five six seven eight nine ten one two three",
     ["one two three four five six seven", "eight nine ten one two three"]),
])
def test_split_text(text, pieces):
    assert split_text(text) == [piece.split() for piece in pieces]


def test_split_text_keeps_every_word_in_order():
    rng = np.random.default_rng(0)
    for _ in range(200):
        words = [f"w{'abcdefghij'[i % 10]}" for i in range(rng.integers(1, 60))]
        marks = rng.choice(["", "", "", ",", "."], len(words))
        pieces = split_text(" ".join(w + m for w, m in zip(words, marks)))
        assert [w for piece in pieces for w in piece] == words
        assert max(map(len, pieces)) <= scorer_module.MAX_WORDS + scorer_module.MIN_WORDS - 1
        assert len(pieces) == 1 or min(map(len, pieces)) >= scorer_module.MIN_WORDS


class _Encoder:
    """Returns the prepared probabilities for whichever part of the recording it is given."""

    vocab = VOCAB

    def __init__(self, logp):
        self.logp, self.position = logp, 0

    def __call__(self, audio):
        n = len(audio) // 160 - 1  # like the real encoder: a frame less than the clock
        part = self.logp[self.position:self.position + n]
        self.position += len(audio) // 160
        return part


class _Model:
    """Scores every phone by its own probability; remembers what it was given."""

    def predict(self, tables):
        self.tables = tables
        out = []
        for t in tables:
            phones = 100 * np.exp(t.measures[:, OWN])
            words = np.array([phones[t.word == w].mean() for w in range(t.word[-1] + 1)])
            out.append(Prediction(np.full(len(ASPECTS), phones.mean()), words, phones))
        return out


@pytest.fixture
def recording(tmp_path, monkeypatch):
    """"Cat see" pause "xyzzy tea tea" - with TEA said as "dee" the second time."""
    path = tmp_path / "cmudict.dict"
    path.write_text("cat K AE1 T\nsee S IY1\ntea T IY1\num AH1 M\nuh AH1\n", encoding="utf-8")
    logp = spoken(("[SIL]", 20), ("K", 10), ("AE", 10), ("T", 10), ("S", 10), ("IY", 10),
                  ("[SIL]", 60), ("B", 10), ("OW", 10), ("T", 10), ("IY", 10), ("D", 10), ("IY", 10),
                  ("[SIL]", 20))
    monkeypatch.setattr(scorer_module, "speech_segments", lambda audio: [(0.2, 0.7), (1.3, 1.9)])
    scorer = PronunciationScorer(_Encoder(logp), _Model(), Lexicon(path))
    return scorer, np.zeros(len(logp) * 160, np.float32)


@pytest.mark.parametrize("window_s", [12.0, 1.0])
def test_scorer_reports_every_word(recording, monkeypatch, window_s):
    monkeypatch.setattr(scorer_module, "MAX_SECONDS", window_s)
    scorer, audio = recording
    result = scorer.score(audio, "Cat, see xyzzy tea tea.")
    assert [(w.word, w.start, w.end) for w in result.words] == [
        ("cat", 0.2, 0.5), ("see", 0.5, 0.7), ("xyzzy", 1.3, 1.5), ("tea", 1.5, 1.7), ("tea", 1.7, 1.9)]
    assert [w.score is None for w in result.words] == [False, False, True, False, False]
    assert result.words[3].score > 95 and result.words[4].score < 60
    assert [phone for phone, _ in result.words[4].phones] == ["T", "IY"]
    assert result.total == pytest.approx(result.phoneme_accuracy, abs=0.1)
    assert scorer.model.tables[0].measures[:, SILENCE].max() > 0  # a pause inside a sentence counts


def test_each_sentence_is_scored_on_its_own(recording, monkeypatch):
    scorer, audio = recording
    monkeypatch.setattr(scorer_module, "MIN_WORDS", 2)
    scorer.score(audio, "Cat see. Xyzzy tea tea.")
    first, second = scorer.model.tables
    assert (len(first), len(second)) == (5, 4)
    assert second.measures[0, SILENCE] == 0  # a pause between sentences is not a hesitation


def test_um_counts_as_a_pause(recording):
    scorer, audio = recording
    result = scorer.score(audio, "Cat see um, tea tea.")  # "um" is where "xyzzy" was
    assert [w.score is None for w in result.words] == [False, False, True, False, False]
    (table,) = scorer.model.tables
    assert len(table) == 9 and table.word.tolist() == [0, 0, 0, 1, 1, 2, 2, 3, 3]
    assert np.expm1(table.measures[5, SILENCE]) == pytest.approx(80)  # 60 silent frames + "um"


@pytest.mark.parametrize("transcript", ["", "xyzzy", "Um, uh."])
def test_nothing_to_score_is_an_error(recording, transcript):
    scorer, audio = recording
    with pytest.raises(ValueError, match="known pronunciation"):
        scorer.score(audio, transcript)


async def test_local_client_has_the_service_interface(recording, monkeypatch):
    scorer, audio = recording
    monkeypatch.setattr("speaking.services.local_apa.load_audio", lambda source: audio)
    client = LocalAPAClient(scorer)
    response = await client.assess_uri("answer.wav", "Cat see tea tea.")
    assert 0 < response.phoneme_accuracy < 100 and response.stress_accuracy is None
    assert [w["word"] for w in response.raw_response["words"]] == ["cat", "see", "tea", "tea"]
    with pytest.raises(ValueError, match="transcript"):
        await client.assess_uri("answer.wav")
