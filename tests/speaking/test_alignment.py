"""Lexicon and forced alignment, on hand-made phone probabilities (no model needed)."""
import numpy as np
import pytest

from speaking.audio import split_at_pauses
from speaking.pronunciation.aligner import align
from speaking.pronunciation.features import phone_table
from speaking.pronunciation.lexicon import Lexicon, split_words

PHONES = ["[SIL]", *"AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH "
          "T TH UH UW V W Y Z ZH".split(), "[UNK]", "[PAD]"]
VOCAB = {p: i for i, p in enumerate(PHONES)}
SIMILAR = {"S": "TH", "D": "T"}  # a real encoder gives sounds like the one it hears some probability


def spoken(*parts: tuple[str, int]) -> np.ndarray:
    """Log-probabilities of a recording where each phone is heard for some frames."""
    p = np.full((sum(n for _, n in parts), len(VOCAB)), 1e-4)
    t = 0
    for phone, n in parts:
        p[t:t + n, VOCAB[SIMILAR.get(phone, phone)]] = 1e-3
        p[t:t + n, VOCAB[phone]] = 1.0
        t += n
    return np.log(p / p.sum(1, keepdims=True)).astype(np.float32)


@pytest.fixture
def lexicon(tmp_path):
    path = tmp_path / "cmudict.dict"
    path.write_text("\n".join([
        "after AE1 F T ER0", "around ER0 AW1 N D", "bird B ER1 D", "car K AA1 R", "here HH IY1 R",
        "new N UW1", "red R EH1 D", "stop S T AA1 P", "the DH AH0", "the(2) DH IY0",
        "james JH EY1 M Z # name", "cat K AE1 T",
    ]), encoding="utf-8")
    return Lexicon(path)


@pytest.mark.parametrize("word, american, british", [
    ("after", "AE F T ER", "AA F T AH"),
    ("around", "ER AW N D", "AH R AW N D"),
    ("car", "K AA R", "K AA"),
    ("here", "HH IY R", "HH IH AH"),
    ("new", "N UW", "N Y UW"),
    ("stop", "S T AA P", "S T AO P"),
])
def test_british_pronunciations_are_accepted(lexicon, word, american, british):
    forms = [" ".join(p) for p in lexicon.lookup(word)]
    assert forms[0] == american and british in forms


@pytest.mark.parametrize("word, forms", [
    ("bird", ["B ER D"]),  # a stressed ER is not "ah"
    ("red", ["R EH D"]),  # R before a vowel is always pronounced
    ("the", ["DH AH", "DH IY"]),
    ("james's", ["JH EY M Z IH Z"]),
    ("cat's", ["K AE T S"]),
    ("xyzzy", []),
])
def test_lookup(lexicon, word, forms):
    assert [" ".join(p) for p in lexicon.lookup(word)] == forms


def test_split_words():
    assert split_words("It’s a well-known fact, isn't it?") == [
        "it's", "a", "well", "known", "fact", "isn't", "it"]


def test_phones_get_the_frames_where_they_are_heard():
    logp = spoken(("[SIL]", 20), ("K", 5), ("AE", 10), ("T", 6), ("[SIL]", 30), ("S", 8),
                  ("AE", 9), ("T", 5), ("[SIL]", 10))
    a = align(logp, [[("K", "AE", "T")], [("S", "AE", "T")]], VOCAB)
    assert [(p.phone, p.word, p.start, p.end) for p in a.phones] == [
        ("K", 0, 20, 25), ("AE", 0, 25, 35), ("T", 0, 35, 41),
        ("S", 1, 71, 79), ("AE", 1, 79, 88), ("T", 1, 88, 93),
    ]
    assert a.words == [(20, 41), (71, 93)]
    assert a.silence.sum() == 60 and not a.extra_speech.any()


def test_mispronounced_phone_keeps_its_time():
    # "three" said as "sree"
    a = align(spoken(("[SIL]", 10), ("S", 10), ("R", 6), ("IY", 12), ("[SIL]", 10)),
              [[("TH", "R", "IY")]], VOCAB)
    assert [(p.start, p.end) for p in a.phones] == [(10, 20), (20, 26), (26, 38)]


def test_speech_missing_from_the_transcript_is_set_aside():
    # "um" (AH M) between the two words
    a = align(spoken(("K", 8), ("AE", 10), ("T", 8), ("[SIL]", 5), ("AH", 20), ("M", 20),
                     ("[SIL]", 5), ("S", 8), ("AE", 10), ("T", 8)),
              [[("K", "AE", "T")], [("S", "AE", "T")]], VOCAB)
    assert a.words == [(0, 26), (76, 102)]
    assert np.flatnonzero(a.extra_speech).tolist() == list(range(31, 71))


def test_the_closest_pronunciation_is_used():
    forms = [("AE", "F", "T", "ER"), ("AA", "F", "T", "AH")]
    a = align(spoken(("AA", 10), ("F", 8), ("T", 6), ("AH", 9)), [forms], VOCAB)
    assert [p.phone for p in a.phones] == ["AA", "F", "T", "AH"]


def test_word_without_pronunciation_still_takes_time():
    a = align(spoken(("K", 8), ("AE", 10), ("T", 8), ("B", 10), ("OW", 15), ("S", 8), ("IY", 9)),
              [[("K", "AE", "T")], [], [("S", "IY")]], VOCAB)
    assert a.words == [(0, 26), (26, 51), (51, 68)]
    assert {p.word for p in a.phones} == {0, 2}


def test_long_transcripts_are_followed_to_the_end():
    words = [("K", "AE", "T"), ("S", "IY"), ("D", "AO", "G")] * 300
    parts = [(p, 4) for w in words for p in (*w, "[SIL]")]
    a = align(spoken(*parts), [[w] for w in words], VOCAB)
    assert len(a.phones) == 2400 and a.words[-1] == (4 * len(parts) - 16, 4 * len(parts) - 4)


def test_too_little_audio_is_an_error():
    with pytest.raises(ValueError, match="too short"):
        align(spoken(("K", 5)), [[("K", "AE", "T")]], VOCAB)


def test_phone_table():
    logp = spoken(("K", 5), ("AE", 10), ("T", 6), ("[SIL]", 30), ("S", 8), ("IY", 9))
    table = phone_table(logp, align(logp, [[("K", "AE", "T")], [("TH", "IY")]], VOCAB), VOCAB)
    assert table.word.tolist() == [0, 0, 0, 1, 1]
    assert table.logp.shape == (5, 40)
    own, margin, duration, silence, extra = table.measures.T
    assert own[1] > -0.1 and margin[1] > 5  # as expected
    assert own[3] < -5 and margin[3] < -5  # TH said as S
    assert duration == pytest.approx(np.log([5, 10, 6, 8, 9]))
    assert silence == pytest.approx([0, 0, 0, np.log(31), 0])
    assert extra == pytest.approx(0)


def test_recordings_are_cut_at_their_longest_pauses():
    speech = [(1, 5), (5.5, 9), (11, 15), (15.4, 19), (19.5, 21)]
    assert split_at_pauses(speech, 22, max_s=12) == [(0, 10), (10, 22)]
    assert split_at_pauses(speech, 22, max_s=30) == [(0, 22)]
    assert split_at_pauses([(0, 40)], 41, max_s=12) == [(0, 41)]  # nowhere to cut
    assert split_at_pauses([], 5, max_s=12) == []
