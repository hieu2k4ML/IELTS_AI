"""Grammar, vocabulary and relevance, with stand-ins for the downloaded models."""
import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    ModernBertConfig,
    ModernBertForTokenClassification,
    ModernBertModel,
    PreTrainedTokenizerFast,
)

from speaking.assess import marked
from speaking.language import disfluency, relevance, text, vocabulary
from speaking.language.grammar import (
    WORD_CHOICE,
    CheckedSentence,
    GrammarChecker,
    GrammarCorrector,
    Mistake,
    _detokenize,
    find_mistakes,
)
from speaking.language.train_disfluency import mark_abandoned, scores
from speaking.services.local_gec import LocalGECClient
from speaking.services.local_vocab import LocalVocabClient


def keep_all(sentences):
    return [[0.0] * len(s.split()) for s in sentences]


def byte_tokenizer() -> PreTrainedTokenizerFast:
    """Every byte is a token, and the space before a word belongs to the word, as in GPT-2."""
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {token: i for i, token in enumerate(["[PAD]", *alphabet])}
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]",
        model_input_names=["input_ids", "attention_mask"])


def save_tiny_model(model_class, folder) -> None:
    torch.manual_seed(0)
    model_class(ModernBertConfig(
        vocab_size=257, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, pad_token_id=0, bos_token_id=1, eos_token_id=1, cls_token_id=1,
        sep_token_id=1)).save_pretrained(folder)
    byte_tokenizer().save_pretrained(folder)


# -- Sentences ---------------------------------------------------------------
def test_sentences_for_tools_made_for_writing():
    said = "Um, I met Mr. Lee. Er... So I'm gonna, uh, go — now! OK?"
    assert text.split_sentences(said) == ["I met Mr. Lee.", "So I'm going to, go now!", "OK?"]
    assert text.split_sentences("Um. ") == text.split_sentences("") == []


def test_endless_sentences_are_cut_at_a_comma():
    words = ["word"] * 150
    words[40] = "word,"
    pieces = text.split_sentences(" ".join(words))
    assert [len(p.split()) for p in pieces] == [41, 60, 49]


def test_abandoned_words_are_left_out():
    def tagger(sentences):
        assert sentences == ["I go back to home, go back home.", "No."]
        return [[0.1, 0.9, 0.9, 0.9, 0.9, 0.1, 0.4, 0.1], [0.9]]

    said = "I go back to home, go back home. No."
    assert text.fluent_sentences(said, tagger) == ["I go back home."]


def test_every_word_has_one_position():
    sentences = ["I go, um, home", "“Yes”"]
    inputs, first = disfluency.encode(byte_tokenizer(), sentences)
    for row, (sentence, positions) in enumerate(zip(sentences, first)):
        assert len(positions) == len(sentence.split())
        starts = byte_tokenizer().batch_decode(inputs.input_ids[row, positions].unsqueeze(1))
        if sentence.isascii():
            assert starts == [w[0] for w in sentence.split()]


def test_a_word_beyond_the_limit_has_no_position():
    _, first = disfluency.encode(byte_tokenizer(), ["one two three"], max_length=5)
    assert first == [[0, 4, None]]


def test_tagger_gives_one_probability_per_word(tmp_path):
    save_tiny_model(ModernBertForTokenClassification, tmp_path)
    tagger = disfluency.DisfluencyTagger(tmp_path, device="cpu", batch_size=2)
    sentences = ["I go back home, go back home", "No", "I I see", "No"]
    together = tagger(sentences)
    assert [len(p) for p in together] == [7, 1, 3, 1]
    assert sum(together, []) == pytest.approx(
        [p for s in sentences for p in tagger([s])[0]], abs=1e-4)


@pytest.mark.parametrize("spoken, clean, abandoned", [
    ("her her room", "Her room", [True, False, False]),
    ("I go to home, go home.", "I go home.", [False, True, True, True, False, False]),
    ("so — yes", "so yes", [False, False, False]),
    ("no", "", [True]),
    ("a b", "a c", None),
])
def test_abandoned_words_are_marked_in_the_training_data(spoken, clean, abandoned):
    assert mark_abandoned(spoken, clean) == abandoned


def test_tagger_scores():
    result = scores([True, True, False, False], [True, False, True, False])
    assert result == {"precision": 0.5, "recall": 0.5, "f1": 0.5}


# -- Grammar -----------------------------------------------------------------
@pytest.mark.parametrize("said, corrected, expected", [
    ("She like tea.", "She likes tea.", [("like", "likes", "agreement")]),
    ("Yesterday I go home.", "Yesterday I went home.", [("go", "went", "tense")]),
    ("I read two book.", "I read two books.", [("book", "books", "morphology")]),
    ("I have car.", "I have a car.", [("", "a", "syntax")]),
    ("We discussed about it.", "We discussed it.", [("about", "", "syntax")]),
    ("I go there for buy food.", "I go there to buy food.", [("for", "to", "syntax")]),
    ("I did a mistake.", "I made a mistake.", [("did", "made", WORD_CHOICE)]),
    ("I'm home", "I’m home.", []),  # the recogniser chooses punctuation ...
    ("He use E-mail , ok", "He uses email, OK", [("use", "uses", "agreement")]),  # and spelling
    ("It was, like, so good.", "It was so good.", []),  # not a mistake in speech
])
def test_kinds_of_mistakes(said, corrected, expected):
    found = find_mistakes(said, corrected)
    assert [(said[m.start:m.end], m.better, m.kind) for m in found] == expected


def test_missing_word_at_the_end():
    (mistake,) = find_mistakes("I want to", "I want to go")
    assert (mistake.start, mistake.end, mistake.better) == (9, 9, "go")


@pytest.mark.parametrize("said, mistakes, shown", [
    ("She like tea.", [(4, 8, "likes")], "She [like -> likes] tea."),
    ("I like the tea.", [(7, 10, "")], "I like [the -> nothing] tea."),
    ("He go school.", [(3, 5, "goes"), (6, 6, "to")], "He [go -> goes] [+ -> to] school."),
    ("I like.", [(6, 6, "it")], "I like [+ -> it]."),
    ("Is good", [(0, 0, "It"), (7, 7, "tea")], "[+ -> It] Is good [+ -> tea]"),
])
def test_marked_mistakes(said, mistakes, shown):
    mistakes = [Mistake(*m, "syntax") for m in mistakes]
    assert marked(CheckedSentence(said, "", 3, mistakes)) == shown


def test_corrections_come_back_in_order():
    corrector = GrammarCorrector.__new__(GrammarCorrector)
    corrector.tokenizer, corrector.device = byte_tokenizer(), "cpu"
    corrector.prefix, corrector.batch_size = "fix: ", 2

    class Echo:
        def generate(self, input_ids, max_new_tokens, **_):
            assert max_new_tokens > input_ids.shape[1]
            return input_ids

    corrector.model = Echo()
    sentences = ["a longer sentence", "b", "the longest sentence of all", "cc", "ddd"]
    assert corrector(sentences) == [f"fix: {s}" for s in sentences]


def test_detokenize():
    assert _detokenize(" I ca n't , it 's 5 % !") == "I can't, it's 5%!"


def checker(corrections: dict[str, str]) -> GrammarChecker:
    def corrector(sentences):
        assert all(len(s.split()) >= 3 for s in sentences)  # short answers are left alone
        return [corrections.get(s, s) for s in sentences]

    return GrammarChecker(corrector, keep_all)


async def test_local_grammar_client():
    client = LocalGECClient(checker({
        "She like the the tea.": "She loves the tea.", "He want two book.": "He wants two books."}))
    reply = await client.correct("Yes. She like the the tea. He want two book.")
    assert (reply.token_count, reply.error_count) == (10, 3)
    assert reply.error_density == pytest.approx(30)
    # The word choice ("like" -> "loves") is reported, but it is not a grammar mistake
    assert reply.error_types == {"syntax": 1, "morphology": 1, "agreement": 1}
    assert reply.raw_response["word_choice"] == 1
    assert reply.corrected_transcript == "Yes. She loves the tea. He wants two books."
    with pytest.raises(ValueError):
        await client.correct("Um.")


# -- Vocabulary --------------------------------------------------------------
@pytest.fixture
def lists(tmp_path) -> vocabulary.WordLists:
    (tmp_path / "cefrj.csv").write_text(
        "headword,pos,CEFR\nhouse,noun,A1\nbuild,verb,A2\nlight,adjective,B1\nlight,noun,A2\n"
        "colour/color,noun,A1\n", encoding="utf-8-sig")
    (tmp_path / "octanove.csv").write_text(
        "headword,pos,CEFR\nedifice,noun,C2\nlight,noun,C1\n", encoding="utf-8-sig")
    (tmp_path / "nawl.csv").write_bytes("edifice,edifices\nélite,élites\n".encode("cp1252"))
    common = [f"filler{i}" for i in range(vocabulary.TOP)]
    (tmp_path / "en_50k.txt").write_text(
        "\n".join(f"{w} 1" for w in ["house", "build", *common, "edifice"]), encoding="utf-8")
    return vocabulary.WordLists(tmp_path)


def test_word_lists(lists):
    assert lists.level("lights", "light", "NOUN") == "A2"  # the easiest meaning
    assert lists.level("light", "light", "ADJ") == "B1"
    assert lists.level("light", "light", "VERB") == "A2"  # unknown as a verb
    assert lists.level("color", "color", "NOUN") == "A1"
    assert lists.level("xyz", "xyz", "NOUN") is None
    assert lists.rank("houses", "house") == 1 and lists.rank("xyz", "xyz") is None


def test_profile(lists):
    said = "They built two houses. Um, they built an edifice."
    result = vocabulary.profile(said, lists, keep_all)
    assert result.cefr == {"A1": 0.25, "A2": 0.5, "B1": 0, "B2": 0, "C1": 0, "C2": 0.25}
    assert result.academic == result.rare == 0.25
    assert result.advanced == {"edifice": "C2"}
    assert result.words == 8 and result.ttr is None  # too short to compare with other answers


def test_variety_does_not_depend_on_length(lists):
    words = "one two three four five six seven eight nine ten".split()
    short, long = (vocabulary.profile(" ".join(words * n), lists, keep_all) for n in (3, 12))
    assert short.ttr == pytest.approx(0.4) and long.ttr == pytest.approx(0.4)


# -- Relevance ---------------------------------------------------------------
@pytest.fixture
def relevance_model(tmp_path) -> relevance.RelevanceModel:
    save_tiny_model(ModernBertModel, tmp_path)
    return relevance.RelevanceModel(tmp_path, device="cpu")


def test_vectors_come_back_in_order(relevance_model):
    texts = ["a long text about tea", "b", "something else", "b"]
    together = relevance_model.embed(texts, batch_size=2)
    alone = np.concatenate([relevance_model.embed([t]) for t in texts])
    assert together == pytest.approx(alone, abs=1e-4)
    assert np.linalg.norm(together, axis=1) == pytest.approx(1)


def test_unrelated_answers_are_probably_off_topic():
    own, limit, other = map(relevance.off_topic_probability, (0.95, relevance.MIDPOINT, 0.7))
    assert own < 0.05 and limit == pytest.approx(0.5) and other > 0.95


def test_keyword_coverage():
    question = "Describe a city you visited. You should say why you liked the food."
    assert relevance.keywords(question) == {"city", "visit", "like", "food"}
    assert relevance.keyword_coverage(question, "We visited two cities.") == 0.5
    assert relevance.keyword_coverage("Why?", "Because.") is None


async def test_local_vocabulary_client(monkeypatch, lists, relevance_model):
    monkeypatch.setattr(vocabulary, "default_word_lists", lambda: lists)
    monkeypatch.setattr(text, "default_tagger", lambda: keep_all)
    client = LocalVocabClient(relevance_model)
    reply = await client.assess("Describe a house you like.", "They built two houses.")
    assert reply.cefr_distribution["A2"] == 0.5 and reply.topic_keyword_coverage == 0.5
    assert reply.ttr is None and reply.collocations_per_100w is None
    assert 0 <= reply.semantic_similarity_to_prompt <= 1
    with pytest.raises(ValueError):
        await client.assess("Describe a house you like.", "")


def test_subordinate_clause_ratio_requires_whole_words():
    from speaking.features.speech_features import SpeechFeatureExtractor

    ext = SpeechFeatureExtractor()
    # "has", "fast", "was", "easy" contain "as" and "different" contains "if"
    no_sub = ext.extract("She has a fast car. It was easy and different.")
    with_sub = ext.extract("She stayed home because it rained. It was easy.")
    assert no_sub["subordinate_clause_ratio"] == 0.0
    assert with_sub["subordinate_clause_ratio"] == pytest.approx(0.5)


def test_filler_ratio_handles_phrases_and_ordinary_words():
    from speaking.features.speech_features import SpeechFeatureExtractor

    ext = SpeechFeatureExtractor()
    plain = ext.extract("I like tea so much and she did well right away.")
    fillers = ext.extract("You know, I mean, um, it was, like, good.")
    assert plain["filler_ratio"] == 0.0
    assert fillers["filler_ratio"] == pytest.approx(4 / 9)


def test_assess_handles_hesitation_only_transcript(monkeypatch, capsys):
    import speaking.assess as assess_mod
    from data.schemas.speaking_sample import AudioTimingMetadata

    monkeypatch.setattr(assess_mod, "load_audio", lambda p: np.zeros(16_000, dtype=np.float32))
    monkeypatch.setattr(assess_mod, "measure_timing", lambda a: AudioTimingMetadata(2.0, 0.5, []))

    class _ASR:
        def transcribe(self, a):
            return "Um, uh."

    class _Pron:
        def score(self, a, t):
            raise ValueError("The transcript has no word with a known pronunciation.")

    monkeypatch.setattr(assess_mod, "WhisperASR", _ASR)
    monkeypatch.setattr(assess_mod, "PronunciationScorer", _Pron)
    monkeypatch.setattr(assess_mod, "GrammarChecker", lambda: checker({}))
    monkeypatch.setattr(vocabulary, "default_word_lists", lambda: {
        "level": None,
    })
    monkeypatch.setattr(assess_mod, "profile", lambda t: vocabulary.VocabularyProfile(0, None, {}, 0, 0, {}))

    assess_mod.main("dummy.wav")
    out = capsys.readouterr().out
    assert "Pronunciation: not scored" in out
    assert "Grammar: no words to check." in out
