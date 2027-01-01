"""End-to-end training and distillation on a tiny random T5. Offline: no weights are downloaded."""
import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    T5Config,
    T5ForConditionalGeneration,
    TrainingArguments,
)

from writing.model.t5_scorer import CRITERIA, T5ScorerConfig, T5WritingScorer
from writing.training.distillation import KnowledgeDistiller
from writing.training.loss import LossConfig
from writing.training.trainer import ResumableEarlyStopping, WritingDataset, WritingTrainer


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny_t5")
    words = ["<pad>", "</s>", "<unk>", "good", "bad", "essay", "score", "writing", ":", "task2"]
    tok = Tokenizer(models.Unigram([(w, -1.0) for w in words], unk_id=2))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="</s>",
                            unk_token="<unk>").save_pretrained(path)
    torch.manual_seed(0)
    T5ForConditionalGeneration(T5Config(
        vocab_size=len(words), d_model=32, d_kv=16, d_ff=64, num_layers=1, num_heads=2,
        dropout_rate=0.0, decoder_start_token_id=0, tie_word_embeddings=False,
    )).save_pretrained(path)
    return str(path)


@pytest.fixture
def scorer(model_dir):
    return T5WritingScorer(T5ScorerConfig(model_name_or_path=model_dir, device="cpu"))


def _dataset(scorer):
    essays = ["good essay " * 5, "bad essay " * 9] * 16
    labels = [dict.fromkeys(CRITERIA, 8.0), dict.fromkeys(CRITERIA, 4.0)] * 16
    return WritingDataset.from_samples(scorer, ["essay"] * 32, essays, ["task2"] * 32, labels)


def test_training_learns_and_reports_qwk(scorer, tmp_path):
    data = _dataset(scorer)
    trainer = WritingTrainer(
        scorer=scorer, loss_config=LossConfig(lambda_qwk=0.1),
        args=TrainingArguments(output_dir=str(tmp_path), num_train_epochs=15, learning_rate=1e-2,
                               per_device_train_batch_size=8, report_to="none", use_cpu=True,
                               save_strategy="no", remove_unused_columns=False, disable_tqdm=True),
        train_dataset=data, eval_dataset=data)
    before = trainer.evaluate()
    trainer.train()
    after = trainer.evaluate()
    assert {f"eval_{m}_{c}" for m in ("qwk", "mae") for c in (*CRITERIA, "overall")} <= set(after)
    assert after["eval_mae_overall"] < 0.5 < before["eval_mae_overall"]


def test_early_stopping_can_be_added_on_resume(model_dir, tmp_path):
    def run(epochs, callbacks, resume):
        scorer = T5WritingScorer(T5ScorerConfig(model_name_or_path=model_dir, device="cpu"))
        data = _dataset(scorer)
        trainer = WritingTrainer(
            scorer=scorer, callbacks=callbacks, train_dataset=data, eval_dataset=data,
            args=TrainingArguments(
                output_dir=str(tmp_path), num_train_epochs=epochs, per_device_train_batch_size=8,
                eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
                metric_for_best_model="eval_qwk_overall", greater_is_better=True,
                report_to="none", use_cpu=True, remove_unused_columns=False, disable_tqdm=True))
        trainer.train(resume_from_checkpoint=resume)
        return trainer.state.epoch

    assert run(1, [], None) == 1
    assert run(3, [ResumableEarlyStopping(5)], True) == 3


def test_saved_scorer_gives_the_same_scores(scorer, tmp_path):
    scorer.save(str(tmp_path))
    loaded = T5WritingScorer.load(
        str(tmp_path), T5ScorerConfig(model_name_or_path=str(tmp_path), device="cpu"))
    args = (["essay"], ["good essay"], ["task2"])
    a, b = scorer.score_batch(*args), loaded.score_batch(*args)
    assert all(np.allclose(a[c], b[c]) for c in CRITERIA)


def test_distillation_step_backpropagates_to_student_only(model_dir):
    teacher, student = (
        T5WritingScorer(T5ScorerConfig(model_name_or_path=model_dir, device="cpu"))
        for _ in range(2))
    enc = student.encode_input(["essay"] * 2, ["good essay", "bad essay"], ["task2"] * 2)
    targets = {c: torch.tensor([8.0, 4.0]) for c in CRITERIA}
    loss, parts = KnowledgeDistiller(teacher, student).distil_step(**enc, target_scores=targets)
    loss.backward()
    assert torch.isfinite(loss) and "kl_distil" in parts
    assert any(p.grad is not None for p in student.model.parameters())
    assert all(p.grad is None for p in teacher.model.parameters())
