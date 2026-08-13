# IELTS AES — Automated Essay & Speaking Scoring

Hệ thống chấm điểm tự động (AES) cho **IELTS Writing** và **IELTS Speaking** với kiến trúc ML hai nhánh, calibration layer, safety rules, và evaluation pipeline tích hợp MLflow.

---

## Mục lục

- [Tổng quan](#tổng-quan)
- [Kiến trúc hệ thống](#kiến-trúc-hệ-thống)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Cài đặt](#cài-đặt)
- [Chạy nhanh](#chạy-nhanh)
- [Hướng dẫn chi tiết](#hướng-dẫn-chi-tiết)
- [Cấu hình](#cấu-hình)
- [Evaluation](#evaluation)
- [DVC Pipeline](#dvc-pipeline)
- [Target Metrics](#target-metrics)
- [Câu hỏi thường gặp](#câu-hỏi-thường-gặp)

---

## Tổng quan

Hệ thống nhận bài thi IELTS thật (essay hoặc audio) và trả ra điểm band theo đúng thang của IELTS:

```
Bài Writing  →  T5 distilled  →  TR / CC / LR / GR  →  Overall band
Bài Speaking →  40 features   →  PR / FC / LR / GR  →  Overall band
```

**Không phải chatbot.** Đây là scoring engine — input là bài làm, output là điểm số.

---

## Kiến trúc hệ thống

```
┌─────────────────── DATA PIPELINE ────────────────────────┐
│  S3 (raw) → DVC versioning → LLM-Voting QC → Augment    │
└───────────────────────────────────────────────────────────┘
          │                            │
  ┌── WRITING ──┐              ┌── SPEAKING ──┐
  │ T5 enc-dec  │              │ APA / GEC /  │
  │ ~290M param │              │ Vocab service│
  │ 4 criteria  │              │ → 40 features│
  │ 1 fwd pass  │              │ → LightGBM   │
  └─────────────┘              └──────────────┘
          │                            │
          └────────── SCORING ─────────┘
                   │ Calibration
                   │ Safety Rules
                   │ IELTS Aggregator
                   ↓
              Band Score (0–9, step 0.5)
```

### Hai nhánh chấm điểm

| | **Writing** | **Speaking** |
|--|------------|-------------|
| Model | T5 encoder-decoder distilled | LightGBM regressor × 4 |
| Input | Prompt + Essay text | Audio → transcript → features |
| Output | TR, CC, LR, GR | PR, FC, LR, GR |
| Inference | 1 forward pass (logits) | Feature extraction → predict |
| Services | DeBERTa indicators | APA, GEC, Vocab (external) |

---

## Cấu trúc thư mục

```
IELTS_AI/
│
├── data/
│   ├── dvc.yaml                    # DVC pipeline
│   └── schemas/
│       ├── writing_sample.py       # Pydantic schema cho Writing
│       └── speaking_sample.py      # Pydantic schema cho Speaking
│
├── data_pipeline/
│   ├── label_qc/
│   │   ├── llm_voter.py            # Gọi LLM chấm song song (async)
│   │   ├── vote_aggregator.py      # Tổng hợp votes, tính divergence
│   │   └── qc_filter.py            # Filter AGREE / REVIEW / REJECT
│   └── augmentation/
│       ├── band_balancer.py        # Cân bằng phân phối band điểm
│       ├── essay_mixer.py          # Ghép đoạn essay cao/thấp
│       └── llm_generator.py        # Sinh essay band cao bằng LLM
│
├── writing/
│   ├── model/
│   │   ├── t5_scorer.py            # T5 distilled → 4 criteria logits
│   │   ├── logit_extractor.py      # Đọc điểm từ score token positions
│   │   └── deberta_indicators.py   # Paragraphing, idea dev, task resp
│   ├── training/
│   │   ├── loss.py                 # MSE + differentiable QWK proxy
│   │   ├── distillation.py         # KL distillation teacher → student
│   │   └── trainer.py              # HuggingFace Trainer wrapper
│   └── inference/
│       └── writing_scorer.py       # API chấm điểm Writing
│
├── speaking/
│   ├── services/
│   │   ├── apa_client.py           # Pronunciation Assessment (+ Mock)
│   │   ├── gec_client.py           # Grammar Error Correction (+ Mock)
│   │   └── vocab_client.py         # Vocabulary/Relevance (+ Mock)
│   ├── features/
│   │   ├── feature_registry.py     # 40 features có documentation đầy đủ
│   │   ├── speech_features.py      # Fluency, grammar, discourse (local)
│   │   └── feature_extractor.py    # Orchestrate services + local features
│   └── model/
│       ├── criterion_regressors.py # 4 LightGBM models (PR/FC/LR/GR)
│       └── speaking_scorer.py      # API chấm điểm Speaking
│
├── scoring/
│   ├── calibration.py              # Isotonic regression per criterion
│   ├── safety_rules.py             # Off-topic cap, too-short, silence...
│   └── aggregator.py               # IELTS formula + round_half()
│
├── evaluation/
│   ├── metrics.py                  # QWK, Pearson, MAE, band accuracy
│   ├── mlflow_logger.py            # MLflow experiment tracking
│   └── report.py                   # Plots: confusion, calibration, dist
│
├── configs/
│   ├── writing_config.yaml         # T5 hyperparams + distillation
│   ├── speaking_config.yaml        # LightGBM hyperparams per criterion
│   └── calibration_config.yaml     # Calibration + safety thresholds
│
├── tests/                          # 47 unit tests (pytest)
├── demo_scoring.py                 # Demo không cần GPU/API keys
├── demo_speaking_async.py          # Demo Speaking với mock services
├── conftest.py                     # pytest path setup
└── pyproject.toml                  # Dependencies + tool config
```

---

## Cài đặt

### Yêu cầu

- Python ≥ 3.10
- Windows / Linux / macOS
- GPU (khuyến nghị cho Writing T5, CPU vẫn chạy được)

### Bước 1 — Clone và tạo môi trường

```bash
# Tạo virtual environment
python -m venv .venv

# Kích hoạt (Windows)
.venv\Scripts\activate

# Kích hoạt (Linux/macOS)
source .venv/bin/activate
```

### Bước 2 — Cài dependencies cơ bản

```bash
pip install pydantic numpy pandas scipy scikit-learn matplotlib seaborn \
            lightgbm mlflow httpx tenacity rich tqdm \
            pytest pytest-asyncio pytest-cov
```

### Bước 3 — Cài thêm cho Writing model (tuỳ chọn)

```bash
pip install torch transformers datasets accelerate sentencepiece
```

### Bước 4 — Cài đầy đủ từ pyproject.toml

```bash
pip install -e ".[dev]"
```

---

## Chạy nhanh

> **Windows**: Thêm `-X utf8` để tránh lỗi encoding Unicode  
> `python -X utf8 <file>.py`

### Demo scoring (không cần GPU, không cần API key)

```bash
cd d:\IELTS_AI

python -X utf8 demo_scoring.py
```

Demo này chạy 5 phần:
1. **IELTS Aggregation** — Writing Task1+Task2, Speaking Part1+2+3
2. **Safety Rules** — Off-topic cap, too-short, silence-dominated
3. **Evaluation Metrics** — QWK, MAE, ±0.5/±1.0 band accuracy
4. **Speech Feature Extraction** — 40 features từ transcript text
5. **QC Filter** — AGREE / REVIEW / REJECT theo divergence score

### Demo Speaking (mock services)

```bash
python -X utf8 demo_speaking_async.py
```

### Unit Tests

```bash
python -m pytest tests/ -v
# Expected: 47 passed ✅
```

---

## Hướng dẫn chi tiết

### 1. Chấm điểm Writing

```python
from writing.inference.writing_scorer import WritingScorer

scorer = WritingScorer(run_indicators=False)  # False = bỏ qua DeBERTa
result = scorer.score_one(
    sample_id="my_essay_001",
    prompt="Some people think universities should focus on practical skills. Discuss.",
    essay="Universities have long been debated as institutions...",
    task_type="task2",   # hoặc "task1"
)

print(result.tr)          # Task Response score (raw, pre-calibration)
print(result.cc)          # Coherence & Cohesion
print(result.lr)          # Lexical Resource
print(result.gr)          # Grammatical Range & Accuracy
print(result.raw_overall) # Mean của 4 tiêu chí
print(result.to_dict())   # Tất cả dưới dạng dict
```

### 2. Chấm điểm Speaking (mock services)

```python
import asyncio
from data.schemas.speaking_sample import SpeakingCriteriaScores, SpeakingPart, SpeakingSample
from speaking.features.feature_extractor import FeatureExtractor, FeatureExtractorConfig

async def score_speaking():
    sample = SpeakingSample(
        sample_id="spk_001",
        part=SpeakingPart.PART2,
        prompt="Describe a place you enjoy visiting.",
        transcript="I really enjoy visiting the local park near my house...",
        audio_duration_seconds=60.0,
        human_scores=SpeakingCriteriaScores(pr=6.5, fc=6.0, lr=6.5, gr=6.0),
        human_overall=6.5,
    )
    extractor = FeatureExtractor(
        config=FeatureExtractorConfig(use_mock_services=True)
    )
    features = await extractor.extract(sample)
    print(f"Extracted {len(features)} features")
    return features

asyncio.run(score_speaking())
```

### 3. IELTS Aggregation

```python
from scoring.aggregator import IELTSAggregator

# Writing: Task2 nặng gấp đôi Task1
task1 = {"tr": 5.5, "cc": 6.0, "lr": 5.5, "gr": 6.0}
task2 = {"tr": 7.0, "cc": 6.5, "lr": 7.0, "gr": 6.5}
result = IELTSAggregator.aggregate_writing(task1, task2)
print(result.band_overall)  # → 6.5

# Speaking: Part3 nặng hơn Part1
parts = {
    "part1": {"pr": 5.5, "fc": 5.0, "lr": 5.5, "gr": 5.0},
    "part2": {"pr": 6.5, "fc": 6.0, "lr": 6.0, "gr": 6.0},
    "part3": {"pr": 7.0, "fc": 7.0, "lr": 6.5, "gr": 6.5},
}
result = IELTSAggregator.aggregate_speaking(parts)
print(result.band_overall)  # → 6.0
```

### 4. Safety Rules

```python
from scoring.safety_rules import SafetyRuleEngine, DEFAULT_WRITING_RULES

engine = SafetyRuleEngine(rules=DEFAULT_WRITING_RULES)
scores = {"tr": 7.0, "cc": 7.0, "lr": 7.0, "gr": 7.0}
meta   = {"task_response_flag": "off_topic", "word_count": 300}

adjusted, applied_rules = engine.apply(scores, meta)
print(adjusted)      # {"tr": 4.0, "cc": 4.0, "lr": 4.0, "gr": 4.0}
print(applied_rules) # ["CAP:tr<=4.0:off_topic_essay", ...]
```

### 5. Evaluation Metrics

```python
import numpy as np
from evaluation.metrics import full_evaluation_report

y_true = np.array([6.0, 6.5, 7.0, 7.5, 8.0] * 40)
y_pred = np.array([6.0, 6.5, 7.0, 7.0, 8.0] * 40)

report = full_evaluation_report(y_true, y_pred, criterion_name="overall")
print(report)
# {
#   "overall_qwk":    0.97,
#   "overall_pearson": 0.98,
#   "overall_mae":    0.05,
#   "overall_acc_05": 1.00,
#   "overall_acc_10": 1.00,
# }
```

---

## Cấu hình

Tất cả hyperparameter nằm trong `configs/`:

| File | Dùng cho |
|------|----------|
| `writing_config.yaml` | T5 model size, learning rate, distillation alpha |
| `speaking_config.yaml` | LightGBM params per criterion, service URLs |
| `calibration_config.yaml` | Isotonic calibration + safety thresholds |

Thay đổi config mà không cần sửa code:

```yaml
# configs/calibration_config.yaml
safety:
  off_topic_max_score: 4.0    # Điểm trần khi essay lạc đề
  too_short_min_words: 100    # Số từ tối thiểu
  max_silence_ratio: 0.60     # Tỉ lệ im lặng tối đa Speaking
```

---

## Evaluation

### Chạy evaluation thủ công

```bash
python -m evaluation.run_eval \
    --writing-checkpoint checkpoints/writing/ \
    --speaking-checkpoint checkpoints/speaking/ \
    --split test \
    --output reports/
```

### MLflow UI

```bash
mlflow ui --port 5000
# Mở: http://localhost:5000
```

MLflow tự động log: QWK, MAE, ±0.5 accuracy, confusion matrix, calibration curve.

---

## DVC Pipeline

```bash
# Lần đầu khởi tạo
dvc init

# Kéo data từ S3
dvc pull

# Chạy toàn bộ pipeline (QC → Augment → Train → Eval)
dvc repro

# Xem metrics
dvc metrics show

# So sánh các lần chạy
dvc plots show
```

---

## Target Metrics

| Metric | Target | Ý nghĩa |
|--------|--------|---------|
| **QWK per criterion** | ≥ 0.80 | Đồng thuận với giám khảo trên từng tiêu chí |
| **QWK overall** | ≥ 0.85 | Đồng thuận trên điểm tổng |
| **±0.5 band accuracy** | ≥ 85% | Tỉ lệ dự đoán lệch ≤ 0.5 band |
| **±1.0 band accuracy** | ≥ 97% | Tỉ lệ dự đoán lệch ≤ 1.0 band |
| **MAE** | ≤ 0.40 | Sai số tuyệt đối trung bình |

---

## Câu hỏi thường gặp

**Q: Đây có phải chatbot không?**  
A: Không. Đây là scoring engine — input là bài làm, output là điểm IELTS band.

**Q: Cần GPU không?**  
A: Không bắt buộc. Demo và tests chạy hoàn toàn trên CPU. GPU cần thiết khi train T5 Writing model.

**Q: Services APA/GEC/Vocab là gì?**  
A: Các microservice đánh giá phát âm, ngữ pháp và từ vựng. Trong demo, Mock clients được dùng thay thế. Production cần deploy các service thật hoặc gọi API có sẵn.

**Q: LLM-voting dùng để làm gì?**  
A: Kiểm định chất lượng nhãn do giáo viên chấm. Nhiều LLM chấm độc lập, kết quả so với nhãn gốc — nếu lệch quá sẽ flag để review hoặc loại khỏi tập train.

**Q: Tại sao dùng T5 thay vì GPT/Claude để chấm Writing?**  
A: T5 distilled (~290M params) inference nhanh hơn ~10×, chi phí thấp hơn nhiều, và có thể chạy on-premise. Điểm được đọc từ logits (1 forward pass) thay vì generate text.

**Q: Lỗi UnicodeEncodeError trên Windows?**  
A: Chạy với: `python -X utf8 <file>.py`
