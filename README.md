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
- [Writing Task 2: từ dữ liệu tới API](#writing-task-2-từ-dữ-liệu-tới-api)
- [Speaking: nhận dạng giọng nói và chấm phát âm](#speaking-nhận-dạng-giọng-nói-và-chấm-phát-âm)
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
| Services | DeBERTa indicators | Whisper và APA chạy trên máy; GEC, Vocab (external) |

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
│   ├── writing_task2/              # Tải, làm sạch, chia tập Task 2
│   ├── speechocean762/             # Câu đọc có điểm phát âm của 5 chuyên gia
│   ├── ami/                        # Mẫu nói tự nhiên để đo nhận dạng giọng nói
│   ├── fetch.py                    # Tải file và kiểm tra SHA-256
│   └── augmentation/
│       ├── band_balancer.py        # Cân bằng phân phối band điểm
│       ├── essay_mixer.py          # Ghép đoạn essay cao/thấp
│       └── llm_generator.py        # Sinh essay band cao bằng LLM
│
├── writing/
│   ├── baseline/                   # Baseline: length, TF-IDF, LightGBM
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
│   ├── assess.py                   # Chấm phát âm một bản ghi âm từ dòng lệnh
│   ├── asr.py                      # Nhận dạng giọng nói (Whisper, chạy trên máy)
│   ├── audio.py                    # Đọc file âm thanh, đo khoảng ngừng
│   ├── pretrained.py               # Tải các mô hình mở
│   ├── pronunciation/              # Căn từng âm với audio, train và chấm phát âm
│   ├── services/
│   │   ├── apa_client.py           # Pronunciation Assessment (+ Mock)
│   │   ├── local_apa.py            # Bản chạy trên máy, cùng giao diện với APAClient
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
├── api/                            # FastAPI + trang demo cho Writing Task 2
├── results/                        # Bảng kết quả và biểu đồ (sinh tự động)
├── .github/workflows/ci.yml        # Lint + test trên mỗi pull request
├── tests/                          # Unit tests (pytest)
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
pip install torch "transformers<5" datasets accelerate sentencepiece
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
pip install -e ".[test]"     # test cần cả torch, transformers và fastapi
python -m pytest -n auto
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

## Writing Task 2: từ dữ liệu tới API

Chạy lần lượt từ thư mục gốc:

```bash
python -m data_pipeline.writing_task2.download   # tải dữ liệu, kiểm tra SHA-256
python -m data_pipeline.writing_task2.prepare    # làm sạch, chia tập theo đề bài
python -m writing.baseline.run_baseline          # 4 baseline
python -m writing.training.run_train             # fine-tune T5 (GPU 2 GB: khoảng 1 giờ)
python -m evaluation.run_eval                    # calibration, bảng kết quả, lỗi theo band
uvicorn api.app:app --port 8000                  # API và demo tại http://localhost:8000
```

Kết quả đầy đủ: [results/writing_task2/RESULTS.md](results/writing_task2/RESULTS.md).

Tóm tắt trên tập test (1.202 bài, đề không xuất hiện khi train), điểm Overall:

| Mô hình | QWK | MAE | Lệch ≤ 0,5 band | Lệch ≤ 1,0 band |
|---|---|---|---|---|
| Luôn đoán trung bình | 0,000 | 1,10 | 34% | 60% |
| LightGBM trên feature bề mặt | 0,273 | 1,03 | 40% | 66% |
| **flan-t5-small fine-tune** (dùng trong API) | **0,566** | **0,81** | **55%** | **78%** |

Mô hình còn xa [mục tiêu](#target-metrics) và vẫn co điểm về giữa: bài có nhãn ≤ 4,5 bị chấm cao hơn khoảng 1 band, bài ≥ 8,0 bị chấm thấp hơn khoảng 1,1 band. Thí nghiệm trên bộ Kaggle: [KAGGLE.md](results/writing_task2/KAGGLE.md).

**Giới hạn cần biết trước khi dùng:**

- Nhãn do hệ thống chấm tự động Writing9 tạo ra, **không phải giám khảo IELTS**. Kết quả đo mức đồng thuận với hệ thống đó, không phải với người chấm.
- Nhãn từng tiêu chí chủ yếu nằm trong khoảng 4–9, nên mô hình gần như không thể chấm dưới 4.
- Luật "lạc đề" chưa hoạt động trong API vì các mô hình DeBERTa chưa có trọng số đã train.

Gọi API:

```bash
curl -X POST http://localhost:8000/v1/writing/task2/score \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Some people think ...", "essay": "..."}'
```

Các bước trên cũng được khai báo trong `data/dvc.yaml`. Các bước LLM-voting QC và augmentation chưa có entry point nên chưa nằm trong pipeline.

---

## Speaking: nhận dạng giọng nói và chấm phát âm

Hai bước này chạy hoàn toàn trên máy, không cần API key. Whisper chép lại lời nói, sau đó từng âm được so với cách phát âm trong từ điển (giọng Mỹ hoặc Anh đều được) để chấm điểm từng âm, từng từ và cả bài. Cần cài đầy đủ các gói (Bước 4 ở phần [Cài đặt](#cài-đặt)).

> **Chưa có band Speaking.** Kết quả là điểm phát âm 0–100, không phải band IELTS. Chưa tìm thấy dữ liệu công khai nào có điểm giám khảo cho cả bốn tiêu chí Speaking, nên bốn mô hình PR/FC/LR/GR và band tổng chưa được train.

```bash
python -m speaking.pretrained                     # tải các mô hình mở (khoảng 830 MB)
python -m data_pipeline.speechocean762.download   # tải dữ liệu có điểm phát âm (khoảng 630 MB)
python -m speaking.pronunciation.dataset          # căn từng âm với audio (GPU 2 GB: khoảng 20 phút)
python -m speaking.pronunciation.train            # train, dưới 1 phút
python -m speaking.assess answer.m4a              # chấm một bản ghi âm
```

Lệnh cuối nhận wav, mp3, m4a, webm…, không cần cài ffmpeg. Nó in ra lời nói đã chép lại, tốc độ nói, số khoảng ngừng, điểm phát âm và các từ nên luyện lại (dưới 70 điểm).

**Chấm phát âm.** Tương quan với điểm của chuyên gia, đo trên 125 người nói không có trong tập train (1 là giống hệt). Chi tiết: [PRONUNCIATION.md](results/speaking/PRONUNCIATION.md).

| Mức | Mô hình này | Một chuyên gia so với bốn người còn lại | GOPT (mô hình transformer, 2022) |
|---|---|---|---|
| Cả câu | **0,704** | 0,777 | 0,742 |
| Cả câu, chỉ người lớn | **0,834** | 0,835 | — |
| Độ trôi chảy | **0,735** | 0,768 | 0,753 |
| Từ | **0,588** | 0,707 | 0,533 |
| Âm | **0,610** | 0,679 | 0,612 |

Trong các từ bị chấm dưới 70, 64% thật sự bị chuyên gia chấm thấp (người lớn: 75%). Danh sách này bỏ sót khoảng 61% số từ phát âm sai.

**Nhận dạng giọng nói.** Tỉ lệ từ sai là 16% với nói tự nhiên (ghi âm cuộc họp) và 15% với người học đọc câu có sẵn. Chi tiết: [ASR.md](results/speaking/ASR.md).

**Giới hạn cần biết trước khi dùng:**

- Dữ liệu chấm phát âm là câu đọc sẵn của người Trung Quốc. Chưa kiểm chứng với người Việt hay với bài nói tự do.
- Điểm cho trẻ em kém tin cậy hơn nhiều so với người lớn.
- Tiếng ồn làm điểm thấp đi: thêm tiếng ồn lớn (10 dB) vào cùng bản ghi thì điểm giảm khoảng 8 trên 100. Nên ghi âm ở chỗ yên tĩnh.
- Trọng âm của từ không được chấm, vì dữ liệu gần như không có lỗi trọng âm để học.
- Whisper bỏ gần hết các tiếng "um", "uh" và đôi khi tự sửa lỗi ngữ pháp, nên bản chép lại có thể trôi chảy và đúng hơn lời nói thật.

Tạo lại hai bảng kết quả:

```bash
python -m data_pipeline.ami.sample                # mẫu nói tự nhiên (tải khoảng 120 MB)
python -m evaluation.run_asr_eval transcribe      # khoảng 1 giờ trên CPU
python -m evaluation.run_asr_eval report
python -m evaluation.run_apa_eval                 # khoảng 7 phút với GPU 2 GB
```

Nguồn: [speechocean762](https://www.openslr.org/101/) (CC BY 4.0), [AMI](https://groups.inf.ed.ac.uk/ami/corpus/) (CC BY 4.0), [Whisper](https://github.com/openai/whisper) (MIT), [Charsiu](https://github.com/lingjzhu/charsiu) (MIT), [CMUdict](https://github.com/cmusphinx/cmudict) (BSD).

---

## Target Metrics

Đây là **mục tiêu**, chưa phải kết quả đạt được.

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
A: Các microservice đánh giá phát âm, ngữ pháp và từ vựng. APA (phát âm) đã có bản chạy trên máy: `LocalAPAClient`. GEC (ngữ pháp) và Vocab (từ vựng) chưa có service thật, demo dùng Mock clients thay thế.

**Q: LLM-voting dùng để làm gì?**  
A: Kiểm định chất lượng nhãn do giáo viên chấm. Nhiều LLM chấm độc lập, kết quả so với nhãn gốc — nếu lệch quá sẽ flag để review hoặc loại khỏi tập train.

**Q: Tại sao dùng T5 thay vì GPT/Claude để chấm Writing?**  
A: T5 distilled (~290M params) inference nhanh hơn ~10×, chi phí thấp hơn nhiều, và có thể chạy on-premise. Điểm được đọc từ logits (1 forward pass) thay vì generate text.

**Q: Lỗi UnicodeEncodeError trên Windows?**  
A: Chạy với: `python -X utf8 <file>.py`
