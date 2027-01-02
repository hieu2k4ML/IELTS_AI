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
- [Speaking: phát âm, ngữ pháp, từ vựng và độ đúng đề](#speaking-phát-âm-ngữ-pháp-từ-vựng-và-độ-đúng-đề)
- [Target Metrics](#target-metrics)
- [Câu hỏi thường gặp](#câu-hỏi-thường-gặp)

---

## Tổng quan

Hệ thống có hai nhánh, chạy hoàn toàn trên máy (không cần API key ngoài):

```
Writing Task 2 → flan-t5-small + ensemble + kiểm tra lạc đề → TR / CC / LR / GR → Overall (0–9, step 0.5)
Speaking       → Whisper + phát âm + ngữ pháp + từ vựng + độ đúng đề → 38/40 đặc trưng & nhận xét chi tiết
```

- **Writing Task 2** đã có API và demo web, học từ điểm của hệ thống chấm tự động Writing9 (không phải giám khảo IELTS).
- **Speaking** hiện trả về điểm phát âm 0–100, mật độ lỗi ngữ pháp, chỉ số từ vựng và đánh giá đúng đề — **chưa trả band IELTS** vì chưa có dữ liệu công khai có nhãn giám khảo cho 4 tiêu chí.

**Không phải chatbot.** Đây là scoring engine — input là bài làm, output là điểm số và nhận xét.

---

## Kiến trúc hệ thống

```
  ┌────────── WRITING TASK 2 ──────────┐      ┌─────────── SPEAKING ───────────┐
  │ flan-t5-small (~77M) + TF-IDF/LGBM │      │ Whisper (ASR) → Charsiu (APA)  │
  │ Chọn model theo từng tiêu chí      │      │ Disfluency + BART (GEC)        │
  │ RelevanceModel (kiểm tra lạc đề)   │      │ Wordlists + RelevanceModel     │
  └─────────────────┬──────────────────┘      └───────────────┬────────────────┘
                    ↓                                         ↓
         Calibration + Safety Rules                 38/40 đặc trưng + nhận xét
         → Band Score (0–9, step 0.5)               (4 LightGBM band chưa train)
```

### Hai nhánh chấm điểm

| | **Writing Task 2** | **Speaking** |
|--|------------|-------------|
| Model | `flan-t5-small` (~77M) + `ensemble` (`tfidf`, `lgbm`, `t5`) | `Whisper`, `Charsiu`, `granite-embedding`, `gec-bart-base` (LightGBM band chưa train) |
| Input | Prompt + Essay text | Audio → transcript → 38/40 features |
| Output | TR, CC, LR, GR + Overall (0–9) | Phát âm (0–100), lỗi ngữ pháp, từ vựng, độ đúng đề |
| Inference | 1 forward pass (logits) + embedding lạc đề | Chạy hoàn toàn trên máy, không cần API key |
| Kiểm tra lạc đề | `RelevanceModel` (`granite-embedding-small`) | `RelevanceModel` (`granite-embedding-small`) |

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
│   ├── nict_jle/                   # Bài thi nói của người học, lỗi ngữ pháp đã được đánh dấu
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
│   ├── assess.py                   # Nhận xét một bản ghi âm từ dòng lệnh
│   ├── asr.py                      # Nhận dạng giọng nói (Whisper, chạy trên máy)
│   ├── audio.py                    # Đọc file âm thanh, đo khoảng ngừng
│   ├── pretrained.py               # Tải các mô hình mở
│   ├── pronunciation/              # Căn từng âm với audio, train và chấm phát âm
│   ├── language/                   # Từ nói lặp, lỗi ngữ pháp, từ vựng, độ đúng đề
│   ├── services/
│   │   ├── apa_client.py           # Pronunciation Assessment (+ Mock)
│   │   ├── gec_client.py           # Grammar Error Correction (+ Mock)
│   │   ├── vocab_client.py         # Vocabulary/Relevance (+ Mock)
│   │   └── local_{apa,gec,vocab}.py  # Bản chạy trên máy, cùng giao diện với ba client trên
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

### Bước 2 — Cài dependencies từ `pyproject.toml`

```bash
pip install -e ".[test]"     # chạy API, đánh giá và toàn bộ unit test
pip install -e ".[train]"    # thêm nếu cần fine-tune T5 Writing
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

### 1. Chấm điểm Writing Task 2

Sau khi đã chạy `run_baseline`, `run_train`, và `run_eval`:

```python
from writing.inference.task2_scorer import Task2Scorer

scorer = Task2Scorer.load_shipped()
result = scorer.score(
    prompt="Some people think universities should focus on practical skills. Discuss.",
    essay="Universities have long been debated as institutions...",
)

print(result.overall)       # Điểm Overall (0–9, step 0.5)
print(result.criteria)      # {"tr": ..., "cc": ..., "lr": ..., "gr": ...}
print(result.applied_rules) # Các luật an toàn đã kích hoạt (nếu có)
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

### 5. Evaluation Metrics (ví dụ minh hoạ với dữ liệu giả)

```python
import numpy as np
from evaluation.metrics import full_evaluation_report

y_true = np.array([6.0, 6.5, 7.0, 7.5, 8.0] * 40)
y_pred = np.array([6.0, 6.5, 7.0, 7.0, 8.0] * 40)

report = full_evaluation_report(y_true, y_pred, criterion_name="overall")
print(report)  # kết quả trên mảng mẫu ở trên, không phải kết quả của mô hình thật
```

---

## Cấu hình

| File | Trạng thái |
|------|------------|
| `configs/writing_task2_config.yaml` | Được `writing/training/run_train.py` đọc khi train T5 |
| `configs/writing_config.yaml`, `speaking_config.yaml`, `calibration_config.yaml` | File tham khảo ban đầu, chưa được mã chạy thực tế đọc |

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
| flan-t5-small fine-tune | 0,566 | 0,81 | 55% | 78% |
| **Chọn theo từng tiêu chí + luật an toàn** (dùng trong API) | **0,568** | **0,80** | **56%** | **78%** |

API chọn mô hình theo từng tiêu chí trên tập `val` (`TR`/`CC`: ensemble + isotonic; `LR`/`GR`: `flan-t5-small`), sau đó áp cùng bộ luật an toàn (`OffTopicCapRule`, `PartialTaskCapRule`, `TooShortWritingRule`, `RepetitionCapRule`) như trong bảng đánh giá. Mô hình còn xa [mục tiêu](#target-metrics) và vẫn co điểm về giữa: bài có nhãn ≤ 4,5 bị chấm cao hơn khoảng 0,82 band, bài ≥ 8,0 bị chấm thấp hơn khoảng 1,38 band. Thí nghiệm trên bộ Kaggle: [KAGGLE.md](results/writing_task2/KAGGLE.md).

**Giới hạn cần biết trước khi dùng:**

- Nhãn do hệ thống chấm tự động Writing9 tạo ra, **không phải giám khảo IELTS**. Kết quả đo mức đồng thuận với hệ thống đó, không phải với người chấm.
- Nhãn từng tiêu chí chủ yếu nằm trong khoảng 4–9, nên mô hình gần như không thể chấm dưới 4.
- T5 cắt bỏ phần sau 512 token (5,9% số bài trên tập `test`, 16,1% trên tập `external`).
- Kiểm tra lạc đề dùng `granite-embedding-small` (`RelevanceModel`): bắt tốt bài lạc đề hoàn toàn (AUC 0,989 trên `test`), nhưng nếu chỉ so cả bài thì bỏ sót bài trôi chủ đề ở nửa sau (AUC 0,734); kiểm tra riêng nửa sau nâng AUC lên **0,973** (bắt 63,9% trên `test`, 0% báo nhầm).

Gọi API:

```bash
curl -X POST http://localhost:8000/v1/writing/task2/score \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Some people think ...", "essay": "..."}'
```

Hoặc chạy bằng Docker (sau khi có trọng số trong `checkpoints/`):

```bash
# Hoặc tải trọng số đã train từ Hugging Face Hub (~300 MB + 94 MB granite-embedding):
# python -m writing.pretrained download <hf_repo_id>
docker build -t ielts-aes .
docker run -p 8000:8000 -v "${PWD}/checkpoints:/app/checkpoints" ielts-aes
```

Các bước trên cũng được khai báo trong `data/dvc.yaml`. Các bước LLM-voting QC và augmentation chưa có entry point nên chưa nằm trong pipeline.

---

## Speaking: phát âm, ngữ pháp, từ vựng và độ đúng đề

Toàn bộ chạy trên máy, không cần API key. Whisper chép lại lời nói; phát âm được chấm bằng cách căn từng âm với từ điển (giọng Mỹ hoặc Anh đều được); phần ngôn ngữ tách từ nói lặp, sửa từng câu bằng BART để đếm và phân loại lỗi ngữ pháp, đo từ vựng theo các danh sách CEFR/học thuật/tần suất, và so độ đúng đề với câu hỏi. Cần cài đầy đủ các gói (Bước 2 ở phần [Cài đặt](#cài-đặt)).

> **Chưa có band Speaking.** Các con số là điểm phát âm 0–100, mật độ lỗi ngữ pháp, chỉ số từ vựng và xác suất lạc đề — **không phải band IELTS**. Chưa tìm thấy dữ liệu công khai nào có điểm giám khảo cho cả bốn tiêu chí Speaking, nên bốn mô hình PR/FC/LR/GR và band tổng chưa được train.

```bash
python -m speaking.pretrained                     # tải mô hình và danh sách từ (~1,46 GB)
python -m data_pipeline.speechocean762.download   # dữ liệu có điểm phát âm (~630 MB)
python -m data_pipeline.nict_jle.download         # dữ liệu thi nói có sửa ngữ pháp (~7 MB)
python -m speaking.pronunciation.dataset          # căn từng âm với audio (GPU 2 GB: ~20 phút)
python -m speaking.pronunciation.train            # train chấm phát âm (< 1 phút)
python -m speaking.language.train_disfluency      # train lọc từ nói lặp (GPU 2 GB: ~50 phút)
python -m speaking.assess answer.m4a "Describe a place you enjoy visiting."
```

Lệnh cuối nhận wav, mp3, m4a, webm…, không cần cài ffmpeg; phần câu hỏi có thể bỏ qua. Nó in ra lời nói đã chép lại, tốc độ nói, số khoảng ngừng, điểm phát âm, số từ lặp/nói lại, gợi ý sửa ngữ pháp, phân bố từ vựng CEFR và đánh giá đúng đề. Khi dùng `FeatureExtractor` với `LocalAPAClient`, `LocalGECClient`, `LocalVocabClient` và `WhisperASR`, hệ thống trích được **38/40 đặc trưng** (`stress_accuracy` và `collocations_per_100w` để trống/`NaN`).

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

**Ngữ pháp, từ vựng và độ đúng đề.** Đánh giá trên bộ NICT JLE (167 bài có sửa lỗi bằng tay cho ngữ pháp, 1.243 người học cho tương quan trình độ 1–9, 604 cặp câu hỏi/trả lời nói) và 300 bài luận Writing Task 2. Chi tiết: [LANGUAGE.md](results/speaking/LANGUAGE.md).

| Phần | Kết quả chính |
|---|---|
| Ngữ pháp (`gec-bart-base`) | Tương quan số lỗi/100 từ với người chấm: **0,85** [0,79; 0,90] khi bỏ từ lặp bằng tay, **0,84** [0,79; 0,89] khi bỏ tự động, **0,72** [0,60; 0,81] nếu để nguyên. Precision 64%, recall 54%; với người bản ngữ: 3,0 gợi ý/100 từ. |
| Lọc từ nói lặp (`disfluency.py`) | F1 **0,92** (precision 96%, recall 89%) trên 167 bài để dành. |
| Ngữ pháp trên lời Whisper (AMI) | 2,7 lỗi/100 từ trên lời thật và **2,5** trên bản chép của Whisper (72 đoạn nói trôi chảy). |
| Độ đúng đề (`granite-embedding`) | Nói: AUC **0,982**, phân biệt đúng **93%**, báo nhầm **7%** (đếm từ khoá: AUC 0,930). Writing Task 2: AUC **0,990**, đúng **97%**, báo nhầm **2%**. |
| Từ vựng & trình độ (200 từ đầu) | `mean_sentence_length`: **0,53**; `gec_error_density`: **−0,49**; `ttr`: **0,37**. Các tỉ lệ theo danh sách từ yếu (`cefr_b2_plus_ratio` 0,16, `rare_word_ratio` 0,13, `academic_word_ratio` 0,02). Ridge gộp: ngữ pháp 0,44, từ vựng 0,31, cả hai 0,54, mọi feature từ text **0,71** (tổng số từ cả bài thi: 0,78). |

**Giới hạn cần biết trước khi dùng:**

- Dữ liệu phát âm là câu đọc sẵn của người Trung Quốc; dữ liệu ngữ pháp/trình độ là lời nói do người gõ lại của người Nhật trên thang 1–9. Cả hai đều **chưa kiểm chứng với người Việt**.
- Điểm phát âm cho trẻ em kém tin cậy hơn nhiều so với người lớn.
- Tiếng ồn làm điểm phát âm thấp đi: thêm tiếng ồn lớn (10 dB) vào cùng bản ghi thì điểm giảm khoảng 8 trên 100. Nên ghi âm ở chỗ yên tĩnh.
- Trọng âm của từ (`stress_accuracy`) và cụm từ cố định (`collocations_per_100w`) chưa đo được (`NaN`).
- Gợi ý ngữ pháp không phải lúc nào cũng đúng (kể cả với người bản ngữ vẫn có 3,0 gợi ý/100 từ); độ tin cậy giảm khi câu trả lời ngắn (tương quan 0,55 ở 50 từ, 0,71 ở 200 từ, 0,85 cả bài). Các tỉ lệ từng loại lỗi gần như không tự phân biệt được trình độ.
- Các chỉ số từ vựng theo danh sách từ (CEFR B2+, học thuật, từ hiếm) tương quan yếu với trình độ trong dữ liệu nói tự nhiên này.
- Whisper bỏ gần hết các tiếng "um", "uh" và đôi khi tự sửa lỗi ngữ pháp, nên bản chép lại có thể trôi chảy và đúng hơn lời nói thật. Tần suất tự sửa trên bài nói tự do của người học chưa được đo.

Tạo lại các bảng kết quả:

```bash
python -m data_pipeline.ami.sample                # mẫu nói tự nhiên (~55 MB)
python -m evaluation.run_asr_eval transcribe      # ~1 giờ trên CPU
python -m evaluation.run_asr_eval report
python -m evaluation.run_apa_eval                 # ~7 phút trên GPU 2 GB
python -m evaluation.run_language_eval run        # tải thêm gec-t5-small (233 MB), ~22 phút trên GPU 2 GB
python -m evaluation.run_language_eval report     # ~5 phút
```

Nguồn và giấy phép:
- Dữ liệu: [speechocean762](https://www.openslr.org/101/) (CC BY 4.0), [AMI](https://groups.inf.ed.ac.uk/ami/corpus/) (CC BY 4.0), [NICT JLE 4.1](https://alaginrc.nict.go.jp/nict_jle/index_E.html) (CC BY-SA 3.0; Izumi, Uchimoto & Isahara, 2004).
- Mô hình: [Whisper](https://github.com/openai/whisper) (MIT), [Charsiu](https://github.com/lingjzhu/charsiu) (MIT), [CMUdict](https://github.com/cmusphinx/cmudict) (BSD-2-Clause), [gec-bart-base](https://huggingface.co/gotutiyan/gec-bart-base) (MIT; huấn luyện từ văn bản người học chỉ dành cho nghiên cứu), [gec-t5-small](https://huggingface.co/Unbabel/gec-t5_small) (chỉ dùng để so sánh trong đánh giá), [granite-embedding-small-english-r2](https://huggingface.co/ibm-granite/granite-embedding-small-english-r2) (Apache-2.0).
- Danh sách từ: [CEFR-J 1.5](http://www.cefr-j.org/download.html) (miễn phí khi ghi nguồn: Yukio Tono, Tokyo University of Foreign Studies), [Octanove C1–C2](https://github.com/openlanguageprofiles/olp-en-cefrj) (CC BY-SA 4.0), [NAWL 1.2](https://www.newgeneralservicelist.com/) (CC BY-SA 4.0; Browne, Culligan & Phillips), [FrequencyWords `en_50k`](https://github.com/hermitdave/FrequencyWords) (CC BY-SA 4.0).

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
A: Ba phần đánh giá phát âm (APA), ngữ pháp (GEC) và từ vựng (Vocab). Cả ba đã có bản chạy trên máy: `LocalAPAClient`, `LocalGECClient`, `LocalVocabClient`. Demo vẫn dùng Mock clients để chạy được ngay mà không phải tải mô hình.

**Q: LLM-voting dùng để làm gì?**  
A: Kiểm định chất lượng nhãn do giáo viên chấm. Nhiều LLM chấm độc lập, kết quả so với nhãn gốc — nếu lệch quá sẽ flag để review hoặc loại khỏi tập train.

**Q: Tại sao dùng `flan-t5-small` thay vì GPT/Claude để chấm Writing?**  
A: `flan-t5-small` (~77M params) inference nhanh, chi phí thấp, và có thể chạy trên máy. Điểm được đọc từ logits (1 forward pass) thay vì generate text.

**Q: Lỗi UnicodeEncodeError trên Windows?**  
A: Chạy với: `python -X utf8 <file>.py`
