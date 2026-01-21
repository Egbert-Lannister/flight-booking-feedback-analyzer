# **Flight-Booking Customer Feedback Analyzer**

*A multi-aspect sentiment analysis system for collecting and analyzing customer feedback for flight-booking services.*

---

##  **1. Overview**

This project implements the coursework requirement:

> **"Customer feedback collection and analysis service of a flight-booking agent.
> It receives a user's feedback and returns statistical summaries of all feedback received so far, showing percentages of positive and negative feedback on different aspects of the service."**

The system provides:

* Multi-aspect **aspect detection** for flight-booking scenarios
* **Aspect-level sentiment analysis** combining Chinese/English Transformers & SnowNLP
* **Feedback storage** in SQLite
* **Real-time statistical summaries** (positive / negative / neutral ratios)
* **Web UI** (Flask) & **CLI interface**
* **Dataset importer** for gold-label datasets
* **Sentiment evaluation script** for model accuracy testing

---

##  **2. Features**

### **✔ Aspect Detection (Zero-shot + Keywords)**

Identifies which aspects of the flight-booking service the user is talking about, including:

* Booking flow
* Website speed
* Customer service
* Price transparency
* Flight options
* Payment
* Refund / Change
* Other

Aspect detection uses:

1. **Zero-shot NLI model**: `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`
2. **CJK-safe keyword matching**
3. **Lexicon bonus + top-K fallback** for robustness

---

### **✔ Aspect-level Sentiment Analysis**

Each detected aspect is assigned a sentiment label:

* **positive**
* **negative**
* **neutral**

Sentiment is computed using:

* `uer/roberta-base-finetuned-jd-binary-chinese` (Chinese)
* `distilbert-base-uncased-finetuned-sst-2-english` (English)
* SnowNLP (for Chinese support)
* A weighted ensemble strategy

---

### **✔ Feedback Storage**

All feedback and aspect opinions are stored in **SQLite database**:

* Table `feedback`: raw text, timestamp
* Table `aspect_opinion`: aspect label, sentiment, score, source

---

### **✔ Real-Time Summary Statistics**

After each new feedback is submitted:

* All historical aspect-opinions are aggregated
* Positive / negative / neutral percentages are computed
* Web UI displays a complete global summary

---

### **✔ Web UI (Flask)**

A minimal, clean interface for:

* Submitting feedback
* Viewing aspect-level results
* Viewing global statistics
* Viewing recent feedback history

---

### **✔ Command-Line Interface (CLI)**

Provides:

* Add feedback
* List feedback
* Compute summary
* Import dataset
* Reset database

---

### **✔ Dataset Import & Evaluation**

Supports importing CSV or JSONL datasets for testing, training or benchmarking.

An evaluation script computes **overall sentiment accuracy** on gold-label data.

---

##  **3. Project Structure**

```
.
├── run_server.py              # Safe startup (spawn mode, warmup)
├── web.py                     # Flask Web UI
├── app.py                     # CLI interface
├── aspects.py                 # Aspect detection logic
├── sentiment.py               # Sentiment analysis (multi-model)
├── analysis.py                # Aspect summary statistics
├── storage.py                 # SQLite storage layer
├── importer.py                # Dataset import (CSV/JSONL)
├── evaluate_sentiment.py      # Overall sentiment evaluation
├── static/                    # (Optional) Web assets
├── data/                      # SQLite DB (auto-created)
└── requirements.txt
```

---

##  **4. Installation**

### **1. Create environment**

```bash
python -m venv venv
source venv/bin/activate     # Windows: venv\Scripts\activate
```

### **2. Install dependencies**

```bash
pip install -r requirements.txt
```

### **3. (Optional) Prepare HuggingFace cache**

If needed, set:

```
HF_HOME=~/.cache/huggingface
```

---

##  **5. Running the Web Service**

### **Recommended (Safe Startup)**

```bash
python run_server.py
```

Then open in browser:

```
http://127.0.0.1:5000/
```

### Features on the Web UI:

* Submit new feedback
* See aspect-level predictions
* See summary statistics (all feedback so far)
* View recent feedback entries

---

##  **6. Command-Line Interface (CLI)**

### **Add a new feedback**

```bash
python app.py add "The website was fast but the payment failed twice."
```

### **List recent feedback**

```bash
python app.py list --limit 5
```

### **Show summary of all feedback**

```bash
python app.py summary
```

### **Import dataset (CSV or JSONL)**

```bash
python app.py load-dataset reviews_multi_aspect_merged_long.csv
```

### **Reset database**

```bash
python app.py reset
```

---

##  **7. Database Design**

### **Table: feedback**

| field      | type    | note                |
| ---------- | ------- | ------------------- |
| id         | INTEGER | primary key         |
| review_id  | TEXT    | external dataset ID |
| text       | TEXT    | original feedback   |
| created_at | TEXT    | UTC timestamp       |

### **Table: aspect_opinion**

| field       | type    | note                          |
| ----------- | ------- | ----------------------------- |
| id          | INTEGER | primary key                   |
| feedback_id | INTEGER | FK → feedback.id              |
| aspect      | TEXT    | aspect category               |
| sentiment   | TEXT    | positive / negative / neutral |
| score       | REAL    | confidence score              |
| source      | TEXT    | e.g., "user_auto", "gold"     |

---

##  **8. Summary Statistics Calculation**

The system aggregates all rows in `aspect_opinion` and computes:

* Total count per aspect
* Positive ratio (percentage)
* Negative ratio
* Neutral ratio

Implemented in:
**`analysis.py → compute_aspect_stats()`**

These results are displayed in the Web UI and CLI.

---

##  **9. Importing a Labeled Dataset**

### Supported formats:

* **CSV long format** (`reviews_multi_aspect_merged_long.csv`)
* **JSONL** (each line = one review object)

To import:

```bash
python app.py load-dataset path/to/dataset.csv
```

All rows will be inserted into the SQLite database according to gold labels.

---

##  **10. Sentiment Evaluation**

Run overall sentiment accuracy evaluation:

```bash
python evaluate_sentiment.py
```

This script:

1. Loads gold labels from CSV
2. Combines multi-aspect gold labels using majority voting
3. Predicts overall sentiment using the ensemble model
4. Prints accuracy:

```
Accuracy = 0.8423 (421/500)
```

You can include this result in your report.

---

##  **11. macOS / Apple Silicon Notes**

Due to known issues with **HuggingFace + PyTorch + safetensors** on macOS ARM (mmap / SIGBUS errors):

* Always start using `run_server.py`
* Ensure:

  * `TOKENIZERS_PARALLELISM=false`
  * `SAFETENSORS_FAST=0`
  * `device=-1` (force CPU)
  * **no debug mode** and **no reloader** in Flask

This project already includes all stabilizing patches.

---

##  **12. Future Work (Optional Extensions)**

* Improve phrase-level semantic matching for aspect sentiment
* Replace zero-shot with domain-finetuned aspect classifier
* Add charts/visualizations for summary statistics
* Provide REST API endpoints for batch processing
* Add multilingual support

---

##  **13. License**

This project is for coursework and academic use only.

