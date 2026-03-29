# ML Classification Models

Production ML models for Indian name and product classification, built for audience segmentation and product categorization at scale.

These models were developed as part of a production classification system at [Xpert](https://xpert.chat), where they served real-time predictions via Flask APIs on AWS EC2. They have since been migrated to LLM-based inference (see [llm-classification](https://github.com/aritr-codes/llm-classification) — *private*), but remain the foundational ML work behind the transition.

## Models

### 1. Linguistic State Prediction
**`linguistic_V12_LSTM.ipynb`** — Multi-input CNN + Attention

Predicts the linguistic state/region of an Indian person from their name using a **3-branch architecture** that processes the full name, forename, and surname independently before fusing predictions.

**Architecture (ARCH #11):**
```
Branch 1 (Full Name)  ─── Embedding(128) → Conv1D(512, k=3, L2) → Attention → GlobalMaxPool
Branch 2 (Forename)   ─── Embedding(128) → Conv1D(512, k=3, L2) → Attention → GlobalMaxPool
Branch 3 (Surname)    ─── Embedding(128) → Conv1D(512, k=3, L2) → Attention → GlobalMaxPool
                                          ↓
                                Concatenate (1536 features)
                                          ↓
                          BatchNorm → Dropout(0.5) → Dense(512) → Softmax
```

| Detail | Value |
|--------|-------|
| **Input** | Character-level tokenization (3 separate tokenizers) |
| **Task** | Multi-class classification (Indian states) |
| **Training** | 250 epochs, batch size 128, Adam (lr=3e-5), stratified 60/20/20 split |
| **Regularization** | L2 (2e-4), Dropout (0.5), BatchNorm, Early Stopping, LR reduction |
| **Class Balancing** | `compute_class_weight()` for imbalanced state distribution |
| **Inference** | Integrated with [IndicNER](https://huggingface.co/ai4bharat/IndicNER) for name validation |

**Artifacts:** Model (`.keras`), 3 tokenizers, label encoder, packaged as `MODEL_ARTIFACTS_LSTM_ARCH11.zip`

---

### 2. Gender Classification
**`genderLSTM_U_INF_280324.ipynb`** — Bidirectional LSTM

Predicts gender from Indian names using a stacked bidirectional LSTM with character-level encoding.

**Architecture:**
```
Embedding(64) → BiLSTM(128, dropout=0.2) → BiLSTM(64, dropout=0.2) → Dense(128, relu) → Sigmoid
```

| Detail | Value |
|--------|-------|
| **Input** | Character-level tokenization, max length 26 |
| **Task** | Binary classification (male/female) |
| **Dataset** | Indian male & female name datasets |
| **Validation Accuracy** | ~84% |
| **Training** | 300 epochs, batch size 512, Adam (lr=1e-3), Early Stopping |

**Artifacts:** Model (`.h5` / `.keras`), tokenizer, label encoder, packaged as `MODEL_ARTIFACTS_GRU_ARCH.zip`

---

### 3. Product Categorization
**`BERT_ProdCatv07.ipynb`** — BERT Fine-tuning + TF-IDF Ensemble

Classifies product SKUs into a 7-level hierarchical category tree using fine-tuned BERT with TF-IDF/Random Forest as a complementary approach.

**Architecture:**
```
bert-base-uncased → Sequence Classification Head → Softmax
                                +
TF-IDF Vectorizer → Random Forest Classifier (ensemble)
                                +
Cosine Similarity → Sub-category matching
```

| Detail | Value |
|--------|-------|
| **Input** | Product names with text preprocessing (lemmatization, stopword removal) |
| **Task** | Multi-class hierarchical classification (7 category levels) |
| **Training** | 30 epochs, Adam (lr=3e-5), Early Stopping, LR reduction |
| **Inference** | BERT prediction + cosine similarity for sub-category selection |

**Artifacts:** BERT model & tokenizer, TF-IDF vectorizer, label encoder, word vectors, category tree

---

## Tech Stack

- **Framework:** TensorFlow / Keras
- **Transformers:** HuggingFace (`bert-base-uncased`, `IndicNER`)
- **NLP:** NLTK, Unidecode
- **ML:** Scikit-learn (TF-IDF, Random Forest, LabelEncoder, class weights)
- **Training Environment:** Google Colab (GPU)
- **Deployment:** Flask + EC2 *(decommissioned — migrated to LLM-based inference)*

## Project Structure

```
.
├── linguistic_V12_LSTM.ipynb      # State/language prediction (CNN + Attention)
├── genderLSTM_U_INF_280324.ipynb  # Gender classification (BiLSTM)
├── BERT_ProdCatv07.ipynb          # Product categorization (BERT + TF-IDF)
├── requirements.txt               # Python dependencies
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

Notebooks are designed to run on **Google Colab** with GPU runtime. Training datasets are loaded from Google Drive mounts within the notebooks.

## Migration Context

These models were the first generation of classification systems deployed in production. As the system scaled, they were migrated to LLM-based inference (OpenAI GPT-4o-mini with structured JSON outputs) for:

- **Reduced infrastructure overhead** — no model retraining or GPU hosting required
- **Broader coverage** — LLMs handle edge cases and naming conventions across all Indian languages without architecture changes
- **Faster iteration** — prompt updates vs. retraining cycles

The LLM-based successor retains architectural lessons from these models, including the surname-based fast-path optimization inspired by the multi-input architecture's surname branch.

## Author

**Aritra Ghosh** — [GitHub](https://github.com/aritr-codes) | [LinkedIn](https://linkedin.com/in/aritrg05)
