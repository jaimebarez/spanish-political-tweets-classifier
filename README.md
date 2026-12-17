# Spanish Political Tweets Classifier

Multiclass text classification model predicting the political party (`ciudadanos`, `podemos`, `pp`, `psoe`, `vox`) behind tweets written by Spanish politicians. Trained **from scratch** as part of the **MSc in Artificial Intelligence Applied to Software Engineering (U-tad)** — Natural Language Processing (Lab 1, v70).

## Problem Statement

- **Task:** 5-class text classification on noisy Spanish tweets (mentions, hashtags, `t.co` links, emojis, imbalanced classes).  
- **Dataset:** 208,349 labeled training tweets and 36,768 unlabeled test tweets (private Kaggle competition `plna-2026-27-tendencia-politica-en-tweets`, closed November 2026). *Data files are excluded from this repository.*  
- **Constraint:** Models trained from scratch—no pretrained transformer language models (BERT, BETO, RoBERTa) or fine-tuning. Pretrained word embeddings (`nnlm-es-dim128` via TensorFlow Hub) were used as initial weights (`trainable=True`) for the Transformer.  
- **Evaluation Metric:** **Macro F1-score** across the 5 parties, evaluated on a stratified 80/20 train/validation split (`166,679` train / `41,670` validation, `random_state=42`):

\$\$\\mathrm{macroF1} \= \\frac{1}{5} \\sum\_{c=1}^{5} \\frac{2 P\_c R\_c}{P\_c \+ R\_c}\$\$

- **Competition Baseline Reference:** Weighted random prediction benchmark of `0.2018` (macro F1).

## Approach & Pipeline

1. **Exploratory Data Analysis (EDA):** Class balance (\~15.7%–25.0%: `psoe` 24.99%, `vox` 20.99%, `podemos` 19.81%, `pp` 18.51%, `ciudadanos` 15.70%), median tweet length (35 words, max 84), `t.co` URLs (75.3%–88.7% depending on party), party-specific mentions/hashtags/emojis, and concatenated sentences after periods (`Estado.No`, 19.0% of tweets).  
2. **Text Normalization (`tweets`):** Unescapes HTML entities, normalizes `t.co` URLs/euros/dates/hours, handles inclusive `@` (`tod@s` \-\> `todxs`), splits camelCase hashtags while keeping the original hashtag and preserving Roman numerals, and keeps regional flag pairs together.  
3. **Baseline Model (Linear SVM \+ Dual TF-IDF):** Combines word TF-IDF (with bigrams, `sublinear_tf`, `min_df=1`, uncapped vocabulary) on normalized text with `char_wb` (2–5 character n-grams, `min_df=2`, `lowercase=False`) on the **raw tweet** to preserve account style, casing, and punctuation. Produces a `(166,679, 2,298,593)` sparse matrix on the 80% training split and is retrained on 100% of training data for Kaggle submission.  
4. **Transformer (from scratch \+ `nnlm-es-dim128`):** `TokenAndPositionEmbedding` \+ 2 `TransformerBlock` layers (4 heads, `ff_dim=512`, padding mask) \+ masked average pooling \+ dense head (`9,163,205` trainable parameters, `MAX_LEN=54` preserving 99.9% of tokens, `68,399` words covering 98.8% of occurrences and 74.2% of tweets without OOV). Trained with `class_weight='balanced'`, `mixed_float16`, and `F1Checkpoint`.  
5. **Ensemble:** Weighted blend (`80%` standardized SVM `decision_function` \+ `20%` standardized Transformer log-probabilities).  
6. **Engineering & Reproducibility:** Deterministic seeds and ops, hash-based disk caching with atomic writes reducing full Colab T4 runtime from \~74 min to \~7 min on subsequent runs.

## Key Results (Validation Macro F1, 100% Data)

| Model / Configuration | Representation / Setup | Validation Macro F1 | Notes |
| :---- | :---- | :---: | :---- |
| Competition Reference | Weighted random baseline | `0.2018` | Benchmark to pass |
| Naive Bayes | Word TF-IDF (20k terms) | `0.7282` |  |
| Logistic Regression | Word TF-IDF (20k terms) | `0.7562` |  |
| Linear SVM (initial) | Word TF-IDF (20k terms) | `0.7611` |  |
| Transformer (5 epochs) | `nnlm-es-dim128`, 20k vocab | `0.7649` | `0.7567` on public Kaggle leaderboard |
| Linear SVM (uncapped words) | Word TF-IDF (`min_df=2`, no cap) | `0.7833` | Captures rare mentions & hashtags |
| Transformer (5 epochs) | `nnlm-es-dim128`, \~73k vocab (`min_freq=2`) | `0.7830` | Best epoch: 2 |
| Transformer (5 epochs) | `tweets` norm \+ expanded `Tokenizer` filters (68,399 words) | `0.7879` | Best epoch: 2 (overfits by epoch 5\) |
| Linear SVM \+ bigrams \+ `sublinear_tf` | Word TF-IDF (`min_df=1`, `C=1`) | `0.8038` |  |
| Linear SVM \+ words \+ chars (`tweets`) | Word TF-IDF \+ `char_wb` (2–5) on normalized text | `0.8218` |  |
| **Linear SVM \+ raw `char_wb` (best single model)** | **Normalized words \+ raw-tweet `char_wb` (2–5), `C=1`** | **`0.8285`** | **Strongest single model; retrained on 100% for submission** |
| **Ensemble (80% SVM / 20% Transformer)** | **Standardized decision scores \+ log-probs** | **`0.8338`** | **Selected model (`0.8382` accuracy; complementary errors)** |

### Per-Class Performance (Validation Set, `41,670` tweets)

| Party | Linear SVM F1 (`0.8285`) | Transformer F1 (`0.7879`) | Ensemble 80/20 Precision | Ensemble 80/20 Recall | Ensemble 80/20 F1 | Support |
| :---- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ciudadanos` | `0.7832` | `0.7382` | `0.8154` | `0.7678` | `0.7909` | 6,542 |
| `podemos` | `0.8533` | `0.8169` | `0.8457` | `0.8725` | `0.8589` | 8,256 |
| `pp` | `0.8016` | `0.7655` | `0.8096` | `0.8029` | `0.8063` | 7,713 |
| `psoe` | `0.8671` | `0.8308` | `0.8885` | `0.8589` | `0.8735` | 10,412 |
| `vox` | `0.8374` | `0.7880` | `0.8154` | `0.8650` | `0.8395` | 8,747 |
| **Macro Avg** | **`0.8285`** | **`0.7879`** | **`0.8349`** | **`0.8334`** | **`0.8338`** | **41,670** |

### Error Complementarity (SVM vs. Transformer on Validation)

| Group | Tweets | % of Validation | % Correct by Ensemble 80/20 |
| :---- | :---: | :---: | :---: |
| Both correct | 31,293 | 75.1% | 100.0% |
| Only SVM correct | 3,425 | 8.2% | 89.1% |
| Only Transformer correct | 1,702 | 4.1% | 30.7% |
| Both wrong | 5,250 | 12.6% | 1.2% |

Net validation accuracy increases from **83.3%** (SVM alone) and **79.2%** (Transformer alone) to **83.8%** (80/20 Ensemble).

## Project Structure

```
spanish-political-tweets-classifier/
├── README.md
├── requirements.txt
├── .gitignore
└── notebooks/
    └── spanish-political-tweets-classifier-v70.ipynb
```

## How to Run

1. **Clone the repository**

```sh
git clone https://github.com/jaimebarez/spanish-political-tweets-classifier.git
cd spanish-political-tweets-classifier
```

2. **Create a virtual environment and install dependencies**

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

   *(In `final` or `prueba` mode, the notebook requires internet access to download `nnlm-es-dim128` from TensorFlow Hub and `es_core_news_sm` for spaCy.)*

   

3. **Add the dataset** Place `train.csv`, `test.csv`, and `sample_submission.csv` inside `lab_1_files/input/` (or configure the `CARPETA_DRIVE` secret in Google Colab).  
     
4. **Run the notebook** Open `notebooks/spanish-political-tweets-classifier-v70.ipynb` in Google Colab (GPU T4 recommended) or Jupyter and run all cells sequentially.