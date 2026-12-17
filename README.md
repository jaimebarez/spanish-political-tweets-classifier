# Spanish Political Tweets Classifier

Multiclass text classification model predicting the political party (`ciudadanos`, `podemos`, `pp`, `psoe`, `vox`) behind tweets written by Spanish politicians. Trained **from scratch** as part of the **MSc in Artificial Intelligence Applied to Software Engineering (U-tad)** — Natural Language Processing (Lab 1, v70).

## Problem Statement

- **Task:** 5-class text classification on noisy Spanish tweets (mentions, hashtags, `t.co` links, emojis, imbalanced classes).  
- **Dataset:** 208,349 labeled training tweets and 36,768 unlabeled test tweets (private Kaggle competition `plna-2026-27-tendencia-politica-en-tweets`, closed November 2026). *Data files are excluded from this repository.*  
- **Constraint:** Models trained from scratch—no pretrained transformer language models (BERT, BETO, RoBERTa) or fine-tuning. Pretrained word embeddings (`nnlm-es-dim128` via TensorFlow Hub) were used as initial weights (`trainable=True`) for the Transformer.  
- **Evaluation Metric:** **Macro F1-score** across the 5 parties, evaluated on a stratified 80/20 train/validation split (`random_state=42`):

$$\mathrm{macroF1} = \frac{1}{5} \sum_{c=1}^{5} \frac{2 P_c R_c}{P_c + R_c}$$

- **Competition Baseline Reference:** Weighted random prediction benchmark of `0.2018` (macro F1).

## Approach & Pipeline

1. **Exploratory Data Analysis (EDA):** Class balance (\~16%–25%), tweet length, `t.co` URLs, party-specific mentions/hashtags/emojis, and concatenated sentences after periods (`Estado.No`).  
2. **Text Normalization (`tweets`):** Unescapes HTML entities, normalizes `t.co` URLs/euros/dates/hours, handles inclusive `@` (`tod@s` \-\> `todxs`), splits camelCase hashtags while keeping the original hashtag and preserving Roman numerals, and keeps regional flag pairs together.  
3. **Baseline Model (Linear SVM \+ Dual TF-IDF):** Combines word TF-IDF (with bigrams, `sublinear_tf`, `min_df=1`, uncapped vocabulary) on normalized text with `char_wb` (2–5 character n-grams, `min_df=2`, `lowercase=False`) on the **raw tweet** to preserve account style, casing, and punctuation. Retrained on 100% of training data for Kaggle submission.  
4. **Transformer (from scratch \+ `nnlm-es-dim128`):** `TokenAndPositionEmbedding` \+ 2 `TransformerBlock` layers (4 heads, `ff_dim=512`, padding mask) \+ masked average pooling \+ dense head, trained with `class_weight='balanced'` and `F1Checkpoint`.  
5. **Ensemble:** Weighted blend (`80%` standardized SVM `decision_function` \+ `20%` standardized Transformer log-probabilities).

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
| Transformer (5 epochs) | `tweets` norm \+ expanded `Tokenizer` filters (\~68k vocab) | `0.7879` | Best epoch: 2 (overfits by epoch 5\) |
| Linear SVM \+ bigrams \+ `sublinear_tf` | Word TF-IDF (`min_df=1`, `C=1`) | `0.8038` |  |
| Linear SVM \+ words \+ chars (`tweets`) | Word TF-IDF \+ `char_wb` (2–5) on normalized text | `0.8218` |  |
| **Linear SVM \+ raw `char_wb` (best single model)** | **Normalized words \+ raw-tweet `char_wb` (2–5), `C=1`** | **`0.8285`** | **Strongest single model; retrained on 100% for submission** |
| **Ensemble (80% SVM / 20% Transformer)** | **Standardized decision scores \+ log-probs** | **`0.8338`** | **Selected model (complementary errors)** |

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
git clone https://github.com/<your-username>/spanish-political-tweets-classifier.git
cd spanish-political-tweets-classifier
```

2. **Create a virtual environment and install dependencies**

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

   *(In `final` or `prueba` mode, the notebook also downloads the spaCy `es_core_news_sm` model and loads `nnlm-es-dim128` from TensorFlow Hub.)*

   

3. **Add the dataset** Place `train.csv`, `test.csv`, and `sample_submission.csv` inside `lab_1_files/input/` (or configure `CARPETA_DRIVE` in Google Colab secrets).  
     
4. **Run the notebook** Open `notebooks/spanish-political-tweets-classifier-v70.ipynb` in Google Colab (GPU recommended: T4/L4/A100) or Jupyter and run all cells sequentially (`MODO_ENTREGA = "final"`, `"prueba"`, or `"rapido"`).