# IMDB Sentiment Analysis (RNN)

An NLP deep learning project that classifies **IMDB movie reviews** as positive or negative using **NLTK text preprocessing**, **TF-IDF vectorization**, and a **PyTorch Recurrent Neural Network (RNN)** achieving **`83.81%` accuracy**.

## Project Structure

```text
IMDB_sentiment_analysis/
├── code/
│   └── RNN_for_sentiment_analysis.ipynb   # NLP preprocessing, TF-IDF, PyTorch RNN & evaluation
├── data/
│   └── IMDB Dataset.csv                   # 50,000 labeled IMDB movie reviews
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset Overview

- **File:** `data/IMDB Dataset.csv` (`~63 MB`)
- **Records:** `50,000` movie reviews (`49,582` after dropping duplicate reviews)
- **Columns:** `review` (raw text), `sentiment` (`positive` / `negative`)
- **Missing values:** None (`0`)

## NLP & Modeling Pipeline

1. **Text Cleaning:** Lowercasing, URL removal, HTML tag stripping, and punctuation removal.
2. **NLTK Preprocessing:** Tokenization (`punkt` / `punkt_tab`), stopword filtering (`stopwords`), and stemming (`PorterStemmer`).
3. **Encoding:** `LabelEncoder` maps `sentiment` to binary labels (`0` / `1`).
4. **Vectorization:** `TfidfVectorizer(max_features=5000)` produces a `49,582 × 5,000` sparse feature matrix.
5. **PyTorch RNN (`nn.Module`):**
   - `nn.RNN(input_size=5000, hidden_size=128, num_layers=1, batch_first=True)`
   - `nn.Linear(128 → 1)` + `Sigmoid`
6. **Training Configuration:**
   - Loss: `BCELoss`
   - Optimizer: `Adam`
   - Batch size: `64` (`DataLoader`)
   - Epochs: `10`

## Results

| Metric | Value |
| --- | :---: |
| Final Train Loss (Epoch 10) | `0.0026` |
| Evaluated Samples | `39,665` |
| Correctly Classified | `33,242` |
| **Evaluation Accuracy** | **`83.81%`** |

## Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/KishaGangani/IMDB_sentiment_analysis.git
   cd IMDB_sentiment_analysis
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Open the notebook**
   ```bash
   jupyter notebook code/RNN_for_sentiment_analysis.ipynb
   ```

> **Notebook notes:**
> - Cell 1 reads `pd.read_csv("IMDB Dataset.csv")`. If running from `code/`, update that path to `../data/IMDB Dataset.csv`.
> - The notebook calls `nltk.download(...)` for `punkt`, `punkt_tab`, and `stopwords` automatically.

## Known Caveats & Future Improvements

- In the original notebook's split cell, `x_test, x_train, y_test, y_train = train_test_split(...)` swaps the train/test variable order (training on 20% and evaluating on 80%). Swapping back to `x_train, x_test` will give a standard 80/20 split.
- In `remove_sw()`, calling `text.replace(word, "")` without reassigning does not modify `text`; returning filtered joined tokens fixes stopword removal.
- Explore `nn.Embedding` + `LSTM` / `GRU` over token sequences instead of TF-IDF vectors, and report precision, recall, F1, and a confusion matrix.

## Author

- **Kisha Gangani** — [@KishaGangani](https://github.com/KishaGangani)
