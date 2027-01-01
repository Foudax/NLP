# COVID-19 Tweet Sentiment Analysis — Assignment Project

This project follows the uploaded assignment PDF and uses the two supplied CSV files:
- `data/Corona_NLP_train.csv`
- `data/Corona_NLP_test.csv`

The notebook performs data exploration, three-class label mapping, text cleaning, stratified splitting, BiLSTM training, DistilBERT fine-tuning, evaluation, and model saving. A SimpleRNN baseline is included as an optional section.

## Dataset facts verified from the supplied files

| File | Rows | Columns |
|---|---:|---:|
| Training CSV | 41,157 | 6 |
| Test CSV | 3,798 | 6 |

After selecting `OriginalTweet` and `Sentiment`, removing missing/duplicate rows and mapping the original five categories to three:
- Positive: 18,046 (43.85%)
- Negative: 15,398 (37.41%)
- Neutral: 7,713 (18.74%)

The classes are imbalanced; Positive is the majority class.

## Recommended environment

Use **Google Colab or Kaggle with GPU enabled**, especially for DistilBERT. Python 3.10 or 3.11 is recommended. Training DistilBERT on CPU can be very slow.

## Run the notebook

1. Upload/extract this complete folder into Colab/Kaggle.
2. Open `COVID19_Sentiment_Analysis.ipynb` from this project folder.
3. Run all cells from top to bottom.
4. The notebook installs dependencies, reads the CSVs using `ISO-8859-1`, trains the neural models, evaluates them, and saves artifacts into `saved_models/`.

The optional SimpleRNN cell is switched off by default (`TRAIN_SIMPLE_RNN = False`). Change it to `True` to train the optional RNN baseline.

## Run the Streamlit application

After the notebook completes and `saved_models/` contains the trained model artifacts:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The app includes only model choices that have saved files. It displays the predicted sentiment, confidence, and class probabilities.

## Project files

```text
covid_sentiment_project/
├── COVID19_Sentiment_Analysis.ipynb
├── app.py
├── preprocessing.py
├── requirements.txt
├── README.md
├── data/
│   ├── Corona_NLP_train.csv
│   └── Corona_NLP_test.csv
└── saved_models/
```

## Important notes

- LSTM/RNN use cleaned text, the Keras Tokenizer, and padded integer sequences.
- DistilBERT uses the original tweet text and its own Hugging Face tokenizer.
- TF-IDF is not used for RNN, LSTM, or BERT.
- Model performance numbers are produced by the notebook after training. No model accuracy is fabricated or pre-filled.
- The Streamlit app cannot make predictions until the notebook has trained and saved the models.
- For submission, run the app and capture a screenshot of the working interface on your computer.
