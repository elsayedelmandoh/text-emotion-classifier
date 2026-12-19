# Emotion Classifier

Weights & Biases: [emotion-classification-tfidf-vs-lstm](https://forge.coreweave.com/wandb/elsayedelmandoh7/emotion-classification-tfidf-vs-lstm) - the logged run.

> **Model on Hugging Face:** [elsayedelmandoh/text-emotion-classifier](https://huggingface.co/elsayedelmandoh/text-emotion-classifier) - the trained bidirectional LSTM, a model card with the run's accuracy, and the code to load it.


Three-way classification of short social-media text into negative, neutral or positive, comparing a classical TF-IDF and Naive Bayes pipeline against an LSTM on the same splits.

## Demo

Also on YouTube: [text-emotion-classifier - emotion classifier demo](https://youtu.be/FmcfYYellTQ).

## Table of Contents
* Overview
* Key Features
* Results
* Data
* Run the app
* Notebooks
* What each folder holds
* License
* Author

## Overview
* Problem: a keyword list cannot reliably score sentiment, and the dataset labels every post with one of nine emotions, so those nine have to be folded into the three classes the app answers in.
* Goal: find out whether a tuned classical pipeline or a small LSTM does better, with both trained and scored on the same splits.
* Solution: NLTK cleaning (non-alphabetic characters removed, tokenised, stopwords dropped, stemmed and lemmatised), RandomOverSampler for the class imbalance, and TF-IDF features. The baseline is Multinomial Naive Bayes with the vectoriser and classifier tuned by RandomizedSearchCV. The comparison is a bidirectional LSTM over Keras tokeniser and padded sequences: Embedding, Bidirectional, Dropout, three Dense layers, 20 epochs with Adam and categorical cross-entropy.
* Results: Naive Bayes reaches 94% on validation and 91% on test; the LSTM reaches 92% and 93%. The LSTM is two points ahead on test, and the confusion matrices show where each one loses.
* Status: a Streamlit app serves the trained Naive Bayes pipeline: a sentence in, the class and its probability out.

## Key Features
* Two models on one 70/15/15 split, so the comparison is like for like.
* Hyperparameters chosen by RandomizedSearchCV for the vectoriser and the classifier, not left at defaults.
* Class balancing with RandomOverSampler, with the before and after plots kept in results/.
* A confusion matrix and a classification report for each model on validation and on test.
* A Streamlit app that returns the predicted class with the probability behind it.
* The whole study in notebook.ipynb, plus the two earlier versions in V1/ and V2/.

## Results
| Model | Validation | Test |
| --- | --- | --- |
| TF-IDF + Multinomial Naive Bayes | 94% | 91% |
| Bidirectional LSTM | 92% | 93% |

## Data

`datasets/sentimentdataset.csv` is the Kaggle Social Media Sentiments Analysis dataset: text labelled with 9 emotions, which the notebooks map onto three classes (negative, neutral, positive). `datasets/sentimentdataset_balanced.csv` is the same data after the class balancing step. Preprocessing is NLTK: stopwords, tokenising, stemming and lemmatising.

## Run the app

The app serves the Naive Bayes pipeline in Streamlit.

```bash
cd V2/app
python -m streamlit run app.py
```

It loads `V2/models/pipeline_tfidf_nb_30_may_2023.pkl` by a relative path, so run it from inside `V2/app`. It needs streamlit, joblib, nltk, pandas, scikit-learn, seaborn and matplotlib; `requirements.txt` lists them. Screenshots of each screen are in `V2/app/`.

## Notebooks

- `notebook.ipynb` — the full study: preprocessing, the Naive Bayes pipeline, the LSTM, and the evaluation of both.
- `V1/main.ipynb` — the first version, Naive Bayes only.
- `V2/main.ipynb` — the final version, Naive Bayes only, and the notebook that produced the shipped model.
- Kaggle notebook: https://www.kaggle.com/code/elsayedelmandoh/emotion-classification-tfidf-vs-lstm — the same TF-IDF Naive Bayes and bidirectional LSTM comparison, published on Kaggle.

## What each folder holds

| Path | What it is |
| --- | --- |
| `proposal.pdf` | The project proposal |
| `Nile_University/` | Course deliverables: two-page summary, A0 poster, presentation, group photo deck, video notes; `alternate-versions/` holds the second copy of the two-page summary and of the A0 poster |
| `V1/` | First version: `main.ipynb`, `app/`, `data/`, `models/pipeline_tfidf_nb_24_may_2023.pkl` |
| `V2/` | Final version: `main.ipynb`, `main.html` export, `app/`, `data/`, `models/pipeline_tfidf_nb_30_may_2023.pkl` |
| `models/` | The trained LSTM (`model_lstm.h5`) and an earlier Naive Bayes pipeline (`pipeline_tfidf_nb.pkl`) |
| `datasets/` | The CSV data and its balanced version |
| `results/` | Confusion matrices and classification reports for both models on validation and test, plus class-balance plots |
| `info/` | Written documentation (`Documentation.docx`, `Documentation.pdf`) and the assignment brief (`sentiment-analysis.pdf`) |
| `notebook.ipynb` | The full machine learning and deep learning notebook |

The READMEs inside `V1/` and `V2/` quote the accuracy each version reported at the time (95% and 93%, Naive Bayes only); the table above is the documented result for both models.

## License

MIT. See `LICENSE`.

## Author

Developed by

* Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
