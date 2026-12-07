# SMS Spam Classification

A text-classification project that decides whether an SMS message is **spam** or **ham**
(a normal message), using classic NLP preprocessing and a Multinomial Naive Bayes classifier.

## Live demo

Try it in the browser: **https://sms-spam-classifier-fady.streamlit.app**

Type a message and the page shows the predicted label, the probability the model gives each
class, and the cleaned text it actually used. The app loads a saved copy of the trained model,
so it does not retrain when the page opens.

## What it does

1. Loads the SMS Spam Collection (5,574 labelled messages).
2. Cleans each message: lower-case, masks links / e-mails / numbers, removes punctuation.
3. Tokenises, removes English stopwords and lemmatises with NLTK (`WordNetLemmatizer`).
4. Turns the cleaned text into TF-IDF features (fitted on the training set only).
5. Trains a Multinomial Naive Bayes classifier.
6. Evaluates it on a stratified 20% held-out test set.

## Dataset

**SMS Spam Collection v.1** - Almeida, T. A., Hidalgo, J. M. G., and Yamakami, A. (2011).
*Contributions to the study of SMS spam filtering: new collection and results.*
Published on the UCI Machine Learning Repository.

- Source: <https://archive.ics.uci.edu/dataset/228/sms+spam+collection>
- Direct download: <https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip>
- Size: 5,574 messages, 4,827 ham / 747 spam (13.4% spam)
- Format: one message per line, `label<TAB>message`

The notebook downloads the dataset itself: if `data/SMSSpamCollection` is not already there, it
fetches the zip from the URL above and unzips it into `data/`, so a fresh clone runs end to end
with an internet connection.

## How to run

Python 3.10 is the version the notebook was executed with, and `requirements.txt` pins the exact
package versions that were used. Run the commands below from the repository root, so the `data/`
folder the notebook writes stays at the top level.

```bash
pip install -r requirements.txt
jupyter notebook notebooks/sms_spam_classification.ipynb
```

Then run all cells (Cell > Run All). The first run downloads the NLTK `stopwords` and `wordnet`
data packages, which needs an internet connection once.

To execute it without opening Jupyter:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/sms_spam_classification.ipynb
```

The split uses `random_state=42`, so every run produces the same numbers.

## The demo app

`app/` holds a small Streamlit app that serves this classifier.

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

- `app/spam_model.joblib` is the fitted TF-IDF vectoriser and Multinomial Naive Bayes model,
  saved after training on the same 4,455-message training split the notebook uses.
- `app/spam_text.py` holds the cleaning function, copied from the notebook so the app preprocesses
  text exactly the same way.
- `app/train_model.py` rebuilds the artifact from the raw data. It checks the test-set metrics
  against the numbers in this README and refuses to save a model that drifts from them:

```bash
python app/train_model.py
```

## Results

Measured on the held-out test set (1,114 messages; spam is the positive class):

| Metric | Score |
|---|---|
| Accuracy | 0.9686 |
| Precision | 1.0000 |
| Recall | 0.7651 |
| F1-score | 0.8669 |

Confusion matrix:

|  | predicted ham | predicted spam |
|---|---|---|
| **actual ham** | 965 | 0 |
| **actual spam** | 35 | 114 |

Reading it: the model never flagged a normal message as spam, but it let 35 of the 149 spam
messages through. Precision came out at exactly 1.0000 on this split; that is the measured value,
not a guarantee, and it moves by a few hundredths with a different random split.

Notes on the data:

- 5,574 lines are read from the file, but 5 messages contain only stopwords/punctuation and become
  empty after cleaning, so 5,569 messages are used (4,455 train / 1,114 test).
- About 50 messages start with a `"` character. The file is read with `quoting=csv.QUOTE_NONE`;
  with pandas' default quote handling those lines would be glued to the next one and rows would be
  silently lost.

## What could be improved

- Compare with Logistic Regression or a linear SVM on the same TF-IDF features; they usually catch
  more spam than Naive Bayes on this dataset.
- Tune the decision threshold (default 0.5) on a validation set if missing spam matters more than
  a false alarm.
- Lemmatise with the verb part of speech (`pos="v"`), not only the default noun tag.
- Add character n-grams (`analyzer="char_wb"`) to catch deliberate misspellings such as `freeee`
  or `pr1ze`.
- Try `class_weight="balanced"` or resampling to push recall up.
- The corpus is English and pre-2011; a modern or multilingual dataset would be needed for real use.

## Files

```
notebooks/sms_spam_classification.ipynb   the notebook, executed with all outputs saved
requirements.txt                          pinned package versions the notebook was run with
app/                                      Streamlit demo: app.py, spam_text.py, train_model.py, requirements.txt, spam_model.joblib
data/SMSSpamCollection                    raw dataset file (UCI, tab-separated), created by the notebook on first run
README.md                                 this file
```
