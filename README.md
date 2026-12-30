# Spam Email Detection

[![Tests](https://github.com/joecoder12/spam-email-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/joecoder12/spam-email-detection/actions/workflows/tests.yml)

Can a simple perceptron catch spam as well as a neural network with hidden layers?
This project trains both on the same 30,462 emails and compares them, with Naive Bayes
and Logistic Regression as reference points.

**Best result: 98.82% accuracy on 6,093 emails the model had never seen.**

## Results

| Model | Accuracy | Precision | Recall | F1 | Wrong predictions |
|---|---|---|---|---|---|
| Perceptron | 98.31% | 0.9805 | 0.9842 | 0.9823 | 103 |
| Neural network, 1 hidden layer | 98.70% | 0.9886 | 0.9842 | 0.9864 | 79 |
| **Neural network, 2 hidden layers** | **98.82%** | **0.9876** | **0.9876** | **0.9876** | **72** |
| Naive Bayes | 97.96% | 0.9774 | 0.9801 | 0.9787 | 124 |
| Logistic Regression | 98.67% | 0.9806 | 0.9918 | 0.9862 | 81 |

![Confusion matrices](results/confusion_matrices.png)

5-fold cross-validation (F1 score, mean ± standard deviation):

| Model | F1 |
|---|---|
| Perceptron | 0.9809 ± 0.0009 |
| Neural network, 1 hidden layer | 0.9864 ± 0.0013 |
| Neural network, 2 hidden layers | 0.9864 ± 0.0015 |

## What we learned

- **Hidden layers help, but only a little.** Two hidden layers cut wrong predictions from
  103 to 72 (about 30%). The two neural networks are too close to say which is better.
- **Simple models are strong here.** Logistic Regression makes only 81 mistakes and trains
  in a fraction of the time.
- **A high score is not the whole story.** For the perceptron, the words that pointed most
  strongly to a normal email included "enron" and employees' first names. It partly learned
  what one company's emails look like, so it would probably do worse on other inboxes.
- **Repeated emails did not cause the high score.** 366 test emails become identical to a
  training email once numbers and links are replaced. Without them, the best model still
  gets 98.74%.

## How it works

1. **Clean:** join subject and message, then remove empty and duplicate emails (33,716 → 30,462).
2. **Normalize:** lower-case the text and replace links, email addresses and numbers with tokens.
3. **Split:** 80% for training and 20% for testing, with the same share of spam in both.
4. **Turn text into numbers:** 5,000 TF-IDF features made of single words and word pairs,
   learned from the training emails only.
5. **Train and compare** five models on the same features.

## Run it

Needs Python 3.12 or newer.

```bash
git clone https://github.com/joecoder12/spam-email-detection.git
cd spam-email-detection
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python download_data.py     # downloads the dataset (about 16 MB)
python train.py             # trains all five models
python predict.py "You have won a free prize! Click http://win.example to claim it"
```

Check the results with cross-validation (takes one to three minutes), or run the tests:

```bash
python cross_validate.py
python -m pytest
```

The numbers above come from the Linux run on GitHub Actions. On another type of computer
they can differ by a few emails: 54 words tie for the last 12 places in the 5,000-word list,
and the tie is not always broken the same way.

## Files

| File | What it does |
|---|---|
| `download_data.py` | Downloads the dataset and checks it is the right file |
| `train.py` | Trains and compares the models, saves results and charts |
| `cross_validate.py` | Runs 5-fold cross-validation |
| `predict.py` | Classifies one email |
| `spam_detector/` | Cleaning, models and evaluation code |
| `tests/` | 15 automated tests |

## Limits

- All the normal emails come from one company (Enron) and are more than 20 years old.
- Only the subject and message are used, not the sender, headers or attachments.
- Model settings were chosen once and not tuned.
- It was not tested against spam written to trick filters.

## Credits

This started as a college project by a team of three at Manipal Institute of Technology,
Bengaluru. This repository is a clean rewrite of the code that follows the method in our
project report and gives the same test results.

Dataset: Enron-Spam by V. Metsis, I. Androutsopoulos and G. Paliouras
([paper](https://www2.aueb.gr/users/ion/docs/ceas2006_paper.pdf)), in the CSV version by
[M. Wiechmann](https://github.com/MWiechmann/enron_spam_data). The emails are not included in
this repository.
