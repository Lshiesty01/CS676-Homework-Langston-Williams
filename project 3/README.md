# Project 3: Neural Network from Scratch vs. Logistic Regression

**Predicting hotel booking cancellations with a two-layer neural network written in pure NumPy, and testing whether its hidden layer is worth the cost.**

CS676, Pace University · Langston K. Williams · Final submission, December 2026

| Document | What's in it |
|---|---|
| [PROPOSAL.md](PROPOSAL.md) | The project proposal (Submission 1) |
| [METHODOLOGY.md](METHODOLOGY.md) | Data preparation, model math, evaluation design |
| [RESULTS.md](RESULTS.md) | Every experiment's tables, figures and conclusions |
| [REFLECTION.md](REFLECTION.md) | What I learned and the challenges |

## What this project does

It implements a neural network from scratch in NumPy: the forward pass, hand-derived backpropagation verified by a numerical gradient check, He/Xavier initialization, mini-batch training, hand-written SGD, Momentum and Adam optimizers, L2 regularization, and early stopping. It then compares the network to logistic regression (the HW2 model, which is a one-neuron network) on **119,390 real hotel bookings, predicting which ones will be canceled.**

The question: **does a hidden layer beat a linear model, and is it worth the extra cost?**

## Why I chose it

Earlier homework built linear regression, logistic regression, cross-validation, decision trees and k-means from scratch. A neural network is the natural next step, and building backpropagation by hand is the clearest way to understand it. Hotel cancellations make a realistic test case with a real business cost: hotels overbook based on how many cancellations they expect.

## Results and conclusions

| Model (test set, 17,880 bookings) | Accuracy | Recall | ROC-AUC | Train time |
|:--|--:|--:|--:|--:|
| Predict base rate | 0.629 | 0.000 | 0.500 | – |
| Logistic regression (NumPy) | 0.814 | 0.644 | 0.888 | 0.4 s |
| **Neural network, 128 hidden units (NumPy, tuned)** | **0.856** | **0.757** | **0.934** | ~15 s |

![Cross-validation: AUC and training time by model](results/cv_auc_and_time.png)

1. **The hidden layer helps.** Across 5-fold cross-validation it adds about 0.04 AUC and catches about 12 more of every 100 cancellations, consistently across folds. NumPy results match scikit-learn's to within 0.003 AUC.
2. **Size has diminishing returns.** 8 → 32 hidden units adds 0.007 AUC; 32 → 128 adds 0.002 for double the training time.
3. **The optimizer matters less than the learning rate.** At their best rates, SGD, Momentum and Adam end within 0.004 validation loss of each other; Adam is the most forgiving.
4. **Part of the gain is memorization.** A third of test rows have an exact copy in training (group bookings). On genuinely new rows the network still wins, by 0.054 AUC.
5. **On future bookings the lead disappears.** Trained on 2015–16 and tested on 2017, the tuned network scores 0.853 AUC vs. 0.857 for logistic regression. It had learned patterns specific to its training period.

**Verdict:** the network is worth its cost only with regular retraining on recent data and tuning on a time-based validation set. Logistic regression remains a strong, fast and robust baseline. The full analysis is in [RESULTS.md](RESULTS.md).

![Validation vs. 2017 AUC by model](results/timesplit.png)

## Technologies and tools

Python 3 · **NumPy** (all models, optimizers and metrics written from scratch) · pandas (loading and cleaning) · matplotlib (figures) · scikit-learn (reference models and metric checks only) · pytest.

## How to run / reproduce

```bash
cd project_3
pip install -r requirements.txt
python data/download_data.py      # fetch the dataset (~17 MB, not committed)
python -m pytest tests/ -q        # gradient check, AUC and ROC checks, XOR test
python run_eda.py                 # data summary + cancellation-rate figure   (~5 s)
python run_baselines.py           # initial comparison from the proposal      (~20 s)
python run_experiments.py         # all final experiments                     (~7 min)
python run_experiments.py cv      # ...or one part: cv | optimizers | tuning | final | timesplit
```

Everything runs on a laptop CPU with a fixed seed (42), so the tables in `results/` regenerate the same values. Training times vary by machine.

## Dataset

[Hotel Booking Demand](https://www.sciencedirect.com/science/article/pii/S2352340918315191) (Antonio, Almeida & Nunes, 2019, *Data in Brief*): bookings at a city hotel and a resort hotel in Portugal, July 2015 to August 2017, 37% canceled. It is the same data as the Kaggle "Hotel booking demand" dataset, downloaded from the TidyTuesday mirror. Three columns that reveal the outcome (`reservation_status`, `reservation_status_date`, `assigned_room_type`) are removed before modeling.

## Project structure

```
project_3/
├── README.md                # this file
├── PROPOSAL.md  METHODOLOGY.md  RESULTS.md  REFLECTION.md
├── requirements.txt
├── data/
│   └── download_data.py     # fetches hotels.csv (not committed)
├── src/
│   ├── data.py              # cleaning, splits (stratified, k-fold, time-based), encoding
│   ├── mlp.py               # the neural network: forward, backprop, training loop
│   ├── logreg.py            # logistic regression baseline (1 neuron)
│   ├── optimizers.py        # SGD, Momentum, Adam
│   ├── metrics.py           # accuracy, precision, recall, F1, ROC-AUC, ROC curve
│   ├── gradient_check.py    # numerical check of backprop gradients
│   └── plotting.py          # shared figure style and colors
├── tests/test_core.py       # 4 tests: gradients, AUC, ROC curve, XOR
├── run_eda.py               # exploratory data analysis
├── run_baselines.py         # initial experiment (proposal)
├── run_experiments.py       # final experiments: CV, optimizers, tuning, final test, time split
└── results/                 # every table (.csv + .md) and figure (.png) produced by the scripts
```
