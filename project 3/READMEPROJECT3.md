# Project 3: Neural Network from Scratch vs. Logistic Regression

**Predicting hotel booking cancellations with a two-layer neural network written in pure NumPy.**

CS676, Pace University · Langston K. Williams

> **Status:** proposal stage (Submission 1, due Dec 4, 2026). The final submission is due Dec 18, 2026.

---

## Project Proposal

### Title and description

I will build a two-layer neural network from scratch in NumPy and test whether its hidden layer predicts hotel booking cancellations better than logistic regression. The data is the Hotel Booking Demand dataset (Antonio, Almeida & Nunes, 2019): 119,390 bookings at two Portuguese hotels from 2015 to 2017, 37% of them canceled.

The project extends my CS676 homework. Logistic regression (HW2) is a one-neuron network; adding a hidden ReLU layer lets the model learn non-linear patterns and feature interactions. Cancellations are a practical target because hotels use cancellation forecasts to set overbooking and pricing.

### Objectives and goals

The central question: **does a hidden layer beat a linear model on this data, and is it worth the extra cost?**

1. Implement a neural network in pure NumPy: forward pass, hand-derived backpropagation, He/Xavier initialization, mini-batch training, L2 regularization and early stopping.
2. Verify the implementation with a numerical gradient check and against scikit-learn's `MLPClassifier`.
3. Compare the network to logistic regression on accuracy, precision, recall, F1, ROC-AUC and training time.
4. Study how hidden-layer size (8 / 32 / 128 units) and the optimizer (SGD, Momentum, Adam) affect results.
5. Report results with 5-fold cross-validation (from HW3) rather than a single split.

### Planned approach and technologies

- **Data preparation:** drop the columns that leak the answer (`reservation_status` and its date record the cancellation itself; `assigned_room_type` is only known at check-in). Then one-hot encode 9 categorical columns and standardize 18 numeric ones, which gives 87 features. Use a stratified 70/15/15 train/validation/test split, with encoders and scaling fit on the training set only.
- **Model:** `X (87) → Linear → ReLU (32) → Linear → sigmoid`, trained on binary cross-entropy. The validation loss drives early stopping.
- **Baselines:** predicting the base rate, my NumPy logistic regression, and scikit-learn's `LogisticRegression` and `MLPClassifier` as reference points.
- **Experiments:** a hidden-size sweep, an optimizer comparison, an L2 and learning-rate search, ROC curves, and a time-based split (train on 2015–16, test on 2017) to check that results hold for future bookings.
- **Tools:** Python, NumPy (all models), pandas, matplotlib, scikit-learn (references and metric checks only), pytest. Everything runs on a laptop CPU.

### Expected outcomes

- A working, tested neural network in NumPy, with every gradient derived and checked by hand.
- Comparison tables and plots covering the models, hidden sizes, optimizers, ROC curves and loss curves.
- A cross-validated answer on whether the hidden layer is worth its roughly 14× training cost, including how it handles future bookings under the time-based split.
- A reproducible repo (README, `requirements.txt`, one command per step) and a reflection on what I learned.

### Initial work and progress

The full pipeline already runs end to end. On the test set, the NumPy network beats logistic regression by 4 points of accuracy and 11 points of recall. It also matches scikit-learn's version to within 0.003 AUC.

| Model (test set, n = 17,880) | Accuracy | Precision | Recall | F1 | ROC-AUC | Fit time (s) |
|:--|--:|--:|--:|--:|--:|--:|
| Predict base rate | 0.629 | – | 0.000 | – | 0.500 | 0 |
| Logistic regression (NumPy) | 0.814 | 0.815 | 0.644 | 0.719 | 0.888 | 0.5 |
| **Neural network, 32 hidden units (NumPy, Adam)** | **0.855** | **0.841** | **0.751** | **0.793** | **0.932** | 7.2 |
| Logistic regression (scikit-learn) | 0.811 | 0.811 | 0.639 | 0.715 | 0.889 | 0.7 |
| MLPClassifier, 32 hidden units (scikit-learn) | 0.852 | 0.838 | 0.743 | 0.788 | 0.930 | 7.5 |

![MLP loss curve](results/mlp_loss_curve.png)

- **Backprop verified:** analytic gradients match finite differences to a relative error of about 1e-10 for every weight and bias.
- **Tests pass:** the gradient check, an ROC-AUC check against scikit-learn, and an XOR test that a linear model cannot solve.
- Training and validation loss separate after about epoch 20, and early stopping picks epoch 48.

### Timeline

| Dates (2026) | Milestone |
|:--|:--|
| Dec 4 | Proposal submitted (this README + initial commits) |
| Dec 5 – Dec 11 | Experiments: hidden-size sweep, optimizers, L2/learning rate, 5-fold CV, time-based split |
| Dec 12 – Dec 16 | Final README, methodology and results write-up, reflection |
| Dec 16 | Target submission (two days of buffer) |
| Dec 18 | Final deadline |

---

## Why this project

Earlier homework built linear regression, logistic regression, cross-validation, decision trees and k-means from scratch. A neural network is the natural next step, and building backpropagation by hand is the clearest way to understand it. Hotel cancellations make a realistic test case with a real business cost attached.

## Dataset

[Hotel Booking Demand](https://www.sciencedirect.com/science/article/pii/S2352340918315191) (Antonio, Almeida & Nunes, 2019, *Data in Brief*). It is the same data as the Kaggle "Hotel booking demand" dataset; the copy used here is downloaded from the TidyTuesday mirror by `data/download_data.py`. The CSV is not committed to the repo.

## Project structure

```
project_3/
├── data/
│   └── download_data.py     # fetches hotels.csv (not committed)
├── src/
│   ├── data.py              # cleaning, stratified split, one-hot + standardize
│   ├── mlp.py               # the neural network: forward, backprop, training loop
│   ├── logreg.py            # logistic regression baseline (1 neuron)
│   ├── optimizers.py        # SGD, Momentum, Adam
│   ├── metrics.py           # accuracy, precision, recall, F1, ROC-AUC
│   └── gradient_check.py    # numerical check of backprop gradients
├── tests/test_core.py       # gradient check, AUC vs sklearn, XOR sanity test
├── notebooks/               # EDA and experiment notebooks (to come)
├── results/                 # tables and plots produced by the scripts
├── run_baselines.py         # initial experiment
└── requirements.txt
```

## How to run

```bash
cd project_3
pip install -r requirements.txt
python data/download_data.py      # ~17 MB
python -m pytest tests/ -q        # backprop gradient check + sanity tests
python run_baselines.py           # trains all models, writes results/
```

The full run takes about 20 seconds on a laptop CPU, and results are reproducible (fixed seed 42).

## Results and conclusions

*Initial results are in the proposal above. The final cross-validated results, conclusions and reflection will be added for Submission 2.*
