# Lab 09: How to classify user intents and reject out-of-scope requests

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tatwan/intermediate_ml_and_nlp/blob/main/09_Intent_Rejection/09_intent_rejection.ipynb)

**CPU | API key: none | Practices: intent classification, character n-gram features, validation-tuned abstention thresholds, and out-of-scope evaluation**

## Goal

Train a 150-intent classifier on customer utterances, tune an out-of-scope rejection threshold strictly on validation data, and report in-scope accuracy alongside out-of-scope recall on one final test pass. A classifier with 92% in-scope accuracy routes all 1,000 off-topic requests to wrong intents (`0.0%` out-of-scope recall), and training `"oos"` as a 151st class catches only about a third (`32.4%`) of them.

## What you will learn

- How to show why a closed-set classifier fails silently on off-topic queries by inspecting its top probability (`predict_proba`) and forced `argmax` class on a small shop bot first.
- How to inspect raw CLINC150 JSON records and split counts (`train`, `val`, `oos_val`, `test`, `oos_test`) before transforming text into feature matrices.
- How to compare word `(1, 2)` n-grams against within-word character `(2, 5)` n-grams (`analyzer="char_wb"`) inside a scikit-learn `Pipeline` on validation data only.
- How to diagnose in-scope errors using confused intent pairs and top-3 predicted probabilities.
- How to sweep a rejection threshold `t` on validation data, choose operating points for different error costs, and evaluate the held-out test set once.
- Why training `"oos"` as a 151st class with sparse negative examples underperforms a validation-tuned threshold.

## Coming from

You already know how to fit a `TfidfVectorizer` and `LogisticRegression` pipeline and diagnose mistakes with a confusion matrix on a closed set of topics. In a deployed assistant, users also ask questions outside your supported intents, so your pipeline needs a confidence check to decide when to decline an off-topic request.

## What you will do

**Part A: Compare Word and Character N-Grams on Validation.** Start with a 5-intent shop bot to see forced off-topic predictions firsthand, inspect CLINC150 records and split sizes, and compare `word (1, 2)` against `char_wb (2, 5)` features on validation only.

**Part B: Evaluate In-Scope Accuracy and Confusions.** Score the `char_wb (2, 5)` pipeline on the `4,500` in-scope test utterances (`92.0%` accuracy), list the top confused intent pairs, and read two errors with their top-3 probabilities.

**Part C: Measure the Zero-Recall Out-of-Scope Failure.** Score all `5,500` test utterances (`4,500` in-scope + `1,000` out-of-scope) without a rejection gate (`0.0%` OOS recall, `75.2%` overall accuracy), then inspect validation confidence histograms for in-scope vs. out-of-scope queries.

**Part D: Choose a Rejection Threshold on Validation and Test Once.** Sweep `t` from `0.00` to `0.80` on validation (`3,000` in-scope + `100` `oos_val`), select `t_cautious` (`0.20`) and `t_star` (`0.55`), score test once, and inspect caught vs. high-confidence missed off-topic queries (`"read text"`).

**Part E: Compare Against a 151st Class and Recommend a Threshold.** Fit a 151-class model using the `100` `oos_train` utterances (`32.4%` OOS recall), compare it against thresholding, and write a concrete shipping policy.

**Challenge.** Two coding tasks, each with hints you open one at a time, a starter cell with `# TODO:` gaps and a check cell that prints ✅ when your result matches. In the first, you split the `t = 0.20` test results by CLINC150 domain and find that `home` is the weakest domain (`82.2%` in-scope accuracy). In the second, you train a `C = 5.0` model and see validation OOS recall rise from `74.0%` to `82.0%` at the same threshold, while `"read text"` still scores `0.990`. Worked answers are in [`solved/09_intent_rejection_solved.ipynb`](solved/09_intent_rejection_solved.ipynb).

## Checkpoints

| After | You should see |
|---|---|
| Part A | Warm-up off-topic queries routed to shop intents; `char_wb (2, 5)` with `min_df=2` beats `word (1, 2)` (`min_df=1`) on validation (`92.0%` vs `90.8%`), using `21,320` features vs `30,848` |
| Part B | `92.0%` (`0.9196`) in-scope test accuracy (`362` errors in `4,500`); top confusions `calendar -> calendar_update` (`8`) and `redeem_rewards -> rewards_balance` (`8`) |
| Part C | `0.0%` OOS recall (`75.2%` overall accuracy across `5,500` test utterances); validation median top probability `0.945` (in-scope) vs `0.110` (`oos_val`) |
| Part D | At `t = 0.20`: `90.9%` in-scope, `67.4%` OOS recall, `2.9%` false declines; at `t = 0.55`: `84.2%` in-scope, `90.8%` OOS recall, `13.3%` false declines; `"read text"` scores `0.999` for `text` |
| Part E | 151-class model scores `91.9%` in-scope accuracy and `32.4%` OOS recall |
| Challenge | Weakest domain at `t = 0.20`: `home` (`82.2%`), highest false declines: `kitchen_and_dining` (`5.1%`); `C = 5.0` lowers validation in-scope accuracy to `88.7%` and leaves `"read text"` at `0.990` |

## Before you start

- **Prerequisites:** Basic Python, NumPy/pandas tables, and scikit-learn `TfidfVectorizer` + `LogisticRegression` pipelines. Complete [Lab 00](../00_Environment_Check/README.md) first if you have not verified your environment yet.
- **API keys & runtime:** None required. Runs in seconds on CPU; on Google Colab (browser or VS Code Colab extension), keep a **CPU** runtime so you preserve GPU quota.
- **Data:** Bundled in `../data/clinc150/` (`data_full.json`, `domains.json`, `LICENSE`, **CC BY 3.0**). Diagram sources for this lab live in `resources/`.
- **Open locally:** Run `uv sync` at the repository root, open `09_Intent_Rejection/09_intent_rejection.ipynb` in VS Code or JupyterLab, select the `.venv` kernel, and run cells from the top. On Colab, click the **Open in Colab** badge above and run the Setup cell first.

## Resources

- [scikit-learn `TfidfVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html): `analyzer="char_wb"`, `ngram_range`, `min_df`, and `sublinear_tf` parameters
- [scikit-learn `LogisticRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html): multi-class probabilities (`predict_proba`) and regularization `C`
- [scikit-learn `Pipeline`](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html): chaining preprocessing and classification without data leakage
- [scikit-learn Probability Calibration (`CalibratedClassifierCV`)](https://scikit-learn.org/stable/modules/calibration.html): calibrating predicted probabilities on held-out validation folds
- [Larson et al., *An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction* (EMNLP-IJCNLP 2019)](https://aclanthology.org/D19-1131/): original CLINC150 paper and OOS evaluation protocol

Next: [Lab 10: How to build and train a model from scratch in PyTorch](../10_PyTorch_Primer/README.md). Back to [the lab list](../README.md).
