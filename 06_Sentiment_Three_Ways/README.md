# Lab 06: How to score sentiment with rules, classifiers, and pretrained models

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tatwan/intermediate_ml_and_nlp/blob/main/06_Sentiment_Three_Ways/06_sentiment_three_ways.ipynb)

**CPU (GPU faster) | API key: none | Practices: rule-based VADER scoring, domain linear classifiers, pretrained transformer pipelines, and calibration diagnosis**

## Goal

Score the same held-out customer reviews with three different approaches (a rule-based lexicon in VADER, a trained bigram classifier, and a pinned pretrained DistilBERT model) and explain every disagreement by the mechanism behind it. Three findings show why inspecting outputs matters: VADER sends `141` of `600` reviews into a `(-0.05, 0.05)` neutral band, the trained classifier gets `"Not bad at all for the price."` wrong because `"bad"` appears `77` times in training while `"not bad"` appears once, and DistilBERT outputs `0.99+` confidence on `11` of its `31` test errors.

## What you will learn

- How VADER rules (`negation`, intensity boosters, capitalization, and `"but"` clauses) compute polarity scores, and why choosing where the `(-0.05, 0.05)` neutral band goes shifts binary accuracy.
- How to train a bigram `TfidfVectorizer` and `LogisticRegression` `Pipeline` without leaking test data, and inspect the word weights it learns.
- How to call Hugging Face `pipeline("text-classification", model=..., revision=...)` (noting the `"sentiment-analysis"` alias), and why softmax `score` is not calibrated accuracy.
- How each method performs across Amazon, IMDb, and Yelp reviews, and how to trace hard-case disagreements back to lexicon entries, training counts, or domain limits.

## Coming from

You can already split labeled text before fitting a `TfidfVectorizer` and `LogisticRegression` `Pipeline`. Here you compare three sentiment approaches on identical held-out reviews and diagnose why each one breaks where it does.

## What you will do

**Part A: Trace VADER Rules and Neutral Thresholds.** Inspect `SentimentIntensityAnalyzer` on five everyday battery sentences first, then score `600` held-out UCI reviews and measure how assigning the `141` neutral-band predictions shifts binary accuracy.

**Part B: Train a Domain Classifier With Bigrams.** Fit unigram (`C=1.0`) and bigram (`ngram_range=(1, 2)`, `C=10.0`) pipelines strictly on the `2,400` training reviews and inspect the top positive and negative coefficients.

**Part C: Score With a Pinned Pretrained Pipeline and Check Calibration.** Load `distilbert/distilbert-base-uncased-finetuned-sst-2-english` at revision `714eb0f` via `pipeline("text-classification", ...)`, plot right vs. wrong confidence histograms, and inspect `0.99+` overconfident errors.

**Part D: Compare Accuracy by Review Source.** Break test accuracy down across Amazon (`184`), IMDb (`192`), and Yelp (`224`) reviews to test how well SST-2 movie-review weights transfer across domains.

**Part E: Explain Disagreements on Hard Cases by Mechanism.** Run all three scorers on six hard sentences (negation, sarcasm, mixed sentiment, a domain word, slang, and a double negative) and trace each miss to training counts, linear weights, or VADER lexicon ratings.

**Challenge.** Task 1 routes the `600` test reviews in `eval_df`. Policy 1 sends a review to DistilBERT when VADER is in its neutral band or disagrees with the classifier. That sends `226` reviews to DistilBERT for `93.2%` overall, and Policy 2, which also escalates uncertain classifier scores, sends `316` for `94.2%`. Task 2 scores three edge-case reviews with all three methods and traces each miss to a VADER lexicon value or a classifier weight. Each task has collapsible hints, a starter cell with `# TODO:` lines and a check cell that prints ✅ when the result matches. Worked answers are in [solved/06_sentiment_three_ways_solved.ipynb](solved/06_sentiment_three_ways_solved.ipynb).

## Checkpoints

| After | You should see |
|---|---|
| Part A | Battery `"good"` `+0.4404`, `"not good"` `-0.3412`; `141` neutral-band reviews; `85.2%` accuracy (neutral as negative) vs. `73.7%` (neutral as positive) and `88.5%` on `459` non-neutral reviews |
| Part B | Unigram (`4,558` features, `C=1.0`) `83.3%`; bigram (`21,323` features, `C=10.0`) `83.0%` |
| Part C | DistilBERT `94.8%` (`569 / 600`), `31` errors, `529` predictions at `score >= 0.99` with `11` errors (`2.1%` bin error rate; mean right `0.9942`, mean wrong `0.9401`; Brier score `0.0467` vs. `0.1237` for `TF-IDF + LR`) |
| Part D | Amazon `88.6%` / `84.2%` / `94.6%`; IMDb `81.8%` / `79.2%` / `94.8%`; Yelp `85.3%` / `85.3%` / `95.1%` (VADER / Classifier / DistilBERT) |
| Part E | VADER `3/6`, Classifier `4/6`, DistilBERT `5/6` on hard cases; `"bad"` appears `77` times (`3.9%` positive) vs. `"not bad"` once (`100.0%` positive) in training |

## Before you start

- **No API keys required.** Every scorer runs locally on CPU; a Colab T4 GPU speeds up DistilBERT inference in Part C (and GPU floating-point scores may differ in the fourth decimal place).
- **Dataset:** Uses the bundled `../data/sentiment-uci.csv` (UCI Sentiment Labelled Sentences, Kotzias et al., KDD 2015, CC BY 4.0).
- **Local (`uv`):** Run `uv sync` from the repository root, open [06_sentiment_three_ways.ipynb](06_sentiment_three_ways.ipynb), and select the `.venv` Python kernel.
- **Google Colab (browser or VS Code extension):** Click the **Open in Colab** badge above (or attach a Colab kernel in VS Code) and run the Setup cell first so it clones `data/` when needed.

## Resources

- [NLTK Sentiment Analysis (VADER) guide](https://www.nltk.org/howto/sentiment.html): `SentimentIntensityAnalyzer`, rule heuristics, and `compound` thresholds.
- [scikit-learn `TfidfVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html): `ngram_range`, `min_df`, and TF-IDF weighting.
- [scikit-learn `LogisticRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html): `C` regularization strength and `predict_proba`.
- [scikit-learn `Pipeline`](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html): fitting vectorizers and estimators without data leakage.
- [Hugging Face Text Classification guide](https://huggingface.co/docs/transformers/en/tasks/sequence_classification): canonical `"text-classification"` pipeline usage.
- [DistilBERT SST-2 model card (`714eb0f`)](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/blob/714eb0fa89d2f80546fda750413ed43d93601a13/README.md): movie-review training set, Apache 2.0 license, and documented bias/limitations.
- [UCI Sentiment Labelled Sentences (Kotzias et al., KDD 2015)](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences): dataset provenance and CC BY 4.0 license.

Next: [Lab 07: How to extract grammatical structure and phrases with spaCy and NLTK](../07_Linguistic_Structure/README.md). Back to [the lab list](../README.md).
