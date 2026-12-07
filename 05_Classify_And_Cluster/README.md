# Lab 05: How to classify and cluster text with scikit-learn

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tatwan/intermediate_ml_and_nlp/blob/main/05_Classify_And_Cluster/05_classify_and_cluster.ipynb)

**CPU | API key: none | Practices: supervised text pipelines, Naive Bayes, imbalanced F1 metrics, leakage prevention, error analysis, and unsupervised k-means clustering**

## Goal

Train and compare leak-free text classification `Pipeline` models (`LogisticRegression` and `MultinomialNB`) in scikit-learn, inspect errors and class-imbalance metrics, and evaluate unsupervised `KMeans` clusters against hidden labels. Two silent preprocessing mistakes anchor this lab: fitting `TfidfVectorizer` before splitting leaks test vocabulary (`20,387` terms instead of `16,881`), and running `KMeans` on raw word counts clusters abstracts by document length (adjusted Rand index (`ARI`) drops to `0.090`) rather than topic (`ARI` `0.569` when L2-normalized).

## What you will learn

- How to isolate test data with `train_test_split` and wrap `TfidfVectorizer` and `LogisticRegression` inside a `Pipeline` fitted on training text only.
- How to read a 6×6 confusion matrix, interpret per-class precision and recall, and audit misclassified abstracts with predicted probabilities.
- How to inspect a linear classifier's highest-weight words per class to spot corpus shortcuts that fail outside Wikipedia abstracts.
- How Multinomial Naive Bayes uses Laplace smoothing (`alpha=1.0`) for unseen class words, and why `macro avg` F1 catches minority-class collapse on imbalanced splits when accuracy and `weighted avg` F1 stay high.
- How to measure vocabulary leakage when a vectorizer is fitted on test documents before splitting.
- How to cluster unlabeled TF-IDF vectors with `KMeans`, interpret low silhouette scores, evaluate clusters against held-out labels with `adjusted_rand_score`, and avoid the raw-count document-length trap.

## Coming from

You can already turn raw documents into TF-IDF vectors and compare texts by cosine similarity. Now we feed those document vectors into supervised and unsupervised scikit-learn models and test where silent preprocessing mistakes break evaluation.

## What you will do

**Part A: Fit a Leak-Free Text Classification Pipeline.** Test `TfidfVectorizer` and `LogisticRegression` directly on 12 short food and tech snippets, wrap them into a `Pipeline`, and train on a 75/25 stratified split of `3,000` DBpedia-14 abstracts (`2,250` train, `750` test).

**Part B: Diagnose Errors and Inspect Model Weights.** Plot the 6×6 test confusion matrix, read `classification_report`, audit `"Andy Adams (pseudonym)"` with `predict_proba()`, and inspect the top positive feature weights per class.

**Part C: Compare Multinomial Naive Bayes and Imbalanced Class Metrics.** Step through Laplace smoothing (`alpha=1.0`) on five short customer reviews (`"Good battery for the price."`), compare `CountVectorizer` and `TfidfVectorizer` pipelines with `MultinomialNB(alpha=1.0)` on the `2,250` / `750` DBpedia-14 split, and expose majority-class dominance on an imbalanced subset (`375` `Company` vs. `37` per other class in training) using `DummyClassifier`, plain `LogisticRegression`, and `class_weight="balanced"`.

**Part D: Measure the Vocabulary Leak.** Fit `TfidfVectorizer` on all `3,000` abstracts before splitting to measure leaked test terms (`20,387` vs. `16,881`) and see why leakage invalidates test evaluation even when accuracy barely changes.

**Part E: Cluster Normalized TF-IDF Vectors With KMeans.** Build a `3,000 × 6,798` L2-normalized TF-IDF matrix (`stop_words="english"`, `min_df=2`), sweep `k=2..10` for inertia and cosine silhouette, inspect `k=6` centroid words, and score clusters against hidden classes with `adjusted_rand_score`.

**Part F: See How Unnormalized Word Counts Cluster by Document Length.** Run `KMeans(n_clusters=6)` on unnormalized `CountVectorizer` counts and compare `ARI` (`0.090` vs. `0.569`) and cluster mean token lengths (`26.1` to `71.2` tokens).

**Challenge.** Two coding tasks, each with hints, a starter cell with `# TODO:` lines, a check cell and **Explain** questions. In Task 1 you score Part A's `pipe` and a bigram pipeline (`ngram_range=(1, 2)`, `min_df=2`) with 5-fold `cross_val_score` on `X_train` (`0.956` vs. `0.967`) and only then test the bigram pipeline once on `X_test` (`0.953`, `715 / 750`, `14,965` terms). In Task 2 you run `KMeans` on TF-IDF vectors with `norm=None` and watch `ARI` fall to `0.097`, with one cluster of `2,540` abstracts. Worked answers are in [the solved notebook](solved/05_classify_and_cluster_solved.ipynb).

## Checkpoints

| After | You should see |
|---|---|
| Setup | `Data folder: ../data` (or `data` on Colab) |
| Part A | Toy warm-up `(8, 55)` / `(4, 55)` at `0.75` accuracy; anchor baseline `16,881` training terms, `0.952` test accuracy (`714 / 750`) |
| Part B | Largest confusion `7` `Artist` abstracts predicted `WrittenWork`; `WrittenWork` precision `0.888`; `"Andy Adams (pseudonym)"` predicted `WrittenWork` (`0.344`) |
| Part C | Toy NB `"Good battery for the price."` flips from `unhappy` (`alpha=1e-10`) to `happy` (`alpha=1.0`, `0.584`); DBpedia-6 `CountVectorizer + MultinomialNB` `0.9413` acc (`0.9413` macro-F1); imbalanced test `DummyClassifier` `0.676` acc / `0.134` macro-F1 / `0.545` weighted-F1, plain `LogReg` `0.735` acc / `0.361` macro-F1 / `0.651` weighted-F1, `class_weight="balanced"` `0.930` acc / `0.858` macro-F1 / `0.925` weighted-F1 |
| Part D | Pre-split fit leaks `3,506` terms (`20,387` vs. `16,881`); accuracy `0.949` (`712 / 750`) vs. `0.952` |
| Part E | Cosine silhouette `0.0110`–`0.0258` (peaking at `k=6`); `k=6` `ARI = 0.569` with five aligned clusters and one `942`-abstract mixed cluster (`Cluster 5`) |
| Part F | Raw-count `KMeans` `ARI = 0.090`; cluster mean lengths span `26.1` to `71.2` tokens vs. `41.3`–`48.6` for normalized TF-IDF |
| Challenge | `0.956` baseline vs. `0.967` bigram CV, `0.953` bigram test (`715 / 750`), `14,965` terms; `norm=None` `KMeans` `ARI = 0.097` |

## Before you start

- **Prerequisites:** Python 3.12 or 3.13, `scikit-learn`, `pandas`, `numpy`, and `matplotlib` (all verified in [Lab 00](../00_Environment_Check/README.md)). No paid API keys are required.
- **Runtime:** Run this lab on CPU (recommended on Google Colab to save free GPU quota).
- **Data:** Uses `../data/anchor-dbpedia6.csv` (`3,000` abstracts across 6 classes, derived from Wikipedia via DBpedia-14, Zhang et al. 2015, CC BY-SA 3.0).
- **How to open:** Click **Open in Colab** above, open `05_classify_and_cluster.ipynb` in VS Code connected to a Colab CPU runtime, or run locally with `uv sync` and select the `.venv` kernel.

## Resources

- [scikit-learn: `Pipeline`](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html): chaining vectorizers and estimators across `fit` and `predict`
- [scikit-learn: `TfidfVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html): vocabulary building, `min_df`, `ngram_range`, and L2 normalization
- [scikit-learn: `LogisticRegression`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html): linear classification with `C`, `max_iter`, and `class_weight`
- [scikit-learn: `MultinomialNB`](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html): Multinomial Naive Bayes with additive Laplace smoothing (`alpha`)
- [scikit-learn: `DummyClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyClassifier.html): majority-class and stratified baselines for imbalanced splits
- [scikit-learn: Classification metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics): `confusion_matrix` and `classification_report`
- [scikit-learn: Clustering](https://scikit-learn.org/stable/modules/clustering.html): `KMeans`, `silhouette_score`, and `adjusted_rand_score`
- [scikit-learn: Common pitfalls and data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage): isolating test data from preprocessing
- [Zhang, Zhao, and LeCun (NeurIPS 2015)](https://papers.nips.cc/paper/2015/hash/250cf8b51c773f3f8dc8b4be867a9a02-Abstract.html): DBpedia-14 ontology dataset paper (CC BY-SA 3.0)

Next: [Lab 06: How to score sentiment with rules, classifiers, and pretrained models](../06_Sentiment_Three_Ways/README.md). Back to [the lab list](../README.md).
