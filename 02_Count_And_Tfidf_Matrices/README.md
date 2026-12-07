# Lab 02: How to turn documents into count and TF-IDF vectors

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tatwan/intermediate_ml_and_nlp/blob/main/02_Count_And_Tfidf_Matrices/02_count_and_tfidf_matrices.ipynb)

**CPU | API key: none | Practices: count matrices, smoothed TF-IDF, CSR sparse storage, and cosine similarity**

## Goal

Build count and TF-IDF document-term matrices from scratch and with scikit-learn, inspect sparse matrix memory on 3,000 real abstracts, and explain what cosine similarity between rows reveals and misses. Two bag-of-words limits anchor this lab: `"The battery is good."` and `"The battery is not good."` score `0.807` cosine similarity despite opposite meaning, while `"Good screen, bad battery."` and `"Bad screen, good battery."` produce identical count rows.

## What you will learn

- How a sorted vocabulary maps variable-length texts into a fixed-width document-term matrix (DTM).
- Why bag-of-words vectors lose word order completely.
- How scikit-learn's smoothed TF-IDF (`ln((1 + n) / (1 + df)) + 1` with L2 normalization) differs from textbook `ln(n / df)`.
- How to inspect CSR sparse matrix memory savings on 3,000 abstracts and compare rows with cosine similarity.

## Coming from

Lab 01 turned text into tokens and showed why cleaning rules matter. Now we turn those tokens into fixed-width numeric vectors (count rows and TF-IDF rows) so models and similarity metrics can compare documents.

## What you will do

**Part A: Build a Count Matrix by Hand and Verify Bag-of-Words Limits.** Start on two three-word phrases (`"dog chases cat"` vs. `"cat chases dog"`), build a 9-term sorted vocabulary and `5 × 9` count matrix in plain Python on `d1`–`d5`, match `CountVectorizer()`, and test `"Good screen, bad battery."` vs. `"Bad screen, good battery."`.

**Part B: Reproduce Scikit-Learn's Smoothed TF-IDF Row.** Try textbook `ln(n / df)` first to see why it disagrees, then implement scikit-learn's smoothed `idf(t) = ln((1 + n) / (1 + df(t))) + 1` and L2 row normalization by hand on `d2` (`"The battery is not good."`) and match `TfidfVectorizer()` to `0.0` difference.

**Part C: Measure Sparsity on 3,000 Abstracts.** Inspect one raw DBpedia-14 abstract, fit `CountVectorizer()` on all `3,000` abstracts, measure non-zero density (`0.18%`) and terms per abstract (`36.6`), and compare CSR sparse arrays (`.data`, `.indices`, `.indptr`) against dense `int64` memory.

**Part D: Compare Rows by Cosine Similarity.** Compute 2-D vector dot products and length normalization by hand, then build and plot the `5 × 5` TF-IDF cosine matrix on `d1`–`d5` and trace why `cos(d1, d2) = 0.807` despite opposite meaning.

**Part E: Find Two Same-Subject Abstracts With Zero Cosine Similarity.** Search the `500` `Artist` abstracts in DBpedia-14 for two genuine artist biographies that share zero tokens and score `0.0000` TF-IDF cosine similarity.

**Challenge.** Two coding tasks, each with hints you open one at a time, a starter cell with `# TODO:` gaps and a check cell that prints ✅ when your result matches. In the first, you refit with `TfidfVectorizer(sublinear_tf=True)` and watch the repeated `"good"` in `d3` (`"Good screen, good battery."`) fall from `0.8165` to `0.7675`. In the second, you measure how `CountVectorizer(stop_words="english")` changes the `3,000` abstracts: the non-zeros drop from `109,710` to `76,822` and the CSR memory from `1.33 MB` to `0.93 MB`. Worked answers are in [`solved/02_count_and_tfidf_matrices_solved.ipynb`](solved/02_count_and_tfidf_matrices_solved.ipynb).

## Checkpoints

| After | You should see |
|---|---|
| Part A | `MINI` has `9` terms; `d2` count row `[1, 0, 0, 1, 1, 1, 0, 0, 1]`; `CountVectorizer` matches hand matrix (`True`); swapped reviews produce identical rows (`True`) |
| Part B | Textbook `ln(n / df)` disagrees (`0.2213` max diff); smoothed `idf("not") = 2.099`, `idf("the") = 1.182`, `d2` unnormalized L2 norm `3.552`, `max_abs_diff = 0.0` |
| Part C | Shape `(3000, 20387)`; `109,710` stored non-zeros (`0.18%` density, `36.6` unique terms/abstract); CSR `1.33 MB` vs. dense `int64` `489.29 MB` |
| Part D | 2-D `cos([2, 1], [4, 2]) = 1.000` and `cos([2, 1], [1, 2]) = 0.800`; `cos(d1, d2) = 0.807` is the closest off-diagonal pair in `d1`–`d5` |
| Part E | `Artist` rows `500` (`A. P. Younger`) and `788` (`Koji Ishikawa (artist)`) share `0` tokens and score `0.0000` cosine similarity |
| Challenge | `sublinear_tf=True` drops `d3` `"good"` from `0.8165` to `0.7675`; `stop_words="english"` yields `(3000, 20126)`, `76,822` non-zeros (`0.13%` density, `25.6` terms/abstract, `0.93 MB`) |

## Before you start

- **Runtime:** CPU (use a CPU runtime on Colab to save free GPU quota). No API key is needed.
- **Data:** Uses `../data/anchor-dbpedia6.csv` (`Derived from Wikipedia via DBpedia-14, Zhang et al. 2015, CC BY-SA 3.0`), bundled in this repository.
- **Local (`uv`):** Run `uv sync` in the repository root if you have not already, open `02_Count_And_Tfidf_Matrices/02_count_and_tfidf_matrices.ipynb`, and select the `.venv` Python kernel.
- **Google Colab (browser or VS Code extension):** Click the **Open in Colab** badge above (or select a Colab CPU kernel in VS Code) and run the Setup cell first to clone the repository for `data/`.

## Resources

- [scikit-learn: `CountVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html): token pattern, vocabulary building, and sparse count matrices
- [scikit-learn: `TfidfVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html): `smooth_idf`, `sublinear_tf`, and L2 row normalization
- [scikit-learn: `cosine_similarity`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html): pairwise cosine similarity over dense or sparse matrices
- [SciPy: `csr_matrix`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_matrix.html): Compressed Sparse Row `.data`, `.indices`, and `.indptr` attributes
- [Zhang, Zhao, and LeCun (NeurIPS 2015)](https://papers.nips.cc/paper/2015/hash/250cf8b51c773f3f8dc8b4be867a9a02-Abstract.html): DBpedia-14 ontology dataset paper (CC BY-SA 3.0)

Next: [Lab 03: How to search documents and extract phrases with lexical vectors](../03_Search_Keywords_And_Ngrams/README.md). Back to [Lab 01: How to tokenize and normalize text without losing meaning](../01_Tokenize_And_Normalize/README.md) or [the lab list](../README.md).
