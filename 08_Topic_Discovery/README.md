# Lab 08: How to discover and evaluate topics in unlabeled text

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tatwan/intermediate_ml_and_nlp/blob/main/08_Topic_Discovery/08_topic_discovery.ipynb)

**CPU | API key: none | Practices: LSA (`TruncatedSVD`), `NMF`, Gensim `LdaModel`, `c_v` coherence, seed stability, and `pyLDAvis` relevance**

## Goal

Extract topics from 3,000 unlabeled DBpedia-14 abstracts using `TruncatedSVD` (LSA), `NMF`, and Gensim `LdaModel`, evaluate topic count `k` with `c_v` coherence and document reading, and export `pyLDAvis` safely. Sweeping `k` shows `c_v` peaking at `k=4` when `Film` and `WrittenWork` merge into one broad bucket, different random seeds reshuffle top-10 topic words, and `pyLDAvis 3.4.1` fails under NumPy `>= 2.5` unless `mds="mmds"` is passed.

## What you will learn

- How `TruncatedSVD` (LSA) produces signed opposing axes on TF-IDF, whereas `NMF` and `LDA` produce non-negative topic parts or mixtures.
- How to prepare a Gensim `Dictionary` with `filter_extremes` and fit `LdaModel` on integer word counts with `chunksize=len(bow)` and `random_state=42`.
- Why `c_v` coherence and random seeds must be checked against actual topic terms and top abstracts before trusting a topic count `k`.
- How to re-rank topic terms with Sievert and Shirley relevance (`lambda = 1.0` vs `0.6`) and export `pyLDAvis` safely using `mds="mmds"`, and where `BERTopic` replaces LDA on short texts today.

## Coming from

In Lab 05, `KMeans` put each abstract into one hard cluster, and in Lab 07 we extracted grammatical structure per token. This lab models each unlabeled abstract as a mixture of weighted topics and tests how reliable those topics really are.

## What you will do

**Part A: Compare Signed LSA Components and Non-Negative NMF.** Inspect 6 toy sentences across 2 themes with `TruncatedSVD` (signed contrast axes) and `NMF` (non-negative additive parts), then fit `TruncatedSVD(n_components=10)` and `NMF(n_components=6)` on a TF-IDF matrix of 3,000 DBpedia-14 abstracts (`min_df=5`, `sublinear_tf=True`).

**Part B: Build Integer Word Counts and Fit Gensim LDA.** Tokenize the abstracts and build a filtered Gensim `Dictionary` (`no_below=5`, `no_above=0.5`), fit `LdaModel(num_topics=6, chunksize=len(bow), passes=10, alpha="symmetric", random_state=42)`, check dominant topics against held-out classes, and inspect `"Second Motion Records"` alongside the top representative abstract per topic.

**Part C: Sweep Topic Counts and Test Seed Stability.** Sweep `k = 2..12` with `CoherenceModel(..., coherence="c_v")`, inspect the top terms at the `c_v` peak to see why `Film` and `WrittenWork` merge, and refit `k=6` with seeds `7` and `123` to measure top-10 word overlap.

**Part D: Re-Rank Terms With Relevance and Export pyLDAvis.** Compute Sievert and Shirley relevance (`lambda = 1.0` vs. `0.6`), call `gensimvis.prepare(..., mds="mmds", sort_topics=False)` to avoid the NumPy `>= 2.5` `complex128` `pcoa` crash in unmaintained `pyLDAvis 3.4.1`, verify `vis.topic_info`, save the HTML to your temp directory, and place `BERTopic` for modern short-text pipelines.

**Challenge.** Each task comes with step-by-step instructions, hints you open one at a time, a starter cell with `# TODO:` lines and a check cell that prints ✅ when your result matches. Task 1 compares `NMF` and `LDA` on `"Second Motion Records"` and across all 3,000 abstracts, where `NMF` reaches `ARI = 0.6493` against `0.4124` for `LDA`. Task 2 refits `LDA` with Gensim's default `chunksize=2000`, which lowers `c_v` to `0.4379`, and ranks Topic `2` at `lambda = 0.3`, which moves `baseball`, `hockey` and `software` to ranks 2 to 4. Worked answers are in [the solved notebook](solved/08_topic_discovery_solved.ipynb).

## Checkpoints

| After | You should see |
|---|---|
| Setup | `Data folder: ../data` (or `data` on Colab) |
| Part A | Toy TF-IDF `(6, 39)`; anchor TF-IDF `(3000, 2609)`; 10-component SVD explained variance `0.0620`; SVD Component 1 has `0` negative weights while Component 2 (`677` negative weights) contrasts `Film` (`+`) vs. `Album` (`-`); `NMF(n_components=6)` produces 6 non-negative topic word lists |
| Part B | Gensim dictionary shrinks `18,972 -> 2,382` terms (`17.85` tokens/abstract); `k=6` `LdaModel` scores `ARI = 0.4124`; `"Second Motion Records"` splits `49.2%` (Topic 3) / `48.4%` (Topic 5) |
| Part C | `c_v` peaks at `k=4` (`0.5315`) vs. `k=6` (`0.4748`); seeds `7` and `123` give `c_v = 0.5016` and `0.3931` with top-10 overlaps as low as `2–3` words (`[8, 7, 6, 9, 4, 3]` and `[5, 6, 6, 6, 6, 2]`) (±0.02 on Colab) |
| Part D | Topic `2` top terms shift under `lambda = 0.6` (`founded`, `baseball`, `hockey`, `headquartered` rise) matching `vis.topic_info`; `mds="mmds"` saves `pyldavis_k6.html` (`68.3 KB`) cleanly |
| Challenge | `NMF` scores `ARI = 0.6493` and splits `"Second Motion Records"` `0.5549` / `0.4106`; default `chunksize=2000` gives `c_v = 0.4379` (overlap `[7, 8, 4, 7, 3, 6]`); `lambda = 0.3` lifts `baseball`, `hockey`, `software` to ranks 2–4 |

## Before you start

- **Prerequisites:** Python 3.12 or 3.13, `scikit-learn`, `gensim`, `pyLDAvis`, `pandas`, `numpy`, and `matplotlib` (all verified in [Lab 00](../00_Environment_Check/README.md)). No paid API keys are required.
- **Runtime:** Run this lab on CPU (recommended on Google Colab to preserve free GPU quota). Note that Google Colab cannot change `PYTHONHASHSEED` inside an already-running kernel, so `LdaModel` and `c_v` values may vary slightly from the saved CPU outputs.
- **Data:** Uses `../data/anchor-dbpedia6.csv` (`3,000` abstracts across 6 classes, derived from Wikipedia via DBpedia-14, Zhang et al. 2015, CC BY-SA 3.0).
- **How to open:** Click **Open in Colab** above, open `08_topic_discovery.ipynb` in VS Code connected to a Colab CPU runtime, or run locally with `uv sync` and select the `.venv` kernel.

## Resources

- [scikit-learn: `TruncatedSVD`](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html): Latent Semantic Analysis on sparse TF-IDF matrices
- [scikit-learn: `NMF`](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.NMF.html): Non-negative Matrix Factorization with `nndsvda` initialization
- [Gensim: `Dictionary`](https://radimrehurek.com/gensim/corpora/dictionary.html): `filter_extremes` and `doc2bow` integer bag-of-words encoding
- [Gensim: `LdaModel`](https://radimrehurek.com/gensim/models/ldamodel.html): online/batch variational Bayes LDA, `passes`, `chunksize`, and `get_document_topics`
- [Gensim: `CoherenceModel`](https://radimrehurek.com/gensim/models/coherencemodel.html): `c_v` topic coherence evaluation
- [pyLDAvis on PyPI](https://pypi.org/project/pyLDAvis/): interactive topic visualization (`3.4.1`, unmaintained since April 2023; pass `mds="mmds"` on NumPy `>= 2.5`)
- [Sievert and Shirley (ACL 2014)](https://aclanthology.org/W14-3110/): *LDAvis: A method for visualizing and interpreting topics* (relevance `lambda`)
- [BERTopic documentation](https://maartengr.github.io/BERTopic/): embedding-based topic modeling with `sentence-transformers`, `UMAP`, `HDBSCAN`, and `c-TF-IDF`
- [Zhang, Zhao, and LeCun (NeurIPS 2015)](https://papers.nips.cc/paper/2015/hash/250cf8b51c773f3f8dc8b4be867a9a02-Abstract.html): DBpedia-14 ontology dataset paper (CC BY-SA 3.0)

Next: [Lab 09: How to classify user intents and reject out-of-scope requests](../09_Intent_Rejection/README.md). Back to [Lab 07: How to extract grammatical structure and phrases with spaCy and NLTK](../07_Linguistic_Structure/README.md) or [the lab list](../README.md).
