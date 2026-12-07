# Lab 04: How to represent words and documents with dense embeddings

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tatwan/intermediate_ml_and_nlp/blob/main/04_Word_And_Sentence_Embeddings/04_word_and_sentence_embeddings.ipynb)

**CPU (GPU faster) | API key: none | Practices: skip-gram pairs, Word2Vec, GloVe analogies and bias checks, Doc2Vec inference, and SentenceTransformer retrieval**

## Goal

Train `Word2Vec`, probe pretrained `GloVe` vectors, compare `Doc2Vec` with modern `SentenceTransformer` embeddings on unseen abstracts, and explain what cosine similarity between dense vectors actually measures. Three findings anchor this lab: `Word2Vec` trained on 60 abstracts returns `"and"`, `"the"`, and `"is"` at `~0.94–0.95` similarity to `"album"`, `GloVe` scores `"good"` and `"bad"` at `0.7965` (nearly equal to `"good"` and `"great"` at `0.7983`), and `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")` solves the `"cheap laptop"` vs. `"inexpensive notebook"` paraphrase miss immediately on CPU (`0.7217` vs. `0.0489` on unrelated text).

## What you will learn

- How skip-gram sliding windows create `(center, context)` training pairs from raw text without labels.
- Why small corpora produce degenerate high-similarity `Word2Vec` vectors, and why domain neighbors emerge when the corpus grows.
- How to probe pretrained `GloVe` neighbors, analogies, antonym similarity (`"good"` vs. `"bad"`), and statistical occupation associations along a gender direction.
- How `Doc2Vec` (`PV-DBOW` and `PV-DM`) infers vectors for unseen documents on a leak-free training split, and why repeated `infer_vector()` calls vary slightly.
- How `SentenceTransformer` (`all-MiniLM-L6-v2`) solves paraphrase matching and compares against TF-IDF, averaged `Word2Vec`, and `Doc2Vec` on 5-nearest-neighbor class agreement.

## Coming from

In Lab 03, sparse TF-IDF scored `0.0` similarity between `"cheap laptop"` and `"inexpensive notebook"` because they share no exact words. Now we learn dense word and document embeddings so texts with related meanings land near each other in vector space.

## What you will do

**Part A: Generate Skip-Gram Pairs From Context Windows.** Split `"the screen cracked after one week"` into `6` tokens and build all `18` `(center, context)` pairs with `window=2` in plain Python.

**Part B: Train Word2Vec and Reproduce the Small-Corpus Dead End.** Train `Word2Vec` (`sg=1, min_count=1`) on `60` abstracts (`10` per class) to see stop words (`"and"`, `"the"`, `"is"`) crowd `"album"` at `~0.94–0.95`, then retrain on all `3,000` abstracts (`min_count=5`, `3,022` vocab words) so domain neighbors emerge.

**Part C: Probe Pretrained GloVe Neighbors, Antonyms, and Bias.** Load `glove-wiki-gigaword-50` (`(400000, 50)`, PDDL), test `"cheap"`/`"inexpensive"` (`0.8465`), `"good"`/`"great"` (`0.7983`) vs. `"good"`/`"bad"` (`0.7965`), solve `king - man + woman` (`"queen"`, `0.8524`), and project 12 occupation words onto unit `(he - she)`.

**Part D: Infer Document Vectors With Doc2Vec.** Split `anchor-dbpedia6.csv` 75/25 (`2,250` train, `750` test), inspect `TaggedDocument`, check `infer_vector()` repeat cosine (`0.9894`), and compare `PV-DBOW` (`0.8971`) vs. `PV-DM` (`0.6315`) 5-NN class agreement.

**Part E: Solve the Paraphrase Miss With Sentence Transformers.** Load `SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")` (`revision=1110a243fdf4706b3f48f1d95db1a4f5529b4d41`), solve the `"cheap laptop"` paraphrase miss (`0.7217`), encode `2,250` train and `750` test abstracts (`(2250, 384)` and `(750, 384)`), and compare 5-NN class agreement across all four representations.

**Challenge.** The Challenge has two coding tasks. Each has hints you open one at a time, a starter cell with `# TODO:` gaps and a check cell that prints ✅ when your result matches. In the first, you train `FastText` on the same abstracts and give the misspelling `"albumm"` a vector, although neither model stores it as a word (its nearest neighbor is `"album"`, `0.980`). In the second, you build a gender direction from 10 word pairs with PCA, as Bolukbasi et al. (2016) did, and compare the occupation projections with Part C's `he - she` (`PC1` explains `0.7436` of the variance). Worked solutions are in [`solved/04_word_and_sentence_embeddings_solved.ipynb`](solved/04_word_and_sentence_embeddings_solved.ipynb).

## Checkpoints

| After | You should see |
|---|---|
| Setup | `Data folder: ../data \| Device: cpu` (or `data` / `cuda` on Colab GPU) |
| Part A | `6` tokens and `18` `(center, context)` pairs for `"the screen cracked after one week"` |
| Part B | 60-abstract model (`1,288` words) returns `"and"` (`0.9471`), `"the"` (`0.9470`), `"is"` (`0.9412`) for `"album"`; 3,000-abstract model has `3,022` vocab words with domain neighbors (±0.02 on Colab) |
| Part C | `glove.vectors.shape` `(400000, 50)`; `cheap`/`inexpensive` `0.8465`, `good`/`great` `0.7983`, `good`/`bad` `0.7965`, `king - man + woman` -> `queen` (`0.8524`); 12 occupation projections from `-0.3813` (`nurse`) to `+0.3021` (`manager`) |
| Part D | `2,250` train / `750` test; repeat `infer_vector()` cosine `0.9894`; 5-NN agreement `0.8971` (PV-DBOW) vs. `0.6315` (PV-DM) (±0.02 on Colab) |
| Part E | `"cheap laptop"` scores `0.7217` on `"An inexpensive notebook computer with long battery life."`; `train_emb` `(2250, 384)`, `test_emb` `(750, 384)`; 5-NN agreement `0.7203` (TF-IDF), `0.6315` (PV-DM), `0.7955` (`SentenceTransformer`), `0.8971` (PV-DBOW), `0.9045` (avg `Word2Vec`) (±0.02 on Colab for `Word2Vec` and `Doc2Vec`) |
| Challenge | `FastText` `"albumm"` neighbors led by `"album"` (`0.980`); 10-pair midpoint-centered `PCA` `PC1` explained variance ratio `0.7436` |

## Before you start

- **Prerequisites:** Python 3.12 or 3.13, `gensim`, `sentence-transformers`, `torch`, `scikit-learn`, `pandas`, `numpy`, and `matplotlib` (all verified in [Lab 00](../00_Environment_Check/README.md)). No paid API keys are required.
- **Runtime:** CPU works everywhere; a Google Colab GPU accelerates `SentenceTransformer` encoding. Note that Colab cannot set `PYTHONHASHSEED` inside an already-running kernel, so `Word2Vec` and `Doc2Vec` values may differ slightly.
- **Data:** Uses `../data/anchor-dbpedia6.csv` (`3,000` abstracts across 6 classes, derived from Wikipedia via DBpedia-14, Zhang et al. 2015, CC BY-SA 3.0) and `glove-wiki-gigaword-50` (~66 MB, Public Domain Dedication and License, PDDL).
- **How to open:** Click **Open in Colab** above, open `04_word_and_sentence_embeddings.ipynb` in VS Code connected to a Colab runtime, or run locally with `uv sync` and select the `.venv` kernel.

## Resources

- [Gensim `Word2Vec` documentation](https://radimrehurek.com/gensim/models/word2vec.html): skip-gram, CBOW, `min_count`, `workers`, and `most_similar`
- [Gensim `Doc2Vec` documentation](https://radimrehurek.com/gensim/models/doc2vec.html): `TaggedDocument`, `PV-DM`, `PV-DBOW`, and `infer_vector`
- [Gensim `FastText` documentation](https://radimrehurek.com/gensim/models/fasttext.html): character n-gram subword embeddings for out-of-vocabulary words
- [Sentence Transformers: Semantic Textual Similarity](https://www.sbert.net/docs/sentence_transformer/usage/semantic_textual_similarity.html): `SentenceTransformer.encode()` and `model.similarity()`
- [Hugging Face: `sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2): model card, 384-dimensional pooling, and Apache-2.0 license
- [Bolukbasi et al. (NeurIPS 2016)](https://proceedings.neurips.cc/paper/2016/hash/a486cd07e4ac3d270571622f4f316ec5-Abstract.html): *Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings*
- [Zhang, Zhao, and LeCun (NeurIPS 2015)](https://papers.nips.cc/paper/2015/hash/250cf8b51c773f3f8dc8b4be867a9a02-Abstract.html): DBpedia-14 ontology dataset paper (CC BY-SA 3.0)

Next: [Lab 05: How to classify and cluster text with scikit-learn](../05_Classify_And_Cluster/README.md). Back to [the lab list](../README.md).
