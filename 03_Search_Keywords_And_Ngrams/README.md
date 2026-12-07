# Lab 03: How to search documents and extract phrases with lexical vectors

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tatwan/intermediate_ml_and_nlp/blob/main/03_Search_Keywords_And_Ngrams/03_search_keywords_and_ngrams.ipynb)

**CPU | API key: none | Practices: inverted index, TF-IDF ranking, keyword extraction, bigrams, and PMI collocations**

## Goal

Build a lexical search engine over TF-IDF vectors, extract corpus-sensitive keywords, and add bigrams and collocations while diagnosing vocabulary misses. For example, searching `"cheap laptop"` against `"An inexpensive notebook computer with long battery life."` scores `0.000`, while adding bigrams drops `cos(d1, d2)` from `0.807` to `0.625` at the cost of growing the 3,000-abstract vocabulary nearly fivefold.

## What you will learn

- How an inverted index maps each term to the documents that contain it so a search narrows candidates before scoring.
- Why a search query must call `vectorizer.transform()`, never `fit_transform()`.
- How TF-IDF surfaces informative keywords relative to a reference corpus, and how those keywords shift when the reference corpus changes.
- How `ngram_range=(1, 2)`, `min_df`, and NLTK PMI collocations capture word pairs without exploding the column count.

## Coming from

Lab 02 turned documents into count and smoothed TF-IDF rows and compared pairs of documents with cosine similarity. A search query is one more short document compared against the corpus matrix, so this lab turns that matrix into a search function, extracts document keywords, and tests where word pairs help and where exact token matching breaks.

## What you will do

**Part A: Build an Inverted Index by Hand.** Start with a 3-recipe pantry dictionary inverted index, then index the five shop reviews (`d1`–`d5`) and build a TF-IDF cosine `search()` function for `"cracked screen"`.

**Part B: Rank 3,000 Abstracts Without Refitting the Vectorizer.** See why refitting on a query breaks column alignment, then search `anchor-dbpedia6.csv` for `"rock band debut album"` and `"football club striker"` with matched terms printed beside the top results, alongside a production note on BM25.

**Part C: Hit the Synonym Blind Spot.** Test a query with no shared words where `"cheap laptop"` scores `0.000` against `"An inexpensive notebook computer with long battery life."` and misses relevant abstracts that use different words.

**Part D: Extract Keywords and Watch the Reference Corpus Move Them.** Compare raw counts against TF-IDF weights on the `Film` abstract `"Mappillai (1989 film)"`, then refit `TfidfVectorizer` on only the `500` `Film` abstracts so `"film"` and `"directed"` drop while film-specific words rise.

**Part E: Capture Word Pairs With Bigrams and PMI.** Add `ngram_range=(1, 2)` on `d1`–`d5` and 3,000 abstracts, prune rare pairs with `min_df=5`, and extract corpus collocations with NLTK `BigramCollocationFinder` and `BigramAssocMeasures.pmi`.

**Challenge.** You work through three coding tasks. Each has hints you open one at a time, a starter cell with `# TODO:` gaps and a check cell that prints ✅ when your result matches. In the first, you search the 3,000 abstracts with single words and word pairs (`ngram_range=(1, 2)`), keeping terms found in at least 5 abstracts (`min_df=5`, `5,433` columns), and you see `Cabin Flounder` move to the top of `"rock band debut album"` (`0.527`). In the second, you refit TF-IDF on the `500` `WrittenWork` abstracts and watch `"novel"` drop from `0.250` to `0.174` for the book `"A Necessary End"`. In the third, you find the `WrittenWork` PMI collocations, led by `"los angeles"` (`11.932`). Worked answers are in [`solved/03_search_keywords_and_ngrams_solved.ipynb`](solved/03_search_keywords_and_ngrams_solved.ipynb).

## Checkpoints

| After | You should see |
|---|---|
| Part A | `cracked -> ['d4', 'd5']`, `screen -> ['d3', 'd4', 'd5']`; `"cracked screen"` ranks `d4` (`0.881`), `d5` (`0.567`), `d3` (`0.261`) (`d1`/`d2` score `0.000` and are omitted) |
| Part B | `X_anchor` shape `(3000, 20387)`; `"rock band debut album"` matches `623` abstracts (top `Brown (Grotus album)`, `0.356`); `"football club striker"` matches `194` (top `Levan Kebadze`, `0.390`) |
| Part C | `"cheap laptop"` scores `0.000` against `"An inexpensive notebook computer with long battery life."`; `2` matches for `"cheap laptop"` and `20` for `"motion picture"` (out of `500` `Film` abstracts in the `3,000`-abstract sample) |
| Part D | `"Mappillai (1989 film)"` raw count tops with `"the"` (`6`); all-corpus TF-IDF tops with `"rajinikanth"` (`0.314`); Films-only refit cuts `"film"` (`0.103 -> 0.048`) and `"directed"` (`0.058 -> 0.029`) |
| Part E | `d1`–`d5` vocab `9 -> 23`, `cos(d1, d2)` `0.807 -> 0.625`; 3,000 abstracts: `20,387` (`(1, 1)`), `101,153` (`(1, 2)`), `214,161` (`(1, 3)`), `5,433` (`(1, 2)` `min_df=5`); PMI (`min_freq=10`) tops with `"walt disney"` (`12.721`), `"hip hop"` (`12.485`) |

## Before you start

- **Runtime:** CPU (use a CPU runtime on Colab to save GPU quota). No API key is needed.
- **Data:** Uses `../data/anchor-dbpedia6.csv` (`Derived from Wikipedia via DBpedia-14, Zhang et al. 2015, CC BY-SA 3.0`), bundled in this repository.
- **Local (`uv`):** Run `uv sync` in the repository root if you have not already, open `03_Search_Keywords_And_Ngrams/03_search_keywords_and_ngrams.ipynb`, and select the `.venv` Python kernel.
- **Google Colab (browser or VS Code extension):** Click the **Open in Colab** badge above (or select a Colab CPU kernel in VS Code) and run the Setup cell first to clone the repository for `data/`.
- **NLTK proxy error:** If NLTK 3.10+ raises `pathsec.urlopen` while downloading `punkt_tab` behind `NO_PROXY` or a corporate proxy, start Python with `NLTK_ALLOW_PROXIED_URLOPEN=1` (or `unset NO_PROXY no_proxy`).

## Resources

- [scikit-learn `TfidfVectorizer` Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html): `ngram_range`, `min_df`, `sublinear_tf`, and `transform()`
- [scikit-learn `cosine_similarity` Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html): pairwise cosine scoring over sparse CSR matrices
- [NLTK Collocations Guide](https://www.nltk.org/howto/collocations.html): `BigramCollocationFinder.from_documents`, `apply_freq_filter`, and `BigramAssocMeasures.pmi`
- [Robertson & Zaragoza (2009), The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf): TF saturation and length normalization in production lexical search
- [DBpedia-14 Dataset Paper (Zhang et al., 2015)](https://arxiv.org/abs/1509.01626): source of the CC BY-SA 3.0 Wikipedia abstract sample

Next: [Lab 04: How to represent words and documents with dense embeddings](../04_Word_And_Sentence_Embeddings/README.md). Back to [Lab 02: How to turn documents into count and TF-IDF vectors](../02_Count_And_Tfidf_Matrices/README.md) or [the lab list](../README.md).
