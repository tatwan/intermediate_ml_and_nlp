# Bundled datasets for Intermediate ML and NLP

These datasets live inside the repository so every lab runs offline once your environment is installed. No dataset is scraped live during a lab. Snapshot date: 2026-10-05.

| Dataset | Path in `data/` | Size | SHA-256 | License and attribution |
|---|---|---|---|---|
| DBpedia-14 anchor sample | `anchor-dbpedia6.csv` | 3,000 abstracts (500 each of Company, Artist, Athlete, Album, Film, WrittenWork) | `45a24005957c5601a9c8fff17fc152d29a7c885891a1296227c0573342174543` | **CC BY-SA 3.0.** Derived from Wikipedia via DBpedia. Zhang, Zhao, and LeCun, *Character-level Convolutional Networks for Text Classification*, NeurIPS 2015. Sampled with `random_state=42` from the test split (`9abd46cf7fc8b4c64290f26993c540b92aa145ac`), whitespace stripped, shared under the same license. |
| UCI Sentiment Labelled Sentences | `sentiment-uci.csv` | 3,000 review sentences (1,000 each from Amazon, IMDb, Yelp) | `83d55b7103338b1a3c8931911b24bb429be07f04d1948ea3dbfae1982019e7e4` | **CC BY 4.0.** Kotzias, Denil, de Freitas, and Smyth, *From Group to Individual Labels Using Deep Features*, KDD 2015; UCI Machine Learning Repository, dataset 331. |
| CLINC150 intents and out-of-scope split | `clinc150/data_full.json` | 23,700 utterances (150 intents across train/val/test plus out-of-scope splits) | `36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0` | **CC BY 3.0** (`clinc150/LICENSE`). Larson et al., *An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction*, EMNLP-IJCNLP 2019 (`clinc/oos-eval`, commit `828f8093932c8fe6ca7936c3d2e52903b1c523de`). |
| CLINC150 domain map | `clinc150/domains.json` | 10 domains covering 150 intents | `b947b579d3b8e74b06f93b01083d8efaff2888b43a3e362533bd88a6e1211b3a` | **CC BY 3.0** (`clinc150/LICENSE`). Same source commit as `data_full.json`. |
| CLINC150 license text | `clinc150/LICENSE` | Full CC BY 3.0 Unported license text | `e6bc9e9c474700b708f568bac9e5a8a9bcb2b1dad53442f5ba449fcb848b8e76` | Creative Commons Attribution 3.0 Unported. |
| *Alice's Adventures in Wonderland* | `book/carroll-alice.txt` | 144,395 bytes (144,337 characters after dropping the title line) | `5ce9042c0d8536b072b61d4c7c4e6d70c72d9dbb5f3d816261326d9280749266` | **Public domain** in the United States (Lewis Carroll, 1865). Extracted from the NLTK Gutenberg selection (`nltk/nltk_data`, commit `550b6625bcef1f2abff2ff770a5a0d272c9c6b2a`, no Project Gutenberg header or trademark text). Local copyright law applies outside the United States. |
| NLTK Gutenberg README | `book/NLTK-GUTENBERG-README.txt` | Provenance record for the Gutenberg extract | `0bbe8db0799fcc3bee6a1dedb20d84477519f4e3c99b1f3156e7ce42c8140fab` | Same NLTK data commit as `carroll-alice.txt`. |
| Malicious URLs sample | `malicious-urls-sample.csv` | 30,000 URLs with a `type` column (20,031 benign, 4,460 defacement, 4,403 phishing, 1,106 malware) | `05d919a30f03d2b3650871e773825e5826fa512d57d370483d7ade6ba06b4002` | Sampled from the Kaggle *Malicious URLs dataset* (`sid321axn/malicious-urls-dataset`, 651,191 URLs): duplicate URLs dropped (641,119 left), then 30,000 rows drawn per type in proportion with `random_state=42`. The source page states no license. Contains live malicious URLs: read as text only. |

## Downloaded on first run

- **NLTK data packages** (`punkt_tab`, `averaged_perceptron_tagger_eng`, `vader_lexicon`, `wordnet`, `omw-1.4`, `stopwords`): fetched via `nltk.download(...)` into your local NLTK data folder.
- **Pretrained word vectors** (`glove-wiki-gigaword-50`, PDDL, ~66 MB): fetched by `gensim.downloader.load("glove-wiki-gigaword-50")`.
- **Hugging Face models and tokenizers**:
  - `distilbert/distilbert-base-uncased-finetuned-sst-2-english` at revision `714eb0fa89d2f80546fda750413ed43d93601a13` (Apache-2.0)
  - `openai-community/gpt2` tokenizer files at revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` (MIT)
  - `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (Apache-2.0)
