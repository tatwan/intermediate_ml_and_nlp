# Lab 01: How to tokenize and normalize text without losing meaning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tatwan/intermediate_ml_and_nlp/blob/main/01_Tokenize_And_Normalize/01_tokenize_and_normalize.ipynb)

**CPU | API key: none | Practices: tokenization, subword vocabularies, normalization, and negation-safe stop-word filtering**

## Goal

Choose the right tokenizer and normalization pipeline for an NLP task, and catch silent cleaning bugs before they corrupt downstream models. For example, running NLTK's default stop-word list deletes `"not"`, silently turning `"The battery is not good."` into `['battery', 'good']` with no error raised.

## What you will learn

- How `str.split()`, NLTK `word_tokenize`, `spaCy`, WordPiece, and BPE treat contractions, punctuation, and email addresses differently.
- Why subword tokenizers split rare English words into pieces (and byte-level BPE avoids unknown tokens across arbitrary UTF-8), and how they map pieces to model vocabulary IDs.
- How rule-based stemming (`PorterStemmer`) differs from dictionary and context-aware lemmatization (`WordNetLemmatizer` vs. `spaCy`).
- How to audit and customize a stop-word list so negators stay intact for sentiment tasks, and choose a normalization route by task.

## Coming from

Lab 00 checked your Python packages, NLTK data, `spaCy` model, and Hugging Face caches. Until now, Python text might look like words separated by spaces, so this lab shows why token boundaries, lemmatization rules, and stop lists change what downstream models receive.

## What you will do

**Part A: Split Hard Sentences Across Five Tokenizers.** Start on a short everyday message (`"Wait, don't touch my @coffee_bot v2.0! :)"`) with `str.split()`, NLTK `word_tokenize`, and `spaCy`, then compare all five tokenizers including DistilBERT WordPiece and GPT-2 BPE on Mrs. Haddad's support sentence.

**Part B: Inspect Subword Pieces and Model Input IDs.** Inspect WordPiece continuation markers (`##`) and BPE leading-space markers (`Ġ`), probe rare words like `"unrefundable"`, and trace integer `input_ids` with `[CLS]` and `[SEP]`.

**Part C: Compare Stems and Context-Aware Lemmas.** Contrast `PorterStemmer` rule-based stems with `WordNetLemmatizer` (showing why `"was"` needs `pos="v"`) and `spaCy` context-aware lemmatization in a full sentence.

**Part D: Catch Silent Stop-Word Bugs and Protect Negators.** Watch NLTK's default stop list delete `"not"` from `"The battery is not good."`, audit both NLTK and `spaCy` stop lists for negators, and build a negation-safe stop list.

**Part E: Choose a Normalization Route by Task.** Match tokenizer, case, lemma, and stop-word choices to four downstream tasks, then compare search cleaning against negation-safe cleaning on 20 DBpedia-14 abstracts (`Rogers TV` and the full sample).

**Challenge.** Two coding tasks, each with hints you open one at a time, a starter cell with `# TODO:` gaps and a check cell that prints ✅ when your result matches. In the first, you write a normalizer that keeps negation words, including the `"not"` inside `"doesn't"`. In the second, you count how many WordPiece pieces each word of 20 DBpedia titles becomes (`El-Creepo! (album)` and `Thalappavu` tie at `4.0`). Worked answers are in [`solved/01_tokenize_and_normalize_solved.ipynb`](solved/01_tokenize_and_normalize_solved.ipynb).

## Checkpoints

| After | You should see |
|---|---|
| Part A | Warm-up counts `7` (`split`), `12` (NLTK), `10` (`spaCy`); shop sentence `13`, `19`, `16`, `30` (WordPiece), `26` (BPE); `"Don't charge the XR-7 overnight :)"` `6`, `8`, `7`, `12`, `10` |
| Part B | Vocab sizes `30,522` (WordPiece) and `50,257` (BPE); `"refund"` IDs `[25416, 8630]` (WordPiece plain), `[101, 25416, 8630, 102]` (with `[CLS]`/`[SEP]`), `[12929]` (BPE, for `" refund"`) |
| Part C | `PorterStemmer` `"batteries"` -> `"batteri"`, `"was"` -> `"wa"`; `WordNetLemmatizer` `"was"` -> `"wa"` (`pos="n"`) vs. `"be"` (`pos="v"`), `"better"` -> `"good"` (`pos="a"`); `spaCy` `studies` -> `study` (`VERB`), `better` -> `well` (`ADJ`) |
| Part D | Default stop lists: NLTK `198`, `spaCy` `326`; `"The battery is not good."` -> `['battery', 'good']`; protected NLTK list `195` words keeping `['battery', 'not', 'good']` |
| Part E | `Rogers TV` search route (`34` tokens) drops `"not"` while sentiment-safe (`35` tokens) keeps `"not"`; 20-abstract totals: `815` raw alpha, `520` search, `521` sentiment-safe |

## Before you start

- **Runtime:** CPU (use a CPU runtime on Colab to save GPU quota). No API key is needed.
- **Data:** Uses `../data/anchor-dbpedia6.csv` (`Derived from Wikipedia via DBpedia-14, Zhang et al. 2015, CC BY-SA 3.0`), bundled in this repository.
- **Local (`uv`):** Run `uv sync` in the repository root if you have not already, open `01_Tokenize_And_Normalize/01_tokenize_and_normalize.ipynb`, and select the `.venv` Python kernel.
- **Google Colab (browser or VS Code extension):** Click the **Open in Colab** badge above (or select a Colab CPU kernel in VS Code) and run the Setup cell first to clone the repository for `data/`; Part A installs `en_core_web_sm` if missing.
- **NLTK proxy error:** If NLTK 3.10+ raises `pathsec.urlopen` while downloading packages behind `NO_PROXY` or a corporate proxy, start Python with `NLTK_ALLOW_PROXIED_URLOPEN=1` (or `unset NO_PROXY no_proxy`).

## Resources

- [NLTK Tokenize API](https://www.nltk.org/api/nltk.tokenize.html): `word_tokenize` and `punkt_tab` sentence and word tables
- [NLTK Stem and Lemmatize API](https://www.nltk.org/api/nltk.stem.html): `PorterStemmer` and `WordNetLemmatizer`
- [spaCy Linguistic Features](https://spacy.io/usage/linguistic-features): tokenization, POS tagging, and context-aware lemmatization
- [Hugging Face Fast Tokenizers](https://huggingface.co/docs/transformers/en/fast_tokenizers): `AutoTokenizer`, subword vocabularies, and `input_ids`
- [DBpedia-14 Dataset Paper (Zhang et al., 2015)](https://arxiv.org/abs/1509.01626): source of the CC BY-SA 3.0 Wikipedia abstract sample

Next: [Lab 02: How to turn documents into count and TF-IDF vectors](../02_Count_And_Tfidf_Matrices/README.md). Back to [Lab 00: Environment Check](../00_Environment_Check/README.md) or [the lab list](../README.md).
