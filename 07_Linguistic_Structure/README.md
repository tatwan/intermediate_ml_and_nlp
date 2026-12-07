# Lab 07: How to extract grammatical structure and phrases with spaCy and NLTK

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tatwan/intermediate_ml_and_nlp/blob/main/07_Linguistic_Structure/07_linguistic_structure.ipynb)

**CPU | API key: none | Practices: linguistic pipelines, POS and BIO entity tagging, dependency parsing, and chunk grammars**

## Goal

Run spaCy's linguistic pipeline to extract POS tags, dependencies, noun chunks, and named entities, and write an NLTK chunk grammar while diagnosing where rules and small models break. For example, swapping `"The shop refunded the customer."` and `"The customer refunded the shop."` leaves bag-of-words counts identical while swapping `nsubj` and `dobj`, and dropping `"Haddad"` from `"Lina Haddad"` flips `"Lina"` from `PERSON` to `ORG`.

## What you will learn

- How each component in `en_core_web_sm` (`tok2vec`, `tagger`, `parser`, `attribute_ruler`, `lemmatizer`, `ner`) adds annotations to one `Doc`, and how `ner` spans encode per-token BIO tags (`ent_iob_`, `ent_type_`).
- How to extract `(subject, verb, object)` triples from dependency arcs (`dep_`, `head`) and save `displacy` dependency trees.
- How to write and iteratively fix an NLTK `RegexpParser` chunk grammar (adding `PRP$` for `"her sister"`).
- How context changes POS tags (`"charge"` as verb vs. noun) and where small trained models fail (`"for her sister"` attachment, garden-path sentences).

## Coming from

Earlier labs represented text as word counts or vectors, where word order disappears. This lab recovers grammatical structure, phrase boundaries, and entity spans on each token in a sentence.

## What you will do

**Part A: Inspect Every Component of spaCy's Pipeline.** Compare `"The dog chased the cat."` and `"The cat chased the dog."` with `CountVectorizer` to see identical word-count rows, inspect `nlp.pipe_names` (`6` components), read the 14-token annotation table (including `ent_iob_` and `ent_type_` BIO tags) on `"Lina Haddad returned the cracked screen to the London store for her sister."`, verify `doc.ents`, and watch dropping `"Haddad"` flip `"Lina"` from `PERSON` to `ORG`.

**Part B: Extract Who Did What From Dependency Arcs.** Extract `(subject, verb, object)` triples via `nsubj` and `dobj` on `"The shop refunded the customer."` vs. `"The customer refunded the shop."`, save and embed a `displacy` SVG parse tree in `resources/`, and inspect `en_core_web_sm`'s prepositional attachment error on `"for her sister"`.

**Part C: Compare spaCy Noun Chunks With an NLTK Chunk Grammar.** Inspect `list(doc.noun_chunks)`, build a classic rule-based NLTK `RegexpParser` grammar (a fundamental for understanding phrase patterns), watch `{<DT>?<JJ>*<NN.*>+}` miss `"her"` in `"her sister"`, repair it with `PRP$`, and test garden-path `"The old man the boats."` where both taggers misread `"man"` as a noun.

**Part D: Test Context Sensitivity and Model Limits.** Compare `"charge"` across three battery sentences (`VERB`, `NOUN`, `VERB`) and inspect `nlp.meta["performance"]` (`tag_acc`, `dep_las`, `ents_f`) to connect benchmark scores to observed model errors.

**Challenge.** Two coding tasks, each with hints you open one at a time, a starter cell with `# TODO:` gaps and a check cell that prints ✅ when your result matches. In the first, you run `extract_svo` and count `PERSON`, `ORG` and `GPE` entities across 25 DBpedia-14 abstracts, and find that only 9 of the 25 give a triple. In the second, you read the BIO tags of `"London Cairo Beirut hosted the summit."` and `"Apple Google Microsoft announced new tools."`, and see why the first gives three entity spans and the second gives one. Worked answers are in [`solved/07_linguistic_structure_solved.ipynb`](solved/07_linguistic_structure_solved.ipynb).

## Checkpoints

| After | You should see |
|---|---|
| Part A | Identical `CountVectorizer` rows `[[1, 1, 1, 2], [1, 1, 1, 2]]`; `6` pipeline components; 14-token table with `Lina` `B-PERSON`, `Haddad` `I-PERSON`, `London` `B-GPE`, and `11` `O` tokens; dropping `"Haddad"` flips `"Lina"` to `ORG` |
| Part B | `('shop', 'refunded', 'customer')` vs. `('customer', 'refunded', 'shop')`; `resources/dep_shop_refunded.svg` saved; `"for"` attaches to `"store"` rather than `"returned"` |
| Part C | 4 spaCy noun chunks; NLTK `{<DT>?<JJ>*<NN.*>+}` outputs `'sister'` instead of `'her sister'`; `{<DT\|PRP\$>?<JJ>*<NN.*>+}` repairs `'her sister'`; both taggers label `"man"` as `NN`/`NOUN` in `"The old man the boats."` |
| Part D | `"charge"` tagged `VERB`, `NOUN`, `VERB` across 3 sentences; `nlp.meta["performance"]` reports `tag_acc` `0.9729`, `dep_las` `0.8992`, `ents_f` `0.8433` |
| Challenge | 9 / 25 abstracts with a triple; entities `{'PERSON': 25, 'ORG': 50, 'GPE': 33}`; first empty abstract `CNet Technology`; 3 `GPE` spans vs. 1 `ORG` span |

## Before you start

- **Runtime:** CPU (use a CPU runtime on Colab to preserve GPU quota). No API key is needed.
- **Data:** The Challenge uses `../data/anchor-dbpedia6.csv` (`Derived from Wikipedia via DBpedia-14, Zhang et al. 2015, CC BY-SA 3.0`), bundled in this repository.
- **Local (`uv`):** Run `uv sync` in the repository root if you have not already, open `07_Linguistic_Structure/07_linguistic_structure.ipynb`, and select the `.venv` Python kernel.
- **Google Colab (browser or VS Code extension):** Click the **Open in Colab** badge above (or select a Colab CPU kernel in VS Code) and run the Setup cell first to clone the repository and ensure `en_core_web_sm` 3.8.0 and NLTK `punkt_tab` / `averaged_perceptron_tagger_eng` are installed.
- **NLTK proxy error:** If NLTK 3.10+ raises `pathsec.urlopen` while downloading packages behind `NO_PROXY` or a corporate proxy, start Python with `NLTK_ALLOW_PROXIED_URLOPEN=1` (or `unset NO_PROXY no_proxy`).

## Resources

- [spaCy Linguistic Features](https://spacy.io/usage/linguistic-features): POS tagging, dependency parsing, noun chunks, and named entity recognition
- [spaCy English Models (`en_core_web_sm`)](https://spacy.io/models/en): model pipeline components and benchmark scores
- [spaCy displaCy Visualizers](https://spacy.io/usage/visualizers): rendering dependency trees to SVG and HTML
- [NLTK Chunking Guide (NLTK Book Ch. 7)](https://www.nltk.org/book/ch07.html): rule-based `RegexpParser` chunk grammars
- [DBpedia-14 Dataset Paper (Zhang et al., 2015)](https://arxiv.org/abs/1509.01626): source of the CC BY-SA 3.0 Wikipedia abstract sample

Next: [Lab 08: How to discover and evaluate topics in unlabeled text](../08_Topic_Discovery/README.md). Back to [Lab 06: How to score sentiment with rules, classifiers, and pretrained models](../06_Sentiment_Three_Ways/README.md) or [the lab list](../README.md).
