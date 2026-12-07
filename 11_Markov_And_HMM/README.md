# Lab 11: How to model token sequences and hidden tags with probabilities

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tatwan/intermediate_ml_and_nlp/blob/main/11_Markov_And_HMM/11_markov_and_hmm.ipynb)

**CPU | API key: none | Practices: bigram language models, add-one smoothing, Bayesian-network factorization, Viterbi decoding, and HMM POS tagging**

> **Note on current practice:** Counted word bigram language models and Hidden Markov Model (HMM) taggers are **labeled fundamentals** that teach sequential probability and dynamic programming before neural sequence models. In production NLP today, neural and transformer language models replace counted n-grams, and neural taggers (such as spaCy's `tok2vec` + `tagger` or transformer token classifiers) replace HMMs.

## Goal

Build and smooth a word bigram language model, compute a sentence's Bayesian-network tag-word probability, decode hidden part-of-speech tags with the Viterbi algorithm, and train an NLTK HMM tagger on real sentences. One unseen word pair (`"the screen is good"`) collapses the unsmoothed sentence probability to `0.0`, and Viterbi finds the exact best tag path using `9` trellis cells instead of enumerating all `27` tag combinations.

## What you will learn

- *(Labeled fundamental)* How counting adjacent word pairs (bigrams) scores and generates sequences via the chain rule and the first-order Markov assumption.
- Why zero counts break chain-rule products and how add-one (Laplace) smoothing redistributes probability mass from seen transitions to unseen ones.
- How a Bayesian network (`tag -> tag`, `tag -> word`) factorizes a tagged sentence into transition and emission probabilities as an unrolled Hidden Markov Model (HMM).
- How Viterbi dynamic programming finds the highest-probability tag sequence, matching brute-force enumeration and NLTK's `HiddenMarkovModelTagger`, and how generative HMMs contrast with discriminative Conditional Random Fields (CRFs).

## Coming from

Earlier labs represented text as unordered word counts, dense embeddings, or neural tensor operations. This lab models word order explicitly with conditional probabilities and shows how dynamic programming decodes hidden tag sequences before we move to neural recurrent models.

## What you will do

**Part A: Count Bigrams and Compute Sentence Probabilities.** Wrap the five-sentence `MINI` corpus (`d1` through `d5`) with `<s>` and `</s>`, inspect raw bigram `Counter` counts (`21` distinct bigrams, `10` history types) and row-normalized conditional probabilities `P(w_t | w_{t-1})` summing to `1.0`, compute `P("<s> the battery is good </s>") = 0.050000` (`0.050`) factor by factor, and sample short reviews until `</s>`.

**Part B: Fix Zero-Probability Sparsity With Smoothing.** Watch `"the screen is good"` collapse to `0.0` from one unseen transition (`"screen" -> "is"`), implement add-one smoothing (`V = 10` next-token types including `</s>`) lifting `"the screen is good"` to `0.000105`, and inspect where probability mass moved from seen transitions (`"the battery is good"` drops from `0.050000` to `0.000471`).

**Part C: Score Tagged Sentences as a Bayesian Network.** Define hidden POS states (`DET`, `NOUN`, `VERB`) with `INIT`, `TRANS` (`P(t_i | t_{i-1})`), and `EMIT` (`P(w_i | t_i)`), implement `joint(tags, words)` multiplying the `6` factors on `"the screen cracked"` (`('DET', 'NOUN', 'VERB')` -> `0.01377`, `~0.0138`), and compare the two competing parses of `"charge the battery"`: `('VERB', 'DET', 'NOUN')` (`0.012240`) vs. `('NOUN', 'DET', 'NOUN')` (`0.001224`).

**Part D: Decode the Best Tag Path With Viterbi.** Compare brute-force enumeration over all `3^3 = 27` tag sequences against a hand-written `3 x 3` Viterbi trellis and back-pointer table on `"charge the battery"` (`['VERB', 'DET', 'NOUN']`, `0.01224`, `9` cells instead of `27` paths), explain why brute force on a 20-word sentence checks `3^20` (about 3.5 billion) paths while Viterbi needs `3 + 19 * 3^2 = 174` steps, and verify on `"the charge lasts"` (`['DET', 'NOUN', 'VERB']`, `0.01377`).

**Part E: Train NLTK's HMM Tagger on *Alice*.** Cross-check `nltk.tag.hmm.HiddenMarkovModelTagger` against our hand Viterbi decoder, load `carroll-alice.txt` (Lewis Carroll, 1865, US public domain), tag sentences with `spaCy` `en_core_web_sm` (`pos_`), train `HiddenMarkovModelTrainer` with `LidstoneProbDist(fd, 0.1, bins)` on `823` sentences, and evaluate on `206` held-out sentences (`3,578` tokens): `88.2%` agreement with `spaCy` vs. `84.0%` most-frequent-tag baseline (noting this measures agreement with `spaCy`, not human gold labels), plus a conceptual comparison of generative HMMs and discriminative CRFs (`Naive Bayes : Logistic Regression :: HMM : CRF`).

**Challenge.** You work through two tasks, each with a short brief, three hints you open one at a time, a starter cell with `# TODO:` lines and a check cell that prints ✅ when your result matches. In Task 1 you add `"The screen is good."` as `d6` and re-score; the sentence then scores `0.026667` unsmoothed and `0.000549` with add-one. In Task 2 you compare `gamma = 0.01`, `0.1` and `1.0` on a validation split of the training sentences; `0.01` wins (`0.9132`) and reaches `0.8843` on `test_sents`. Worked answers are in [`solved/11_markov_and_hmm_solved.ipynb`](solved/11_markov_and_hmm_solved.ipynb).

## Checkpoints

| After | You should see |
|---|---|
| Setup | `DATA_DIR: ../data` (or `../../data` in `solved/`) |
| Part A | `10` distinct previous words (history types), `21` distinct bigrams, `V = 10` next-token types; rows after `<s>`, `the`, `battery`, `good` each sum to `1.00`; `P("<s> the battery is good </s>") = 0.050000`; all eight samples `(novel)` |
| Part B | `"the screen is good"` `0.000000` unsmoothed (`p("is", "screen") = 0/3`); add-one `p_add1("is", "screen") = 0.076923` with the row summing to `1.000000`; `"the screen is good"` `0.000000` -> `0.000105` and `"the battery is good"` `0.050000` -> `0.000471`; `'approved' in vocab?` `False` |
| Part C | All `INIT`, `TRANS` and `EMIT` rows sum to `1.0`; `"the screen cracked"` (`DET NOUN VERB`) = `0.01377` (`~0.0138`); `"charge the battery"` scores `0.012240` (`VERB DET NOUN`) vs. `0.001224` (`NOUN DET NOUN`), ratio `10.0x` |
| Part D | Brute force checks `27` combinations (`2` non-zero), best `('VERB', 'DET', 'NOUN')` at `0.012240`; Viterbi column 0 `DET = 0.0`, `NOUN = 0.06`, `VERB = 0.12` and path `['VERB', 'DET', 'NOUN']` (`0.01224`); `"the charge lasts"` decodes `['DET', 'NOUN', 'VERB']` (`0.01377`) in both decoders |
| Part E | NLTK `HiddenMarkovModelTagger` gives the same tags as our `viterbi()`; `1,029` *Alice* sentences: `823` train, `206` test, `3,578` test tokens; `16` HMM states; agreement with `spaCy` `0.8818` (`88.2%`) vs. `0.8396` (`84.0%`) most-frequent-tag baseline |
| Challenge | Task 1: `V_ext = 10`; `"the screen is good"` `0.026667` raw / `0.000549` add-one; `"the battery is good"` `0.071111` / `0.000888`. Task 2: `val_sub` scores `0.9132` (`gamma = 0.01`), `0.9101` (`0.1`), `0.8611` (`1.0`); `test_acc = 0.8843` (`88.4%`) |

## Before you start

- **Runtime:** CPU (use a CPU runtime on Colab to preserve GPU quota). No API key is needed.
- **Data:** Uses `../data/book/carroll-alice.txt` (*Alice's Adventures in Wonderland*, Lewis Carroll, 1865, US public domain, NLTK Gutenberg selection), bundled in this repository.
- **Local (`uv`):** Run `uv sync` in the repository root if you have not already, open `11_Markov_And_HMM/11_markov_and_hmm.ipynb`, and select the `.venv` Python kernel.
- **Google Colab (browser or VS Code extension):** Click the **Open in Colab** badge above (or select a Colab CPU kernel in VS Code) and run the Setup cell first to clone the repository and ensure `en_core_web_sm` `3.8.0` is installed.

## Resources

- [NLTK `nltk.tag.hmm` Documentation](https://www.nltk.org/api/nltk.tag.hmm.html): `HiddenMarkovModelTagger` and `HiddenMarkovModelTrainer` API reference
- [spaCy Linguistic Features](https://spacy.io/usage/linguistic-features): Universal POS tags (`pos_`) and modern neural tagging pipelines
- [Speech and Language Processing (Jurafsky & Martin), Ch. 3](https://web.stanford.edu/~jurafsky/slp3/3.pdf): N-gram language models, smoothing, and perplexity
- [Speech and Language Processing (Jurafsky & Martin), Ch. 3, Vol. II Ch. 17–18, and Appendix A](https://web.stanford.edu/~jurafsky/slp3/): Hidden Markov Models, Viterbi decoding, and Conditional Random Fields

Next: [Lab 12: LSTM sequence models](../12_Lstm_Sequence_Models/README.md). Back to [Lab 10: PyTorch primer](../10_PyTorch_Primer/README.md) or [the lab list](../README.md).
