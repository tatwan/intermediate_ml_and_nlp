# Bonus Lab: How to detect malicious URLs from their text and test what the model learned

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tatwan/intermediate_ml_and_nlp/blob/main/Bonus_Malicious_Urls/bonus_malicious_urls.ipynb)

**CPU | API key: none | Practices: URL parsing, hand-made lexical features, character n-gram TF-IDF, combining sparse and dense features, shortcut detection, grouped train/test splits, and saving a fitted `Pipeline`**

## Goal

Classify 30,000 URLs as benign or malicious from their characters alone, then test whether the score holds up. A character n-gram model reaches `96.0%` accuracy and catches `91.5%` of the malicious URLs, yet one fact, whether the URL starts with `http://` or `https://`, predicts the label about as well as five hand-made features. Once we remove that fact and test on websites the model has never seen, recall falls to `72.2%`.

## What you will learn

- How `urllib.parse.urlparse` splits a URL into scheme, host, path and query, and why it finds no host when the scheme is missing.
- How to turn a URL into hand-made numbers (lengths, counts, an IP check) and train `LogisticRegression` on them.
- How `TfidfVectorizer(analyzer="char")` turns a URL into character n-grams, and how to stack those sparse columns with dense features using `hstack` and `MaxAbsScaler`, then inside one `Pipeline`.
- How to test whether a model relies on a shortcut: compare it with a one-rule baseline, then remove the shortcut from the input and measure again.
- How to measure performance on unseen websites with `GroupShuffleSplit`, grouping the URLs by host.
- How to save a fitted `Pipeline` with `joblib`, load it back and classify a new URL.

## Coming from

You can already turn text into TF-IDF vectors, train a classifier inside a `Pipeline`, read precision and recall, and use character n-grams on short, messy text. This bonus lab applies those tools to text that is not language, and asks a question the other labs leave open: when a classifier scores well, what did it learn?

## What you will do

**Part A: Read a URL the Way Python Parses It.** Parse three made-up URLs with `urlparse()` and see that `example.com/shop/item?id=42` has no host because it has no scheme. Load `30,000` URLs (`20,031` benign, `4,460` defacement, `4,403` phishing, `1,106` malware), read one of each type, and turn the types into a binary label.

**Part B: Describe Each URL With Five Hand-Made Numbers.** Compute length, host length, special characters, digits and an IP check, first on one URL and then on all of them. Find that `hostname_length` is `0` for `91.9%` of benign URLs, then train `LogisticRegression` on the five numbers (malicious recall `0.636`).

**Part C: Represent URLs as Character N-Grams.** Compare word tokens with character 4-grams on a real and a look-alike PayPal URL, build a `(21000, 257646)` character n-gram matrix, stack it with the five numbers and scale it with `MaxAbsScaler` (recall `0.915`), then rebuild the same steps as one `Pipeline` with `FeatureUnion` and `FunctionTransformer`.

**Part D: Measure How Much the URL Scheme Predicts the Label.** Count how often each type starts with `http://` (benign `8.1%`, defacement `100%`) or `www.` (benign `3.2%`, defacement `70.4%`), score a one-line rule that flags every URL with a scheme (recall `0.667`), strip the scheme and `www.` from every URL, and retrain: the five numbers fall to recall `0.076` and the n-gram model to `0.807`.

**Part E: Test on Websites the Model Has Never Seen.** Find that `51.4%` of test URLs share their host with a training URL, split by host with `GroupShuffleSplit`, and retrain: recall on unseen hosts is `0.722` (`0.703` to `0.761` across five other host splits), and you see what that number still leaves out.

**Part F: Save the Model and Classify a New URL.** Put the normalization step inside the pipeline, save it with `joblib`, load it back and score four new URLs. A look-alike login URL scores only `0.23`, and you see why this model, reading URL text alone, lets it through. An optional section starts a small Gradio demo.

**Challenge.** Two coding tasks, each with hints you open one at a time, a starter cell with `# TODO:` gaps and a check cell that prints ✅ when your result matches. In the first, you split Part E's result by type and find that phishing is the type the model misses most (`0.5791` recall, against `0.8377` for defacement). In the second, you swap the character n-grams for word tokens and see recall on unseen hosts fall to `0.645`. Worked answers are in [`solved/bonus_malicious_urls_solved.ipynb`](solved/bonus_malicious_urls_solved.ipynb).

## Checkpoints

| After | You should see |
|---|---|
| Part A | `urlparse("example.com/shop/item?id=42")` gives `netloc=''` and `hostname=None`; `30,000` URLs, `9,969` malicious (share `0.332`) |
| Part B | `hostname_length == 0` for `0.919` of benign and `0.334` of malicious URLs; five-number model: accuracy `0.856`, precision `0.903`, recall `0.636` |
| Part C | `(21000, 257646)` train matrix; n-grams + five numbers: accuracy `0.960`, precision `0.962`, recall `0.915`; `Pipeline` predictions identical (`True`) |
| Part D | One rule "starts with http": accuracy `0.834`, recall `0.667`; on clean URLs the five numbers reach recall `0.076` and the n-gram model `0.807` |
| Part E | `51.4%` of random-split test URLs share a host with training; on unseen hosts: accuracy `0.876`, precision `0.878`, recall `0.722` |
| Part F | Saved `url_classifier.joblib` (about `11` MB); malicious probability `0.012` for the Wikipedia page, `0.999` for the IP URL, `0.23` for the look-alike login URL |
| Challenge | Phishing recall `0.5791` on unseen hosts (defacement `0.8377`, malware `0.8427`); word tokens reach recall `0.645` with `42,043` words |

## Before you start

- **Prerequisites:** Python, pandas, and scikit-learn `TfidfVectorizer`, `LogisticRegression` and `Pipeline`. Labs 05 and 09 are the closest preparation. Complete [Lab 00](../00_Environment_Check/README.md) first if you have not checked your environment yet.
- **API keys and runtime:** None required. The whole notebook runs in under a minute on CPU; on Google Colab (browser or VS Code Colab extension), keep a **CPU** runtime.
- **Data:** `../data/malicious-urls-sample.csv`, a sample of `30,000` URLs from a public collection of benign and malicious URLs (source in [`../data/README.md`](../data/README.md)). ⚠️ It holds real malicious URLs: read them as text, never open them in a browser.
- **Files the lab writes:** Part F saves `url_classifier.joblib` (about 11 MB) next to the notebook. It is ignored by git.
- **Open locally:** Run `uv sync` at the repository root, open `Bonus_Malicious_Urls/bonus_malicious_urls.ipynb` in VS Code or JupyterLab, select the `.venv` kernel, and run cells from the top. On Colab, click the **Open in Colab** badge above and run the setup cell first.

## Resources

- [Python `urllib.parse`](https://docs.python.org/3/library/urllib.parse.html): `urlparse()` and its fields, including why a host needs a leading `//`
- [scikit-learn `TfidfVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html): `analyzer="char"`, `ngram_range`, `token_pattern` and `build_analyzer()`
- [scikit-learn `MaxAbsScaler`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MaxAbsScaler.html): scaling that keeps sparse matrices sparse
- [scikit-learn `FeatureUnion` and `ColumnTransformer`](https://scikit-learn.org/stable/modules/compose.html): combining feature steps inside one pipeline
- [scikit-learn grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html#group-k-fold): `GroupShuffleSplit` and keeping related rows on one side of a split
- [scikit-learn model persistence](https://scikit-learn.org/stable/model_persistence.html): saving with `joblib`, and the security caveat on loading
- [Geirhos et al., *Shortcut Learning in Deep Neural Networks* (2020)](https://arxiv.org/abs/2004.07780): why models learn shortcuts and how to test for them
- [Ma, Saul, Savage and Voelker, *Beyond Blacklists: Learning to Detect Malicious Web Sites from Suspicious URLs* (KDD 2009)](https://dl.acm.org/doi/10.1145/1557019.1557153): the classic study of lexical and host-based URL features

Back to [the lab list](../README.md).
