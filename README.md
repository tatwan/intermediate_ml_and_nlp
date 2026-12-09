![Gemini_Generated_Image_7lmq7t7lmq7t7lmq](images/Gemini_Generated_Image_7lmq7t7lmq7t7lmq.jpeg)

# Intermediate Machine Learning and Natural Language Processing: labs

Hands-on notebooks for turning text into numbers and building classic, probabilistic, and PyTorch sequence models in
Python. Each lab stands on its own with bundled data and runs on CPU with no API keys. You inspect raw inputs, catch
bugs that do not raise an error on small examples, and verify outputs against real data. The embedding, transformer,
and neural labs also use a GPU automatically when one is available, such as a Google Colab runtime in your browser or
connected inside VS Code.

## The labs

| Lab | What you do | Runtime |
|---|---|---|
| [00_Environment_Check](00_Environment_Check/) | Verify packages, NLTK data, spaCy model, Hugging Face model files, and datasets | CPU or GPU |
| [01_Tokenize_And_Normalize](01_Tokenize_And_Normalize/) | Compare word and subword tokenizers, check lemmas, and protect negators from stop lists | CPU |
| [02_Count_And_Tfidf_Matrices](02_Count_And_Tfidf_Matrices/) | Build count and smoothed TF-IDF matrices by hand and compare sparse rows with cosine similarity | CPU |
| [03_Search_Keywords_And_Ngrams](03_Search_Keywords_And_Ngrams/) | Rank documents with lexical search, extract keywords, and filter rare bigrams with `min_df` | CPU |
| [04_Word_And_Sentence_Embeddings](04_Word_And_Sentence_Embeddings/) | Train Word2Vec, probe GloVe, and compare Doc2Vec with sentence embeddings | CPU (GPU faster) |
| [05_Classify_And_Cluster](05_Classify_And_Cluster/) | Fit a leak-free classifier, compare Logistic Regression with Multinomial Naive Bayes under class imbalance, and cluster normalized vectors | CPU |
| [06_Sentiment_Three_Ways](06_Sentiment_Three_Ways/) | Score reviews with VADER, a trained classifier, and a DistilBERT pipeline | CPU (GPU faster) |
| [07_Linguistic_Structure](07_Linguistic_Structure/) | Extract POS tags, dependencies, and entities with spaCy and test NLTK chunk grammars | CPU |
| [08_Topic_Discovery](08_Topic_Discovery/) | Fit LSA, NMF, and Gensim LDA, evaluate topic count and seed drift, and inspect pyLDAvis | CPU |
| [09_Intent_Rejection](09_Intent_Rejection/) | Train a 150-intent classifier and choose an out-of-scope rejection threshold on a validation set | CPU |
| [10_PyTorch_Primer](10_PyTorch_Primer/) | Use tensors, verify autograd against calculus, build `nn.Module`, and debug `zero_grad()` | CPU or GPU |
| [11_Markov_And_HMM](11_Markov_And_HMM/) | Build a smoothed bigram model, factorize a Bayesian network, and run the Viterbi algorithm and an NLTK HMM | CPU |
| [12_Lstm_Sequence_Models](12_Lstm_Sequence_Models/) | Measure RNN vanishing gradients, verify LSTM gates, trace shapes, and catch softmax bugs | CPU (GPU faster) |
| [Capstone_Text_Generation](Capstone_Text_Generation/) | Train a character LSTM with validation checkpointing and benchmark it against a Markov model | CPU (GPU recommended) |
| [Bonus_Malicious_Urls](Bonus_Malicious_Urls/) | Bonus, self-study: classify URLs with hand-made features and character n-grams, catch a shortcut in the data, and test on unseen websites | CPU |

The classical scikit-learn, NLTK, spaCy, Gensim, and small linear-regression labs run fast on CPU, so keep them on a
CPU runtime and save Colab GPU time for Labs 04, 06, 12, and the Capstone.

## Setup

Each lab runs with no API keys across three setups:

- **Google Colab (browser):** Click the **Open in Colab** badge at the top of a lab README (choose a GPU runtime for
  faster runs on Labs 04, 06, 12, and the Capstone), then run the setup cell first.
- **VS Code with a Google Colab runtime:** Install the official **Google Colab** extension in VS Code, open a lab
  notebook, click **Select Kernel** and choose **Colab**, and connect to a CPU or GPU server.
- **Local with `uv`:** Run `uv sync` in the repository root, open the notebook you want to work through, and select the
  `.venv` Python kernel.

## How to read a lab

Each lab is a guided notebook. Read the markdown cells even when you run cells quickly: they explain why each step is
needed, show you the data before changing it, and spell out what each output proves and where it falls short. Every
lab ends with a short challenge for you to try on your own, and worked solutions are in each folder's `solved/`
directory for self-study.
