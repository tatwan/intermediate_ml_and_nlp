# Lab 00: How to set up and check your environment

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tatwan/intermediate_ml_and_nlp/blob/main/00_Environment_Check/00_environment_check.ipynb)

**CPU or GPU | API key: none | Practices: local and Colab setup | Run first**

## Goal

Set up a working Python environment for every lab in this repository on your chosen route, and verify it in one run. This guide covers three routes: local `uv`, Google Colab in your browser, and VS Code connected to a Colab runtime. When the notebook's last cell prints ✅ on every line, your packages, language data, pinned models, and datasets are ready for Lab 01.

## What you will learn

- How to install the course environment locally with `uv` (or `pip`), in Google Colab in the browser, or in VS Code with the Google Colab extension.
- How to pick a CPU or T4 GPU runtime in Colab so you save GPU quota for neural and transformer labs.
- How to download the NLTK tokenizer (`punkt_tab`) and corpus data, load the `spaCy` `en_core_web_sm` pipeline, and cache pinned Hugging Face and GloVe models.
- How to verify the bundled datasets against their SHA-256 hashes and confirm PyTorch device detection.
- How to diagnose and fix a failed check using the troubleshooting tables.

**Run this first:** set up your chosen route, then run every cell in `00_environment_check.ipynb` from the top. If any line in the last cell shows ❌, check the troubleshooting tables below and in the notebook.

## Before you start

No lab in this repository uses a paid API key. Every lab runs on CPU, and code uses a GPU automatically when one is available (`device = "cuda" if torch.cuda.is_available() else "cpu"`).

## Choose a route

| Route | Use it when | You need |
|---|---|---|
| **A. Local with `uv`** (recommended on your own machine) | You want exact locked versions (`uv.lock`) on your laptop | VS Code (Python and Jupyter extensions) or JupyterLab, Git or a ZIP download |
| **B. Google Colab in the browser** | You want zero local setup or need a cloud T4 GPU | A Google account and a browser |
| **C. VS Code with the Google Colab extension** | You want to edit notebooks in local VS Code while running Python on a Colab CPU or GPU runtime | VS Code with the official **Google Colab** extension (`Google.colab`) and a Google account |

Route A installs the exact locked versions from `uv.lock`, matching the saved outputs in every notebook. Routes B and C run on Google's remote container and install missing packages from compatible ranges; Part A prints the versions installed in your active runtime.

---

## Route A: Local with `uv`

[`uv`](https://docs.astral.sh/uv/) installs Python 3.13 and every pinned package into a local `.venv` folder inside the repository without changing the rest of your machine.

**1. Install `uv`** (once per machine). On macOS or Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Open a new terminal and confirm `uv --version` prints a version number.

**2. Get the repository.** With Git:

```bash
git clone https://github.com/tatwan/intermediate_ml_and_nlp.git
cd intermediate_ml_and_nlp
```

Without Git, download the repository ZIP from GitHub, unzip it, and open a terminal inside the unzipped folder.

**3. Install Python and packages:**

```bash
uv sync
```

`uv sync` reads `.python-version` (`3.13`) and `uv.lock`, installs Python 3.13 if needed, and builds `.venv` inside the repository.

*Alternative with `pip`:* If your machine blocks `uv`, install Python 3.12 or 3.13, create a virtual environment (`python3 -m venv .venv` on macOS/Linux, or `py -m venv .venv` on Windows), activate it (`source .venv/bin/activate` on macOS/Linux, or `.venv\Scripts\activate` on Windows), and run:

```bash
pip install -r requirements.txt ipykernel
```

`ipykernel` lets VS Code and JupyterLab run notebooks inside `.venv`. It stays out of `requirements.txt` because Colab ships its own kernel runtime. On Linux, standard PyPI `torch` wheels bundle CUDA runtime libraries (~3 GB total download).

**4. Open the notebook and pick the `.venv` kernel.** Open the repository folder in VS Code (**File -> Open Folder**), open `00_Environment_Check/00_environment_check.ipynb`, click **Select Kernel** at the top right, choose **Python Environments**, and pick `.venv` (Python 3.13).

If you prefer JupyterLab in a browser, launch it from the repository folder:

```bash
uv run --with jupyterlab jupyter lab
```

**5. Run the notebook** from the top (**Run All**) and read the final summary cell.

---

## Route B: Google Colab in the browser

**1. Open the notebook.** Click the **Open in Colab** badge at the top of this README. If you open the notebook without GitHub access, upload `00_environment_check.ipynb` and a `data.zip` archive of `data/` into the Colab file sidebar and unzip it (`!unzip -q data.zip`), or mount Google Drive with your copy of `data/`. Do not drag nested folders directly into the sidebar, because browser uploads flatten folder structure.

**2. Choose CPU vs. T4 GPU runtime.** Open **Runtime -> Change runtime type**:

- Choose **CPU** for Lab 00 and classical labs (`01`–`03`, `05`, `07`–`09`, `11`) so you save free Colab GPU quota.
- Choose **T4 GPU** when you run neural and transformer labs (`04`, `06`, `10`, `12`, and `Capstone_Text_Generation`).

**3. Run the notebook from the top** (**Runtime -> Run all**). Each Colab session starts on a fresh remote Linux container, so the setup cell clones the repository for `data/` if it is missing and installs only the packages Colab does not ship by default (`en_core_web_sm`, `gensim`, `pyLDAvis`, and `sentence-transformers`; `spacy` is already preinstalled).

---

## Route C: VS Code with the Google Colab extension

This route lets you work in local VS Code while Python executes on Google's remote Colab servers.

**1. Install the extension.** In VS Code, install Google's official [Google Colab extension](https://marketplace.visualstudio.com/items?itemName=Google.colab) (`Google.colab`) alongside the Python and Jupyter extensions.

**2. Open the repository and notebook.** Follow Route A step 2 to clone or download `intermediate_ml_and_nlp` locally, then open `00_Environment_Check/00_environment_check.ipynb`.

**3. Connect to a Colab kernel.** Click **Select Kernel** at the top right, choose **Colab -> Auto Connect** (or pick a specific CPU or GPU runtime), and sign in with your Google account when prompted. Keep a CPU runtime for classical labs and switch to a GPU runtime for Labs `04`, `06`, `10`, `12`, and the Capstone.

**4. Run the notebook from the top.** Python executes inside Google's remote `/content` container rather than on your local disk, so edits to local files in VS Code Explorer are not automatically visible inside the Colab kernel. The setup cell clones the repository for `data/` and installs only the missing Colab packages (`en_core_web_sm`, `gensim`, `pyLDAvis`, and `sentence-transformers`; `spacy` is already preinstalled) there on first run.

---

## What the notebook checks

**Setup.** Detects Colab vs. local execution, sets `device = "cuda" if torch.cuda.is_available() else "cpu"`, clones the repository for `data/` and installs missing packages on Colab, and sets `DATA_DIR`.

**Part A: Check Python and Package Versions.** Verifies Python (`3.12`–`3.13`) and prints installed versions for all 14 core packages (`numpy`, `scipy`, `pandas`, `matplotlib`, `scikit-learn`, `nltk`, `spacy`, `en-core-web-sm`, `gensim`, `pyLDAvis`, `transformers`, `tokenizers`, `sentence-transformers`, `torch`).

**Part B: Download and Verify NLTK and spaCy Data.** Downloads the six NLTK packages (`punkt_tab`, `averaged_perceptron_tagger_eng`, `vader_lexicon`, `wordnet`, `omw-1.4`, `stopwords`), checks `19` NLTK tokens on a sample support sentence, and confirms `en_core_web_sm` loads with `6` pipeline components.

**Part C: Verify Hugging Face Tokenizers, Sentiment Model, and Sentence Embeddings.** Loads pinned revisions of `openai-community/gpt2` (BPE tokenizer), `distilbert/distilbert-base-uncased-finetuned-sst-2-english` (`NEGATIVE` sentiment prediction), and `sentence-transformers/all-MiniLM-L6-v2` (`(2, 384)` embeddings).

**Part D: Verify Pretrained GloVe Vectors, PyTorch Device, and pyLDAvis.** Loads `glove-wiki-gigaword-50`, checks the nearest neighbors of `"album"`, runs a small PyTorch matrix product on `device`, and verifies `pyLDAvis.gensim_models.prepare(..., mds="mmds")` on a two-document LDA model.

**Part E: Verify Course Datasets.** Checks all `7` files in `data/` against their SHA-256 hashes and verifies exact record counts (`3,000` DBpedia abstracts, `3,000` UCI sentences, `23,700` CLINC150 utterances across `10` domains, and `144,337` characters in *Alice's Adventures in Wonderland*).

**Check that you are ready.** Prints one ✅ or ❌ line for every check.

## Checkpoints

| After | You should see |
|---|---|
| Setup | `Data folder: ../data \| Device: cpu \| Colab: False` (on Colab: `data` and `Colab: True`) |
| Part A | `Python 3.13.15 \| missing: none` (Python `3.12`–`3.13`) |
| Part B | `19` NLTK tokens, `VADER` compound `-0.3412`, `198` stop words, and `6` spaCy pipeline components |
| Part C | `GPT-2` BPE tokens (`26` IDs), DistilBERT `NEGATIVE` (`0.9998`), and `(2, 384)` embeddings (cosine similarity `0.6190`) |
| Part D | GloVe nearest neighbor of `"album"` is `'song'` (`0.9297`); PyTorch `2.15.0` (or your Colab version), matrix shape `(2, 2)`; `pyLDAvis` `prepare(..., mds="mmds")` shape `(2, 5)` |
| Part E | `7 of 7 data files match \| changed: none` and `3,000` / `3,000` / `23,700` (`10` domains) / `144,337` chars |
| Final summary | ✅ on all `11` checks |

## Troubleshooting the setup

The notebook includes a troubleshooting table for failed code checks. Use this table for problems before the notebook runs:

| Symptom | Likely cause | Fix |
|---|---|---|
| `command not found: uv` | Terminal opened before `uv` was added to `PATH` | Open a new terminal, or run `source $HOME/.local/bin/env` on macOS/Linux |
| `uv sync` or `pip install` fails with TLS or connection errors | Corporate proxy or firewall blocks PyPI | Try another network, configure your proxy certificate, or use Route B (browser Colab) |
| `externally-managed-environment` with `pip` | `pip` ran in the system Python instead of `.venv` | Create and activate `.venv` first (`source .venv/bin/activate` on macOS/Linux, or `.venv\Scripts\activate` on Windows), then run `pip install` |
| NLTK download raises `Security Violation [pathsec.urlopen]` | NLTK 3.10+ blocks downloads when proxy variables or `NO_PROXY` / `no_proxy` are set | Run `unset NO_PROXY no_proxy` (or set `NLTK_ALLOW_PROXIED_URLOPEN=1` on a trusted proxy) before launching Python |
| `ModuleNotFoundError` at Setup, Part B, C, or D (or Part A prints `MISSING`) | Notebook is attached to the system Python kernel instead of `.venv` | Click **Select Kernel -> Python Environments** and choose `.venv` (or **Colab** for Route C) |
| Colab kernel missing in VS Code | Google Colab extension is not installed or signed in | Install `Google.colab` in VS Code Extensions and sign in under **Select Kernel -> Colab** |
| Setup fails because `data/` is missing after an idle timeout | Remote Colab container reset after inactivity | Re-run the Setup cell from the top (or re-upload and unzip `data.zip` if you uploaded files manually) |

## Resources

- [uv documentation](https://docs.astral.sh/uv/guides/projects/): installing `uv` and syncing `pyproject.toml` and `uv.lock`
- [VS Code Jupyter Notebooks](https://code.visualstudio.com/docs/datascience/jupyter-notebooks): selecting a `.venv` kernel
- [Google Colab VS Code Extension](https://marketplace.visualstudio.com/items?itemName=Google.colab): connecting VS Code to a Colab CPU or GPU runtime
- [NLTK Data installation](https://www.nltk.org/data.html): downloading corpora and `punkt_tab` tokenizer tables
- [spaCy Models](https://spacy.io/usage/models): installing and loading `en_core_web_sm`
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/en/main_classes/pipelines): `pipeline` and pinned model revisions
- [Sentence Transformers](https://www.sbert.net/docs/sentence_transformer/usage/semantic_textual_similarity.html): computing sentence embeddings and cosine similarity
- [PyTorch](https://docs.pytorch.org/docs/stable/notes/cuda.html): device-agnostic CPU and CUDA execution

Next: [Lab 01: How to tokenize and normalize text without losing meaning](../01_Tokenize_And_Normalize/README.md). Back to [the lab list](../README.md).
