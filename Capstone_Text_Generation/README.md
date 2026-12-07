# Capstone: How to train, sample, and benchmark a sequence generator fairly

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tatwan/intermediate_ml_and_nlp/blob/main/Capstone_Text_Generation/capstone_text_generation.ipynb)

**CPU (GPU recommended) | API key: none | Practices: positional sequence splits, PyTorch validation checkpointing, greedy/top-k/temperature decoding, Witten-Bell Markov baselines, and identical-target perplexity evaluation**

## Goal

Train a character-level `CharLSTM` with validation checkpointing, generate new text with greedy, `top-k`, and temperature decoding, and benchmark honestly against a Witten-Bell interpolated character Markov baseline on identical held-out targets. Validation loss reverses and rises after epoch 22 (`1.4578`), and at `T = 1.0` the Markov baseline generates a higher share of real book words (`86.0%` vs. `77.5%`) even though the `CharLSTM` predicts held-out characters better (`1.5724` vs. `1.6429` nats per character, or `4.82` vs. `5.17` perplexity, on the same `7,200` targets).

## What you will learn

- How to split sequential text by position (`90/5/5`) without leaking future characters across training windows.
- How to run an epoch training and validation loop in PyTorch, save the lowest-validation checkpoint (`model.eval()`), and diagnose overfitting from loss curves.
- How greedy (`argmax`), `top-k` (`k=5`), and temperature (`logits / T`) decoding reshape the next-character distribution and generated text from the same checkpoint and seed.
- How to build a smoothed character n-gram baseline (seeing where add-k smoothing stalls on long contexts, then using Witten-Bell interpolation) and score both models on the exact same held-out targets in both nats per character and perplexity (`exp(cross-entropy)`).
- Why sample fluency and book-word share alone cannot rank sequence models.

## Coming from

In earlier PyTorch labs, you built a five-line training loop on synthetic linear data and traced every tensor shape and gate inside `CharLSTM`. Here you put those pieces together on a complete book, add validation checkpointing, and evaluate the trained generator against a strong classical baseline without data leakage.

## What you will do

**Part A: Split Alice by Position and Train With Validation Checkpointing.** Load *Alice's Adventures in Wonderland* (`144,337` characters, `69` unique), split by position (`90/5/5`), inspect `CharLSTM` (`351,877` parameters), and run the 40-epoch training loop (or load the bundled epoch-22 checkpoint via `RUN_TRAINING = False`) to see validation loss bottom out at epoch `22` (`1.4578`) before rising to `1.6379`.

**Part B: Generate Text and Compare Greedy, Top-k, and Temperature Decoding.** Sample at training snapshots (epochs `1, 3, 10`), inspect the next-character logit and softmax table after `"said the Hatte"` across `T = 0.5, 1.0, 1.5`, and compare greedy (`argmax`), `top-5`, and temperature (`T = 0.5, 1.0, 1.5`) outputs from the same epoch-22 checkpoint (`seed = 43`).

**Part C: Build a Strong Character Markov Baseline.** Count character n-grams (`orders 1..8`) on `train_txt`, observe add-k smoothing peak at order `3` (`1.6831`) and collapse as unseen validation contexts reach `54.4%` at order `8`, and fit Witten-Bell interpolation peaking at order `4` (`1.5013`).

**Part D: Score Both Models Once on Identical Test Targets.** Evaluate `CharLSTM` and Witten-Bell order 4 on the exact same `72` non-overlapping `100`-character test windows (`7,200` targets) and report both nats per character and perplexity (`exp(cross-entropy)`): `1.5724` (`4.82` perplexity) vs. `1.6429` (`5.17` perplexity; `1.6340` / `5.12` on `test_txt[8:]`).

**Part E: Explain Why Sample Fluency Alone Misleads.** Measure book-word share and longest repeated substring across `20` seeds (`100..119`) for greedy (`100.0%` book words, `1` distinct sample, `131`-char loop), `top-5` (`86.3%`), `CharLSTM T=0.5` (`96.1%`), `CharLSTM T=1.0` (`77.5%`), and Witten-Bell order 4 (`86.0%`).

**Challenge.** There are two coding tasks. Each has hints you open one at a time, a starter cell with `# TODO:` gaps and a check cell that prints ✅ when your result matches. In the first, you write nucleus (`top-p`, `p = 0.9`) sampling for the epoch-22 checkpoint; across the 20 seeds it reaches `89.6%` book words, above `top-5` (`86.3%`). In the second, you train a smaller `CharLSTM` for 15 epochs on the first `40,000` characters of *Alice* and score it against Witten-Bell order 4 on the same `1,900` test targets, where the Markov baseline wins (`2.1275` vs. `2.37` nats per character). Worked answers are in [`solved/capstone_text_generation_solved.ipynb`](solved/capstone_text_generation_solved.ipynb).

## Checkpoints

| After | You should see |
|---|---|
| Part A | `351,877` parameters; `129,903` train / `7,217` val / `7,217` test chars; best validation loss `1.4578` at epoch `22` (`train 1.1268`), rising to `1.6379` by epoch `40` (`train 0.7761`) |
| Part B | After `"said the Hatte"`, `'r'` has logit `9.111` (`1.000` at `T=0.5`, `0.957` at `T=1.0`, `0.778` at `T=1.5`); greedy enters an `"and the words "` loop |
| Part C | Add-k peaks at order `3` (`1.6831`, `k=0.01`) with `54.4%` unseen contexts at order `8`; Witten-Bell peaks at order `4` (`1.5013`) |
| Part D | On `7,200` identical window targets: `CharLSTM` `1.5724` nats/char (`4.82` perplexity) vs. Witten-Bell order 4 `1.6429` (`5.17` perplexity; `1.6340` / `5.12` on `test_txt[8:]`) and add-k order 3 `1.7814` (`5.94` perplexity) |
| Part E | Over 20 seeds (`100..119`): greedy `100.0%` (`1` distinct, `131`-char repeat), `T=0.5` `96.1%`, `top-5` `86.3%`, Witten-Bell order 4 `86.0%`, `T=1.0` `77.5%` |
| Challenge | `top-p (0.9)` yields `20` distinct samples, `89.6%` book words, `8.2` mean repeat; on the `40,000`-char subset (`1,900` targets), 15-epoch `CharLSTM(V, emb=32, hidden=128)` scores `2.3654` (`10.65` ppl) vs. Witten-Bell order 4 `2.1275` (`8.39` ppl) |

## Before you start

- **Prerequisites:** Familiarity with PyTorch tensors, `nn.Module`, `nn.LSTM`, and `nn.CrossEntropyLoss`. Complete [Lab 00](../00_Environment_Check/README.md) first if you have not verified your environment yet.
- **API keys & runtime:** None required. The 40-epoch training loop takes about 2.5 minutes on CPU and seconds on a Colab GPU (or set `RUN_TRAINING = False` to load the bundled epoch-22 checkpoint in `resources/charlstm_epoch22.pt`). Saved outputs and generated samples were recorded on CPU; on a Colab GPU, floating-point reductions vary slightly in later decimal places and CUDA's random generator produces different sampled strings for the same seed.
- **Data:** Bundled in `../data/book/carroll-alice.txt` (*Alice's Adventures in Wonderland*, Lewis Carroll, 1865, US public domain via NLTK Gutenberg).
- **Open locally:** Run `uv sync` at the repository root, open `Capstone_Text_Generation/capstone_text_generation.ipynb` in VS Code or JupyterLab, select the `.venv` kernel, and run cells from the top. On Colab, click the **Open in Colab** badge above and run the Setup cell first.

## Resources

- [PyTorch `nn.LSTM` documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html): input, output, and `(h_n, c_n)` hidden-state shapes
- [PyTorch `nn.CrossEntropyLoss` documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html): nats-per-character cross-entropy from raw logits
- [PyTorch `torch.load` (`weights_only=True`)](https://docs.pytorch.org/docs/stable/generated/torch.load.html): safe tensor-only checkpoint loading
- [Holtzman et al., *The Curious Case of Neural Text Degeneration* (ICLR 2020)](https://arxiv.org/abs/1904.09751): greedy repetition loops and nucleus (`top-p`) sampling
- [Witten & Bell (1991), *The Zero-Frequency Problem*](https://ieeexplore.ieee.org/document/87292): Witten-Bell interpolation smoothing for character language models

Back to [the lab list](../README.md).
