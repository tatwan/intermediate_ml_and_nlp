# Lab 12: How to build and debug an LSTM sequence model in PyTorch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tatwan/intermediate_ml_and_nlp/blob/main/12_Lstm_Sequence_Models/12_lstm_sequence_models.ipynb)

**CPU (GPU faster) | API key: none | Practices: PyTorch RNN vanishing gradients, LSTM gate math, character windows, tensor shapes, and silent bugs**

## Goal

Measure why gradients vanish in a plain recurrent neural network (`nn.RNN`), verify scalar Long Short-Term Memory (`LSTM`) gate arithmetic against `nn.LSTMCell`, build shifted next-character windows from text, trace every tensor shape through `Embedding -> LSTM -> Linear`, and reproduce two silent PyTorch bugs. Passing `softmax` probabilities into `nn.CrossEntropyLoss` runs with zero errors while training loss stalls near `4.020` (instead of dropping to `1.700`), and `h_n` ignores `batch_first=True`.

Plain RNNs and LSTMs are **foundational sequence mechanisms** that overcome fixed-window Markov limits by passing a learned state vector from step to step. Modern language models use Transformer architectures, while LSTMs teach recurrence, gating, and compact sequence baselines.

## What you will learn

- Why plain `nn.RNN` gradients shrink exponentially across positions (falling below `1%` within `7` steps back) while an LSTM's additive cell state carries gradients dozens of steps further.
- How forget (`f`), input (`i`), candidate (`g`), and output (`o`) gates update cell state `c_t` and hidden state `h_t` (matching `nn.LSTMCell(1, 1)` within `1e-08`), using PyTorch's `(i, f, g, o)` concatenated weight order.
- How to build a sorted character vocabulary (`stoi` and `itos`) and shifted `(x, y)` next-character windows from raw text.
- How to trace exact tensor shapes `(B, T) -> (B, T, E) -> (B, T, H) -> (B, T, V)` plus `(1, B, H)` for `(h_n, c_n)`, and check untrained `CrossEntropyLoss` against `ln(V)`.
- How to diagnose two silent PyTorch bugs that run without raising an exception: applying `softmax` before `nn.CrossEntropyLoss`, and indexing `h_n[0]` as if `batch_first=True` applied to hidden states.

## Coming from

You can already manipulate PyTorch tensors, check `autograd` derivatives, build an `nn.Module`, and build counted Markov sequence models. This lab moves from fixed-window probability tables to recurrent neural sequence models so you can inspect every gate, tensor axis, and silent PyTorch failure before training a full text generator.

## What you will do

**Part A: Measure Vanishing Gradients in a Plain RNN.** Pass a 60-step random sequence through an untrained `nn.RNN(16, 64, batch_first=True)`, call `.backward()` from the final time step, and measure `xs.grad` norms by distance back (`< 1%` within `7` steps). Compare against `nn.LSTM` with default biases and positive forget-gate bias (`3.0`) on a log-scale plot.

**Part B: Verify LSTM Gate Arithmetic Against `nn.LSTMCell`.** Compute one scalar LSTM step (`x=1.0`, `h_prev=0.5`, `c_prev=0.4`) by hand in Python (`f=0.9241`, `i=0.8176`, `g=0.4621`, `o=0.7311`, `c_t=0.7475`, `h_t=0.4632`), copy the weights into `nn.LSTMCell(1, 1)` in `(i, f, g, o)` gate order, and confirm `max_abs_diff < 1e-07` (`1.06e-08`).

**Part C: Build Character Vocabularies and Shifted Windows.** Load *Alice's Adventures in Wonderland* (`144,337` characters, US public domain), build the `69`-character sorted vocabulary (`"Alice"` -> `[14, 54, 51, 45, 47]`), and slice shifted `(x, y)` next-character windows (`"Alice's Ad"` -> `"lice's Adv"`).

**Part D: Trace Every Shape Through Embedding, LSTM, and Linear.** Call `nn.Embedding(69, 64)`, `nn.LSTM(64, 256, batch_first=True)`, and `nn.Linear(256, 69)` directly on a `(4, 10)` batch (`(4, 10) -> (4, 10, 64) -> (4, 10, 256) -> (4, 10, 69)` with `(h_n, c_n)` at `(1, 4, 256)`), wrap into `CharLSTM(nn.Module)` (`351,877` parameters), and verify initial `CrossEntropyLoss` (`4.2374`) against `ln(69) = 4.2341`.

**Part E: Reproduce Two Silent PyTorch Bugs.** Train `CharLSTM` for `300` steps with raw logits (`4.222 -> 1.700`) versus `torch.softmax(logits, dim=-1)` before `nn.CrossEntropyLoss` (stalled near `4.020`), then compare `h_n[0]` (`(4, 256)`) against `h_n[:, 0, :]` (`(1, 256)`).

**Challenge.** The Challenge has two coding tasks. Each comes with hints you open one at a time, a starter cell with `# TODO:` gaps and a check cell that prints ✅ when your result matches. In the first, you swap `nn.LSTM` for `nn.GRU` in a `CharGRU` model and compare it with `CharLSTM`: `269,445` parameters instead of `351,877`, and a starting loss of `4.2773` near `ln(69) = 4.2341`. In the second, you stack two `nn.LSTM` layers and slice `h_n` of shape `(2, 4, 256)` by layer and by example: the top layer's final state matches the last step of `out`, and slicing by example gives both layers for example `0`. Worked answers are in [`solved/12_lstm_sequence_models_solved.ipynb`](solved/12_lstm_sequence_models_solved.ipynb).

## Checkpoints

| After | You should see |
|---|---|
| Setup | `PyTorch 2.15.0` (or your Colab PyTorch version), `device: cpu` (or `cuda` on a Colab GPU runtime), `data: ../data` |
| Part A | `nn.RNN` gradient drops below `1%` at `7` steps back (`0.0096`) and `1.41e-06` at `20` steps back; `nn.LSTM` (`forget_bias=3.0`) retains `0.5473` at `30` steps back |
| Part B | `f=0.9241`, `i=0.8176`, `g=0.4621`, `o=0.7311`, `c_t=0.7475`, `h_t=0.4632`; `nn.LSTMCell(1, 1)` matches within `1.06e-08` |
| Part C | `144,337` characters, `69` unique characters, `"Alice"` -> `[14, 54, 51, 45, 47]`, `Pair 0`: `"Alice's Ad"` -> `"lice's Adv"` |
| Part D | `(4, 10) -> (4, 10, 64) -> (4, 10, 256) -> (4, 10, 69)`; `h_n`, `c_n` `(1, 4, 256)`; `351,877` params; initial loss `4.2374` (`ln(69) = 4.2341`) |
| Part E | Raw logits drop `4.222 -> 1.700` over `300` steps while `softmax` first stalls at `4.020`; `h_n[0]` is `(4, 256)` vs. `h_n[:, 0, :]` at `(1, 256)` |
| Challenge | `CharGRU` has `269,445` params (no `c_n`) and initial loss `4.2773`; 2-layer `nn.LSTM` gives `h_n` `(2, 4, 256)` with `h_n[-1]` matching `out[:, -1, :]` |

## Before you start

- **Prerequisites:** Python 3, NumPy slicing, `matplotlib`, and basic PyTorch tensors (`nn.Module` and training loops). Complete [Lab 00](../00_Environment_Check/README.md) first if you have not verified your environment yet.
- **API keys & runtime:** None required. Runs in under a minute on CPU, and switches automatically to `cuda` on a Google Colab GPU runtime (browser or VS Code Colab extension). Saved outputs were recorded on CPU; GPU floating-point reductions may differ in the last decimal places.
- **Data:** Uses `data/book/carroll-alice.txt` (*Alice's Adventures in Wonderland*, Lewis Carroll, 1865, US public domain).
- **How to open:** Click **Open in Colab** above, open `12_Lstm_Sequence_Models/12_lstm_sequence_models.ipynb` in VS Code connected to a Colab runtime, or run `uv sync` locally at the repository root and select the `.venv` kernel.

## Resources

- [PyTorch `nn.LSTM` documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html): input, output, `(h_n, c_n)` shapes, `batch_first`, and gate parameter layout
- [PyTorch `nn.LSTMCell` documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTMCell.html): single-step gate equations and `(i, f, g, o)` weight ordering
- [PyTorch `nn.RNN` documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.RNN.html): Elman RNN recurrence and `tanh` nonlinearity
- [PyTorch `nn.GRU` documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html): gated recurrent unit without a separate cell state `c_t`
- [PyTorch `nn.CrossEntropyLoss` documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html): why targets and raw unnormalized logits are expected
- [PyTorch `nn.Embedding` documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html): integer ID lookup table for discrete tokens

Next: [Capstone: How to train, sample, and benchmark a sequence generator fairly](../Capstone_Text_Generation/README.md). Back to [the lab list](../README.md).
