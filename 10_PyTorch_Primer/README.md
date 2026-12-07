# Lab 10: How to build and train a model from scratch in PyTorch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tatwan/intermediate_ml_and_nlp/blob/main/10_PyTorch_Primer/10_pytorch_primer.ipynb)

**CPU or GPU | API key: none | Practices: PyTorch tensors, autograd differentiation, nn.Module design, and training-loop debugging**

## Goal

Create and move PyTorch tensors, verify autograd derivatives against hand calculus, define an `nn.Module`, and run and debug the five-line training loop on synthetic linear data. When you remove `optimizer.zero_grad()`, the loop still finishes 100 epochs with zero errors while accumulated gradients make the fitted slope swing and miss the least-squares line (`2.285` instead of `2.929`).

## What you will learn

- How PyTorch tensors store shape, data type, and device placement, and when `torch.from_numpy()` shares memory with a NumPy array.
- How `requires_grad=True` builds a computation graph whose `.backward()` gradients match hand-computed partial derivatives (and why `.grad` must be reset between passes).
- How to define learnable parameters inside an `nn.Module` subclass (`__init__` and `forward`) and verify one `SGD` update step by hand.
- How the five-line training loop (`zero_grad`, forward, loss, `backward`, `step`) minimizes loss over 100 epochs and matches closed-form least squares.
- How to diagnose silent training-loop bugs from loss curves: missing `optimizer.zero_grad()`, an exploding learning rate (`lr=1.5`), and a crawling learning rate (`lr=0.001`).

## Coming from

You already slice NumPy arrays and call scikit-learn's `.fit()` and `.predict()` on feature matrices. This lab opens the training loop that `.fit()` runs behind the scenes so you can inspect every tensor, gradient, parameter update, and silent failure in PyTorch before building sequence models.

## What you will do

**Part A: Create, Slice, Share, and Move Tensors.** Inspect a 2 × 3 `float32` tensor's `.shape`, `.dtype`, `.ndim`, and `.device`, run `dim=0`/`dim=1` reductions and `t @ t.T`, test shared CPU memory with `torch.from_numpy()`, and move a tensor with `.to(device)`.

**Part B: Check Autograd Against Hand Derivatives.** Compute `y = w * x + b` (`w=2.0, b=1.0, x=3.0`) and verify `.backward()` against hand derivatives (`dy/dw = 3.0`, `dy/db = 1.0`), then reset `.grad = None` and check the chain-rule gradients of squared loss `L = (y - 10.0) ** 2` (`-18.0` and `-6.0`).

**Part C: Define an `nn.Module` and Take One Step by Hand.** Generate `100` synthetic points from `y = 3x + 2 + 0.3 * noise`, compute the `np.polyfit` least-squares reference (`2.9307`, `2.0000`), build `LinearRegression(nn.Module)` (`2` parameters), and run one manual `SGD(lr=0.1)` update inspecting weights and loss before and after.

**Part D: Run the Five-Line Training Loop.** Train for 100 full-batch epochs with `SGD(lr=0.1)`, plot the loss curve and fitted line against closed-form least squares, and compare final weights (`2.9290`, `2.0000`) against `np.polyfit`.

**Part E: Reproduce Silent Training-Loop Bugs.** Omit `optimizer.zero_grad()` to observe gradient accumulation and weight oscillation (`weight = 2.2850`), then compare extreme learning rates (`lr=1.5` exploding to `inf` and `lr=0.001` crawling at `2.4806`) with side-by-side loss curves and a diagnosis table.

**Challenge.** Two coding tasks, each with hints you open one at a time, a starter cell with `# TODO:` gaps, a check cell that prints ✅ when your result matches, and an **Explain** question. In the first, you train the Part C model with `Adam(lr=0.1)` and compare it with `SGD(lr=0.1)`: both reach a loss of about `0.0598` by epoch 100, and the model predicts on new inputs in eval mode, inside `torch.no_grad()`. In the second, you fit a parabola with a two-layer `nn.Module` that has `nn.ReLU()` between its layers: `QuadraticNet` (`49` parameters) reaches an MSE of `0.0290`, while `LinearRegression` stalls at `1.6773`. Worked answers are in [`solved/10_pytorch_primer_solved.ipynb`](solved/10_pytorch_primer_solved.ipynb).

## Checkpoints

| After | You should see |
|---|---|
| Setup | `PyTorch 2.15.0 (or your Colab PyTorch version) \| device: cpu (or cuda on a Colab GPU runtime)` |
| Part A | `torch.Size([2, 3])`, `torch.float32`, `sum(dim=0)` = `[5.0, 7.0, 9.0]`, `t @ t.T` = `[[14.0, 32.0], [32.0, 77.0]]`, `a[0, 0]` updated to `100`, `t.to(device).device` prints `cpu` (or `cuda:0` on GPU) |
| Part B | `y = 7.0` (`dy/dw = 3.0`, `dy/db = 1.0`); after resetting `.grad`, `loss = 9.0` (`dL/dw = -18.0`, `dL/db = -6.0`) |
| Part C | `2` parameters (`0.764539`, `0.830008`), step-1 grads `(-1.566922, -2.477066)`, updated weights `(0.921231, 1.077715)`, loss `3.205843` → `2.419009` |
| Part D | Epoch 100 loss `0.059688`, `weight = 2.9290`, `bias = 2.0000` (least-squares `slope = 2.9307`, `MSE = 0.059687`) |
| Part E | Missing `zero_grad()` hits `0.0837` at epoch `18` then swings to `1.1163` (`weight = 2.2850`); `lr=1.5` hits `inf`; `lr=0.001` stalls at `2.4806` |
| Challenge | `Adam(lr=0.1)` converges to `0.0598` (`weight = 2.9424`); `QuadraticNet` (`49` params) reaches `MSE = 0.0290` vs. `1.6773` for `LinearRegression` |

## Before you start

- **Prerequisites:** Python 3, NumPy array slicing, and `matplotlib` plotting. Complete [Lab 00](../00_Environment_Check/README.md) first if you have not verified your environment yet.
- **API keys & runtime:** None required. Runs in seconds on CPU, and switches automatically to `cuda` if you open it on a Google Colab GPU runtime (browser or VS Code Colab extension). Saved outputs were recorded on CPU; GPU floating-point reductions may differ in the last decimal places.
- **Data & diagram:** Generates small synthetic datasets in memory (`torch.Generator().manual_seed(42)`); diagram source and SVG live in `resources/`.
- **How to open:** Click **Open in Colab** above, open `10_PyTorch_Primer/10_pytorch_primer.ipynb` in VS Code connected to a Colab runtime, or run `uv sync` locally at the repository root and select the `.venv` kernel.

## Resources

- [PyTorch: Tensors tutorial](https://pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html): tensor creation, attributes, indexing, and NumPy memory sharing
- [PyTorch: Automatic Differentiation (`torch.autograd`)](https://pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html): computational graphs, `.backward()`, and gradient accumulation
- [PyTorch: Build the Neural Network (`nn.Module`)](https://pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html): subclassing `nn.Module`, defining layers, and inspecting parameters
- [PyTorch: Optimizing Model Parameters](https://pytorch.org/tutorials/beginner/basics/optimization_tutorial.html): the training loop, loss functions, and optimizers
- [PyTorch: `torch.optim` documentation](https://pytorch.org/docs/stable/optim.html): `SGD`, `Adam`, `zero_grad()`, and `step()` reference

Next: [Lab 11: How to model token sequences and hidden tags with probabilities](../11_Markov_And_HMM/README.md). Back to [the lab list](../README.md).
