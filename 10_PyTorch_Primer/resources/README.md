# Resources for Lab 10

## Data

Lab 10 generates small synthetic datasets in memory with a fixed `torch.Generator().manual_seed(42)` so every number can be checked against closed-form least squares (`numpy.polyfit`) and exact analytical functions. No external dataset files are needed.

## Diagram

- `training_loop.mmd`: Mermaid source for the five-line training loop cycle shown in Part D.
- `training_loop.svg`: Exported SVG embedded in `10_pytorch_primer.ipynb`.
