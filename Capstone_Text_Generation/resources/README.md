# Capstone Resources

This folder holds the bundled `CharLSTM` checkpoint for `Capstone_Text_Generation` so learners can inspect generation, decoding, and benchmarking immediately with `RUN_TRAINING = False` (or reproduce the 40-epoch training run with `RUN_TRAINING = True`).

## Bundled checkpoint: `charlstm_epoch22.pt`

- **Model:** `CharLSTM(vocab_size=69, emb=64, hidden=256, layers=1)` (`351,877` parameters)
- **Training recipe:** `Adam(lr=2e-3)`, `clip_grad_norm_=1.0`, `SEQ=100`, `STRIDE=50` (`2,597` training windows), `BATCH=64`, `EPOCHS=40`, `SEED=42`
- **Saved contents:** Pure tensors and Python primitives only (`state_dict`, `chars`, `epoch`, `val_loss`, `test_loss`, `history`, `epoch_snapshots` for epochs `1, 3, 10`), compatible with `torch.load(..., map_location=device, weights_only=True)` with zero warnings.
- **Metrics:**
  - Best epoch: `22`
  - Epoch-22 training loss: `1.1268` nats/char
  - Epoch-22 validation loss: `1.4578` nats/char
  - Epoch-22 test loss: `1.5724` nats/char (`4.82` perplexity on `72` non-overlapping `100`-character windows)
  - Epoch-40 final loss: `0.7761` train / `1.6379` val
- **Size:** `5,641,281` bytes
- **SHA-256:** `9641b623a08138204d8b9d6857aa5a3f802e83d93c2be1bb04fb83ee7deb04eb`

## Source text provenance

Trained on `../../data/book/carroll-alice.txt` (*Alice's Adventures in Wonderland* by Lewis Carroll, 1865), extracted from the NLTK Gutenberg selection (`144,337` characters after dropping the title header line; **public domain in the United States**).
