# Resources for Lab 09

## Dataset

Lab 09 uses the bundled CLINC150 dataset stored at the repository root (`../data/clinc150/`):

- `../data/clinc150/data_full.json`: `23,700` user utterances across `150` intents (`train`, `val`, `test`) plus out-of-scope splits (`oos_train`, `oos_val`, `oos_test`).
- `../data/clinc150/domains.json`: mapping from `10` domains (`banking`, `credit_cards`, `kitchen_and_dining`, `home`, `auto_and_commute`, `travel`, `utility`, `work`, `small_talk`, `meta`) to the `150` intent labels (`15` per domain).
- `../data/clinc150/LICENSE`: Creative Commons Attribution 3.0 Unported (**CC BY 3.0**).

Attribution: Stefan Larson et al., *An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction*, EMNLP-IJCNLP 2019 (`clinc/oos-eval`).

## Diagram

- `intent_rejection_flow.mmd`: Mermaid source for the two-stage inference and abstention gate shown in Part D.
- `intent_rejection_flow.svg`: Exported SVG embedded in `09_intent_rejection.ipynb`.
