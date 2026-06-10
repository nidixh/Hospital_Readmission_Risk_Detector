# Model comparison

Ranking metrics are calibration-invariant (calibration changes probabilities, not order). All three models tie within ~0.01 val PR-AUC, so we ship the gradient-boosted trees: comparable accuracy (it won on test), faster inference, easier to calibrate/explain, and no PyTorch in the serving image. The MLP confirms a neural net does not beat trees here -- the expected result on tabular data.

| Model | Val PR-AUC | Val ROC-AUC | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|---|
| `torch_mlp` | 0.165 | 0.651 | 0.169 | 0.643 |
| `hist_gbm` **(production)** | 0.164 | 0.644 | 0.170 | 0.646 |
| `logreg` | 0.153 | 0.642 | 0.165 | 0.640 |

**Production** (`hist_gbm`, isotonic-calibrated) at the cost-based threshold = **0.094** (FN:FP = 10:1):

- Test PR-AUC **0.161**, ROC-AUC **0.644**, Brier 0.079
- At threshold: precision **0.131**, recall **0.617**, F2 0.355
- Confusion matrix: TP=776 FP=5131 FN=481 TN=7610
