# Part B, Stage 3: Neural-network challenger

Whether a neural network predicts cancelled orders well enough to replace, or stand next to, the
Stage 2 model. Everything here is produced by `scripts/partB_neural_challenger.py`.

> Each table is written by the script between hidden `BEGIN generated` and `END generated`
> markers. To change a number, re-run the script rather than editing the table. Everything
> outside the markers is analysis, written by hand.

**Protocol.** The test set never chooses anything. Every choice is made on the training set: the
network's on its validation set (20 percent of the training set), the Stage 2 models' thresholds on
out-of-fold training predictions. Test-set figures are reported only.

**The model to beat.** The best Stage 2 model is a logistic regression, not a tree: it had the highest
cross-validated PR-AUC of the five approaches (`reports/partB_cancel_risk.md`, section 4).

## 1. Data

The same training and test files as Stage 2, split further with
`train_test_split(test_size=0.2, stratify=cancelled, random_state=42)`.

<!-- BEGIN generated:sets -->

| Set                                      | Used for             | Orders | Cancelled | Share cancelled |
| ---------------------------------------- | -------------------- | ------ | --------- | --------------- |
| Fit part (80% of the training set)       | Learning the weights | 7,654  | 501       | 0.0655          |
| Validation set (20% of the training set) | Every choice         | 1,914  | 125       | 0.0653          |
| Test set                                 | Final figures only   | 2,392  | 157       | 0.0656          |

<!-- END generated:sets -->

The features come from the preprocessing steps saved in `models/cancel_pipeline.joblib`, so the network
sees exactly what the Stage 2 model sees. Those steps were fitted on the whole training set, including
the orders that are now the validation set. They never use `cancelled`, so the validation score gains
almost nothing from this, and the test set is not involved.

## 2. The network

Two hidden layers of 64 and 32 units, each one linear, then batch normalisation, then ReLU. The output
layer is linear only and gives one logit per order. All three linear layers start from He (Kaiming)
initialisation, with biases at zero. The code is `CancelMLP` in `src/cancel_mlp.py`.

### 2.1 Parameter count

A linear layer has inputs x outputs weights plus one bias per output. A batch-normalisation layer has one
scale and one shift per unit. The script asserts that the two totals are equal.

<!-- BEGIN generated:parameters -->

| Layer                               | Formula                                        | Parameters |
| ----------------------------------- | ---------------------------------------------- | ---------- |
| Linear, 30 to 64                    | 30 x 64 + 64                                   | 1,984      |
| Batch normalisation, 64             | 64 + 64                                        | 128        |
| Linear, 64 to 32                    | 64 x 32 + 32                                   | 2,080      |
| Batch normalisation, 32             | 32 + 32                                        | 64         |
| Linear, 32 to 1                     | 32 x 1 + 1                                     | 33         |
| **Total, by formula**         |                                                | 4,289      |
| **Total, counted by PyTorch** | `sum(p.numel() for p in model.parameters())` | 4,289      |

<!-- END generated:parameters -->

## 3. Training

### 3.1 Settings

<!-- BEGIN generated:settings -->

| Setting                                  | Value                                                                           |
| ---------------------------------------- | ------------------------------------------------------------------------------- |
| Loss                                     | `BCEWithLogitsLoss`: binary cross-entropy on the logits                       |
| Weight of a cancelled order (pos_weight) | 14.2774 = 7,153 completed / 501 cancelled orders of the fit part                |
| Optimiser                                | Adam, learning rate 0.001                                                       |
| Mini-batches                             | 256 orders, shuffled every epoch: 30 per epoch, the last one 230 orders         |
| Evaluation                               | The whole validation set at once, with `model.eval()` and `torch.no_grad()` |

<!-- END generated:settings -->

Each mini-batch goes through five steps, in this order (`train_one_epoch` in `src/cancel_mlp.py`):

1. `optimizer.zero_grad()`: clear the gradients left by the previous batch.
2. `logits = model(X_batch)`: the forward pass.
3. `loss = loss_fn(logits, y_batch)`: the loss.
4. `loss.backward()`: the backward pass, which computes the gradient of every parameter.
5. `optimizer.step()`: Adam moves every parameter a small step against its gradient.

The validation set is scored after every epoch by `predict_logits`, in evaluation mode (batch
normalisation then uses its running averages, not the batch's own) and inside `torch.no_grad()`, so no
gradients are tracked. The script asserts that the logits it returns carry no gradient.

### 3.2 First run: fixed learning rate, no early stopping

All 60 epochs at Adam's starting learning rate, to see what training does without a scheduler or
early stopping. Every fifth epoch and the best one are shown. The training loss is the average over the
epoch's mini-batches; the validation loss is measured at the end of the epoch.

<!-- BEGIN generated:first_run -->

| Epoch               | Training loss | Validation loss | Validation PR-AUC | Learning rate |
| ------------------- | ------------- | --------------- | ----------------- | ------------- |
| 5                   | 1.0184        | 1.0294          | 0.2729            | 0.001         |
| 10                  | 0.9370        | 1.0186          | 0.3083            | 0.001         |
| **11 (best)** | 0.9281        | 1.0160          | 0.3131            | 0.001         |
| 15                  | 0.8736        | 1.0358          | 0.3104            | 0.001         |
| 20                  | 0.8046        | 1.0892          | 0.2964            | 0.001         |
| 25                  | 0.7433        | 1.1355          | 0.2826            | 0.001         |
| 30                  | 0.6657        | 1.1831          | 0.2811            | 0.001         |
| 35                  | 0.6067        | 1.2749          | 0.2593            | 0.001         |
| 40                  | 0.5394        | 1.3824          | 0.2226            | 0.001         |
| 45                  | 0.4938        | 1.4511          | 0.2287            | 0.001         |
| 50                  | 0.4361        | 1.5390          | 0.2241            | 0.001         |
| 55                  | 0.3947        | 1.6643          | 0.2117            | 0.001         |
| 60                  | 0.3605        | 1.8177          | 0.2045            | 0.001         |

Best validation PR-AUC: **0.3131 at epoch 11**; after epoch 60: 0.2045. The validation loss is lowest at epoch 7 (1.0153) and 1.8177 at the end, while the training loss falls from 1.2893 to 0.3605.

<!-- END generated:first_run -->

**Analysis (draft, to rewrite in your own words)**

The training loss falls every epoch, but the validation PR-AUC rises only for the first ten or so
epochs and then slides back down, while the validation loss climbs. After that point the network is
memorising the fit part rather than learning patterns that hold for new orders. With 4,289 parameters and
only 501 cancelled orders to learn from, it has room to do that. Training for the full 60 epochs would
therefore keep a worse network than the one it had early on, which is what early stopping, in section 4,
prevents.

## 4. Scheduler and early stopping

Training stops once the validation PR-AUC has gone 8 epochs in a row without beating its best, or
after 60 epochs. Either way the network keeps the weights of its best epoch, not those of its last.

### 4.1 Which scheduler (decision D12)

The same network, seed and data for each scheduler. Reduce on plateau halves the learning rate once the
validation PR-AUC has gone 4 epochs in a row without improving (`factor=0.5, patience=3`). Cosine
annealing lowers it along a fixed curve, from 0.001 at the start to 0 at epoch 60.

<!-- BEGIN generated:schedulers -->

| Scheduler                          | Best epoch | Best validation PR-AUC | Early stopping triggered at epoch | Learning rate in the last epoch |
| ---------------------------------- | ---------- | ---------------------- | --------------------------------- | ------------------------------- |
| No scheduler (reference)           | 11         | 0.3131                 | 19                                | 0.001                           |
| A. Reduce on plateau (chosen, D12) | 11         | 0.3131                 | 19                                | 0.0005                          |
| B. Cosine annealing                | 11         | 0.3130                 | 19                                | 0.00079                         |

<!-- END generated:schedulers -->

### 4.2 Epoch by epoch

The chosen run. The learning rate is read with `optimizer.param_groups[0]["lr"]` at the start of each
epoch, so it is the rate used during that epoch.

<!-- BEGIN generated:epochs -->

| Epoch | Training loss | Validation loss | Validation PR-AUC | Learning rate | Note                                                       |
| ----- | ------------- | --------------- | ----------------- | ------------- | ---------------------------------------------------------- |
| 1     | 1.2893        | 1.1497          | 0.1694            | 0.001         |                                                            |
| 2     | 1.1478        | 1.0802          | 0.2169            | 0.001         |                                                            |
| 3     | 1.0857        | 1.0569          | 0.2421            | 0.001         |                                                            |
| 4     | 1.0465        | 1.0345          | 0.2639            | 0.001         |                                                            |
| 5     | 1.0184        | 1.0294          | 0.2729            | 0.001         |                                                            |
| 6     | 0.9987        | 1.0194          | 0.2939            | 0.001         |                                                            |
| 7     | 0.9791        | 1.0153          | 0.2933            | 0.001         |                                                            |
| 8     | 0.9625        | 1.0193          | 0.2967            | 0.001         |                                                            |
| 9     | 0.9500        | 1.0166          | 0.3016            | 0.001         |                                                            |
| 10    | 0.9370        | 1.0186          | 0.3083            | 0.001         |                                                            |
| 11    | 0.9281        | 1.0160          | 0.3131            | 0.001         | **best: these weights are kept**                     |
| 12    | 0.9146        | 1.0268          | 0.3099            | 0.001         |                                                            |
| 13    | 0.8944        | 1.0281          | 0.3099            | 0.001         |                                                            |
| 14    | 0.8854        | 1.0391          | 0.3107            | 0.001         |                                                            |
| 15    | 0.8736        | 1.0358          | 0.3104            | 0.001         |                                                            |
| 16    | 0.8591        | 1.0417          | 0.3113            | 0.0005        | learning rate halved by the scheduler                      |
| 17    | 0.8500        | 1.0468          | 0.3070            | 0.0005        |                                                            |
| 18    | 0.8403        | 1.0557          | 0.3059            | 0.0005        |                                                            |
| 19    | 0.8383        | 1.0586          | 0.3061            | 0.0005        | **early stopping: 8 epochs without a better PR-AUC** |

<!-- END generated:epochs -->

**Analysis (draft, to rewrite in your own words)**

The validation PR-AUC peaks at epoch 11 (0.313). None of epochs 12 to 15 beats it, so the scheduler
halves the learning rate from epoch 16. The smaller steps bring epoch 16 close (0.311) but not above
the best. After 8 epochs in a row without a better score (12 to 19), early stopping ends training at
epoch 19, and the network keeps epoch 11's weights. All three schedulers in section 4.1 give the same
best epoch and almost the same score, because the peak comes before any of them has lowered the rate
much. On this data, early stopping does the useful work: it keeps the network from the decline seen in
section 3.2 and stops after 19 epochs instead of 60. The scheduler only changes what happens after the
peak.

### 4.3 The saved weights

> **Security warning.** Load `models/cancel_mlp.pt` only from this repository. The script loads it with
> `torch.load(..., weights_only=True)`, which reads tensors only and refuses anything that could run
> code; never load a model file from an untrusted source with `weights_only=False`.

The best weights are saved with `torch.save(model.state_dict(), "models/cancel_mlp.pt")`, then loaded
into a newly built network. Before loading, the new network has its own random weights, so its logits
are far from the saved network's; after loading, they must match to within 1e-6.

<!-- BEGIN generated:checkpoint -->

| Item                                                                    | Value                                                                                                                |
| ----------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| File                                                                    | models/cancel_mlp.pt                                                                                                 |
| Contents                                                                | `model.state_dict()`: 16 tensors, 4,483 numbers (the 4,289 parameters plus batch normalisation's running averages) |
| Size                                                                    | 23,797 bytes (23.2 KB)                                                                                               |
| SHA-256                                                                 | `893bd2d19508cabb3b3dbf9e541d6d2e10e3263a659e36e89fc4ebda7f49afb5`                                                 |
| Saved with                                                              | PyTorch 2.15.0+cpu                                                                                                   |
| Largest logit difference on the validation set, before loading the file | 6.4266                                                                                                               |
| Largest logit difference on the validation set, after loading the file  | 0.0e+00 (must be at most 1e-06)                                                                                      |

<!-- END generated:checkpoint -->

## 5. The network against the Stage 2 models

Three models, decision D11: the network, the logistic regression (the best Stage 2 model, which task 5
asks for) and the random forest (the best tree model of Stage 2, which the brief's opening sentence
names).

### 5.1 Thresholds, chosen without the test set

The Stage 2 rule: try every threshold from 0.05 to 0.95 in steps of 0.01 and keep the one with the
lowest cost, (120 x missed cancellations + 15 x wrong flags) per 1,000 orders. Each model gets its own
threshold, because their probabilities are on different scales. The network and the forest both count a
cancelled order about 14 times while learning, so their average predicted risk is far above the real
cancellation rate of 0.065; the logistic regression has no such weight, and its average matches the real
rate. The network's threshold is chosen on the validation set. The two Stage 2 models' thresholds are
chosen on out-of-fold training predictions, as in Stage 2, and the script checks that the logistic
regression gets its Stage 2 threshold, 0.13, back.

<!-- BEGIN generated:thresholds -->

| Model                                                    | Threshold chosen on                        | Orders | Cancelled | Mean predicted risk | Threshold | Cost there (INR per 1,000) |
| -------------------------------------------------------- | ------------------------------------------ | ------ | --------- | ------------------- | --------- | -------------------------- |
| Neural network (this stage)                              | Validation set (the network's predictions) | 1,914  | 125       | 0.3602              | 0.70      | 5,054.8589                 |
| Logistic regression (best of Stage 2)                    | Training set, out-of-fold (as in Stage 2)  | 9,568  | 626       | 0.0656              | 0.13      | 5,369.4607                 |
| Random forest, class weights (best tree of Stage 2, D11) | Training set, out-of-fold (as in Stage 2)  | 9,568  | 626       | 0.3177              | 0.51      | 5,690.8445                 |

<!-- END generated:thresholds -->

The last column is measured on different orders for the network and for the two Stage 2 models, so it
does not compare them. The network's figure is also too good: its best epoch and its threshold were both
picked on those same 1,914 orders.

### 5.2 Results on the test set

The three models on the same 2,392 test orders, each at its own fixed threshold. The logistic
regression's figures are those of Stage 2 (`reports/partB_cancel_risk.md`, section 6.2), reproduced
here by the script.

<!-- BEGIN generated:test_comparison -->

| Model                                                    | Trained on                 | Threshold | PR-AUC | Recall | Precision | Cost per 1,000 orders (INR) | Cancellations caught | Wrong flags |
| -------------------------------------------------------- | -------------------------- | --------- | ------ | ------ | --------- | --------------------------- | -------------------- | ----------- |
| Neural network (this stage)                              | Fit part, 7,654 orders     | 0.70      | 0.3292 | 0.4650 | 0.2409    | 5,656.3545                  | 73 of 157            | 230         |
| Logistic regression (best of Stage 2)                    | Training set, 9,568 orders | 0.13      | 0.3467 | 0.5223 | 0.2620    | 5,211.1204                  | 82 of 157            | 231         |
| Random forest, class weights (best tree of Stage 2, D11) | Training set, 9,568 orders | 0.51      | 0.3030 | 0.5732 | 0.2163    | 5,405.5184                  | 90 of 157            | 326         |

<!-- END generated:test_comparison -->

**Analysis (draft, to rewrite in your own words)**

The logistic regression is ahead of the network on all four measures: PR-AUC (0.347 against 0.329),
recall (0.52 against 0.47), precision (0.26 against 0.24) and cost (INR 5,211 against INR 5,656 per 1,000
orders, INR 445 less). The forest catches the most cancellations (90 of 157), but it needs 326 wrong flags
to do so, so it costs more than the logistic regression too. The network is between the two on PR-AUC
and the most expensive of the three. Two cautions about the size of the gaps: only 157 test orders were
cancelled, and in Stage 2 the cross-validated PR-AUC moved by about 0.035 from one fold to the next. The
network also learned from 20 percent fewer orders, because it needed a validation set of its own. Even
so, every gap points the same way, and nothing here shows the network doing better.

### 5.3 What each model takes to run

<!-- BEGIN generated:running_costs -->

| Model                                                    | What it learned                              | Saved size                                                      | Libraries to serve it                       | Explaining one prediction                                     |
| -------------------------------------------------------- | -------------------------------------------- | --------------------------------------------------------------- | ------------------------------------------- | ------------------------------------------------------------- |
| Neural network (this stage)                              | 4,289 parameters                             | 23.2 KB of weights, plus the Stage 2 file for the preprocessing | scikit-learn and PyTorch (513 MB installed) | No direct way; only approximate methods                       |
| Logistic regression (best of Stage 2)                    | 31 numbers: 30 coefficients and an intercept | 9.3 KB, preprocessing included                                  | scikit-learn                                | Exact: each feature adds coefficient x value to the log-odds  |
| Random forest, class weights (best tree of Stage 2, D11) | 200 trees, 98,302 nodes                      | 7,840 KB, preprocessing included (not saved in this repository) | scikit-learn                                | SHAP's tree explainer (used on XGBoost in Stage 2, section 7) |

<!-- END generated:running_costs -->

## 6. Recommendation

**Recommendation** 

Serve the logistic regression.

**Accuracy**
We tested the models on the same 2,392 test orders. The logistic regression did better than the neural network on all four measures:

* PR-AUC: 0.347 vs 0.329
* Recall: 0.52 vs 0.47
* Precision: 0.26 vs 0.24
* Cost: INR 5,211 vs INR 5,656 per 1,000 orders

The random forest caught more cancellations. But it also wrongly flagged 326 orders, so its total cost was higher.

**Easy to explain**
The logistic regression has 30 coefficients. Each one shows how one feature raises or lowers the risk. This means the operations team can see why an order was flagged. The neural network has 4,289 parameters, and we cannot read them like this.

**Cost to run**
The logistic regression is a 9 KB file and needs only scikit-learn. The neural network also needs PyTorch, which is more than 500 MB to install, and it still gives worse result
