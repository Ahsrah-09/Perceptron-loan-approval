# Perceptron for Loan Approval

A minimal **perceptron** (the simplest neural network, a single artificial neuron) that decides whether a person gets a loan. The notebook builds the neuron from scratch with NumPy: a weighted sum of the inputs plus a bias, followed by a threshold. This repo explains the notebook, shows what it does and does not do, and adds a trainable version on synthetic data.

## What the notebook does

```python
class perceptron:
    def __init__(self, weights, bias): ...
    def predict(self, inputs):
        z = np.dot(self.weights, np.array(inputs)) + self.bias   # w1*x1 + w2*x2 + b
        return 1 if z > 0.5 else 0                               # 1 = approve, 0 = reject
```

- Weights `[0.6, 0.4]`, bias `1`, threshold `0.5`.
- `perp.predict([80000, 8000])` gives `z = 0.6*80000 + 0.4*8000 + 1 = 51,201`, which is above 0.5, so the output is **1 (loan approved)**.
- The notebook does not say what the two inputs mean. The numbers suggest an income and a second amount (for example a loan or a balance).

## Behaviour of the notebook's perceptron

I ran extra cases (`perceptron_demo.py`):

| Inputs | Output |
|---|---|
| `[80000, 8000]` | 1 (approve) |
| `[10000, 50000]` | 1 (approve) |
| `[0, 0]` | **1 (approve)** |
| `[-100, -100]` | 0 (reject) |

Because the bias (1) is already above the threshold (0.5), the neuron approves everyone with zero or positive inputs. It only rejects when the weighted sum falls below -0.5, which needs negative inputs that income and loan amounts never have. **In practice it approves every applicant.** The weights are typed in by hand, not learned from data.

## Extra: a perceptron that learns (synthetic data)

`perceptron_demo.py` also implements the perceptron learning rule, `w = w + lr * (target - prediction) * x`, and trains it on 380 synthetic applicants (income 20 to 150 thousand, loan 1 to 50 thousand; approve if income is over 4 times the loan). These results are my own illustration on made-up data, not part of the notebook.

| Model | Accuracy |
|---|---|
| Notebook's fixed perceptron | 39.7% (it approves everyone, and 39.7% of cases should be approved) |
| Trained perceptron (features standardised) | **100%**, converged in 3 epochs |

![Decision boundary](assets/decision_boundary.png)

## Known issues in the original notebook

- **No learning.** The weights and bias are hard-coded, so this is a perceptron class, not a trained model; there is no data, no training loop and no accuracy.
- **It approves everyone.** The bias 1 is above the 0.5 threshold, so `[0, 0]` is approved.
- **Inputs are not scaled.** Values like 80,000 dominate the weighted sum; the weights 0.6 and 0.4 do not mean anything on that scale.
- **Non-standard threshold.** A perceptron normally uses a threshold of 0 and lets the bias move the boundary; adding bias and a 0.5 threshold is redundant.
- **Unnamed inputs and no validation.** The input meanings are not documented, and the class does not check the number of inputs (a wrong-length list raises a NumPy error).
- **Class name** `perceptron` is lowercase (Python convention is `Perceptron`), and the notebook ends with an empty cell.

## How to run

```bash
git clone https://github.com/<your-username>/perceptron-loan-approval.git
cd perceptron-loan-approval
pip install -r requirements.txt
python perceptron_demo.py
jupyter notebook perceptron.ipynb
```

## Files

| File | Purpose |
|---|---|
| `perceptron.ipynb` | Original notebook (from the Skillit repository) |
| `perceptron_demo.py` | Notebook class, behaviour checks and a trainable perceptron on synthetic data |
| `Project_Report.pdf` | Project report |
| `assets/decision_boundary.png` | Decision regions of the fixed and the trained perceptron |

## License

MIT
