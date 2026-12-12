
# Experiment 001: Clean Data Baseline

## Objective

Establish a reproducible reference model trained on clean data
before introducing label corruption and data valuation methods.

## Hypothesis

Logistic regression should achieve reasonable generalization
on the binary digits classification task.

## Experimental Configuration

- Dataset: sklearn Digits
- Classes: 3 and 8
- Encoding: 3 -> 0, 8 -> 1
- Total samples: 357
- Number of features: 64
- Training samples: 213
- Validation samples: 72
- Test samples: 72
- Split: Stratified 60/20/20
- Random seed: 42
- Scikit-learn version: 1.10.0
- Model: Logistic regression
- Regularization: L2
- Alpha: 1.0 (equivalent to the previous C=1.0)
- L1 ratio: 0.0
- Solver: lbfgs
- Maximum iterations: 1000
- Preprocessing: StandardScaler
- Preprocessing fitted on: Training data only
- Label corruption: None

## Results

| Metric | Training | Validation |
|--------|----------|------------|
| Accuracy | 1.00 | 0.986 |
| F1-score | 1.00 | 0.986 |
| Log loss | 0.014 | 0.0487 |

## Observations

- What is the observed generalisation gap?
- Are the predicted probabilities consistent with accuracy?
- Is either class disproportionately misclassified?
- Are there convergence warnings?
- Is the baseline potentially subject to ceiling effects?

## Limitations

- Small dataset and validation sample.
- Only two handwritten digit classes.
- Single model configuration.
- Single train/validation/test split.
- No repeated experiments or uncertainty estimates yet.

## Research Implications

- How sensitive might each utility function be to the
  removal of individual training observations?
- Could accuracy be too coarse for data valuation?
- How could regularization affect data value?
- What would constitute meaningful improvement?

## Next Steps

Introduce controlled label corruption into the training set
while preserving the clean baseline and evaluation sets.