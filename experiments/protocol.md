
# Experimental Protocol

## 1. Experiment Overview

- **Project:** Statistical Reliability and Computational Efficiency of Data Valuation
- **Author:** Dylan
- **Protocol Version:** v0.1
- **Date Initiated:** 11-12-26
- **Status:** Experimental framework development
- **Research Type:** Independent reproduction and exploratory investigation

### Research Objective

Investigate the statistical reliability and computational efficiency of data valuation methods in identifying harmful training samples and improving model generalization.

### Research Questions

- RQ1: Can data valuation methods effectively identify corrupted training samples?
- RQ2: Does valuation-based data removal improve model generalization compared with random removal?
- RQ3: How does the computational budget affect the reliability of estimated data values and rankings?
- RQ4: Can computational resources be allocated more efficiently when estimating data values?

### Scope

The initial experiments aim to reproduce and understand established findings in data valuation literature. No claim of research novelty is made at this stage.

RQ1 and RQ2 constitute the initial reproduction stage. RQ3 and RQ4 are subsequent investigative directions.


## 2. Research Hypotheses

These hypotheses are provisional and must be evaluated empirically.

- H1: Increasing training label corruption reduces model generalization performance on average.
- H2: Corrupted training samples tend to receive lower estimated data values than clean samples.
- H3: Removing low-value samples produces better generalization performance than removing the same number of randomly selected samples.
- H4: Increasing the Monte Carlo sampling budget reduces data value estimation variance.
- H5: Improvements in estimation accuracy do not necessarily translate proportionally into improvements in ranking reliability or downstream model performance.

Results that contradict these hypotheses will also be documented.


## 3. Dataset Specification

| Attribute | Specification |
|---|---|
| Dataset | scikit-learn Digits |
| Source | sklearn.datasets.load_digits |
| Original observations | 1,797 |
| Original classes | 10 |
| Image dimensions | 8 x 8 |
| Features per observation | 64 |
| Feature type | Numerical pixel intensity |
| Feature range | 0–16 |
| Selected classes | Digits 3 and 8 |
| Filtered observations | 357 |
| Digit 3 observations | 183 |
| Digit 8 observations | 174 |
| Missing values | Verify during EDA |

### Justification for Dataset Selection

- Small dataset enables repeated model training at low computational cost.
- Binary classification simplifies mathematical formulation and interpretation.
- Approximately balanced classes reduce class imbalance as a confounding factor.
- Dataset is readily accessible through scikit-learn.
- Individual images can be inspected when analysing estimated data values.

### Dataset Limitations

- Small sample size may introduce variability in performance estimates.
- Low-resolution images may not represent more complex classification tasks.
- Findings from two selected classes may not generalize to other datasets.
- Synthetic label corruption may not accurately represent real-world data quality problems.


## 4. Data Preparation

### Label Encoding

| Original Label | Encoded Label | Observations |
|---|---|---|
| 3 | 0 | 183 |
| 8 | 1 | 174 |

### Justification

Binary encoding simplifies logistic regression, probability interpretation and controlled label corruption.

### Data Integrity Principles

- Preserve the original feature matrix and labels.
- Store transformed labels separately from raw labels.
- Preserve original sample identifiers throughout all experiments.
- Avoid unintended in-place modifications.
- Ensure preprocessing cells can be executed repeatedly without changing their intended behaviour.
- Verify that features and labels remain correctly aligned.


## 5. Dataset Partitioning

| Parameter | Specification |
|---|---|
| Splitting method | Stratified random splitting |
| Training proportion | 60% |
| Validation proportion | 20% |
| Test proportion | 20% |
| Training observations | 213 |
| Validation observations | 72 |
| Test observations | 72 |
| Initial split seed | 42 |
| Stratification variable | Class label |

### Purpose of Each Dataset

#### Training Set

- Estimate model parameters.
- Introduce controlled label corruption.
- Estimate the contribution of individual training samples.
- Perform data selection and removal experiments.

#### Validation Set

- Define the utility function for data valuation.
- Evaluate intermediate experimental results.
- Guide model and methodological decisions.

#### Test Set

- Evaluate final model generalization.
- Remain independent of data valuation and model selection.
- Only be used after the experimental procedure has been finalized.

### Experimental Controls

- Maintain identical dataset splits when comparing valuation methods.
- Preserve approximately equal class proportions across partitions.
- Do not introduce label corruption into validation or test sets.
- Do not use test performance to calculate data values.
- Record any subsequent changes to the dataset partitioning procedure.


## 6. Data Validation Checklist

- [ ] Confirm expected feature matrix dimensions.
- [ ] Confirm expected target vector dimensions.
- [ ] Verify feature intensity range.
- [ ] Check for missing values.
- [ ] Confirm that only digits 3 and 8 remain.
- [ ] Verify binary label encoding.
- [ ] Confirm both classes are represented in each split.
- [ ] Verify class distributions after stratification.
- [ ] Verify that no samples overlap between partitions.
- [ ] Verify that no samples were unintentionally removed.
- [ ] Verify feature-label alignment.
- [ ] Verify original sample identifiers.
- [ ] Restart the notebook kernel and execute all cells successfully.


## 7. Model Specification

| Parameter | Initial Specification |
|---|---|
| Model | Logistic regression |
| Implementation | scikit-learn |
| Learning task | Binary classification |
| Positive class | Digit 8 |
| Negative class | Digit 3 |
| Training objective | Regularized logistic loss |
| Feature preprocessing | StandardScaler |
| Regularization | L2 (proposed) |
| Solver | To be recorded |
| Regularization parameter (C) | To be recorded |
| Maximum iterations | To be recorded |
| Convergence tolerance | To be recorded |
| Model random seed | To be recorded where applicable |

### Justification for Model Selection

- Mathematically interpretable.
- Computationally inexpensive to train.
- Direct connection to maximum likelihood estimation.
- Suitable for repeated model fitting during data valuation.
- Produces probabilistic predictions for utility calculations.

### Preprocessing Controls

- Fit preprocessing parameters using the relevant training subset only.
- Apply the fitted transformation to validation and test observations.
- Use a consistent preprocessing and training pipeline across methods.
- Do not allow excluded training samples to influence preprocessing statistics.
- Record model convergence warnings and failures.


## 8. Data Valuation Framework

### Utility Function

Proposed utility:

V(S) = - Validation Log Loss

where S represents a subset of training observations.

A larger utility indicates better validation performance.

### Justification

- Log loss captures prediction confidence.
- It distinguishes between models with identical classification accuracy.
- Negative log loss ensures that larger utility represents better performance.
- It provides a consistent objective for comparing training subsets.

### Valuation Methods

| Method | Purpose | Status |
|---|---|---|
| Random selection | Experimental baseline | Planned |
| Leave-one-out | Marginal contribution baseline | Planned |
| Out-of-fold prediction loss | Inexpensive comparison baseline | Future |
| Exact Data Shapley | Reference on very small datasets | Future |
| Monte Carlo Data Shapley | Approximate valuation | Future |
| Adaptive sampling | Potential research extension | Future |

### Methodological Considerations

- Define how empty training subsets are evaluated.
- Define how single-class subsets are evaluated.
- Keep model training procedures consistent across valuation methods.
- Specify whether valuation algorithms are deterministic or stochastic.
- Record assumptions associated with each valuation method.
- Investigate estimation error and computational complexity.
- Avoid interpreting estimated data values as intrinsic properties of samples.

Data values depend on the model, utility function, training procedure and evaluation distribution.


## 9. Controlled Experimental Variables

### Independent Variables

Variables deliberately manipulated during experiments.

| Variable | Proposed Settings |
|---|---|
| Training label corruption | 0%, 10%, 20% |
| Data removal proportion | 0%, 10%, 20% |
| Valuation method | Random, leave-one-out |
| Corruption mechanism | Uniform random label flipping |
| Monte Carlo budget | Future investigation |
| Training dataset size | Future investigation |
| Utility function | Future investigation |

### Dependent Variables

Quantities measured in response to experimental changes.

- Classification accuracy
- F1-score
- Log loss
- Corruption detection precision and recall
- Data value estimation error
- Ranking reliability
- Runtime
- Number of model fits

### Controlled Variables

Variables kept constant within each comparison.

- Dataset partition
- Classification model
- Model hyperparameters
- Preprocessing procedure
- Validation dataset
- Evaluation metrics
- Number of removed observations
- Corrupted sample indices
- Computational budget, where appropriate

### Potential Confounding Factors

- Random dataset partitioning
- Model training randomness
- Label corruption randomness
- Class imbalance after data removal
- Model convergence
- Small validation sample size
- Hardware and software differences

Change one main experimental factor at a time during initial investigations.


## 10. Experimental Design

### E01 — Clean Baseline

Objective:
Establish predictive performance without label corruption.

Method:
Train logistic regression on the original training set.

Record:
- Validation accuracy
- Validation F1-score
- Validation log loss
- Training runtime

Status: Planned


### E02 — Label Corruption

Objective:
Investigate the effect of degraded training data quality.

Method:
Introduce controlled random label flips into copies of the original training labels.

Controls:
- Preserve original clean labels.
- Retain identifiers of corrupted samples.
- Keep validation and test labels unchanged.
- Use reproducible corruption seeds.

Status: Planned


### E03 — Random Removal Baseline

Objective:
Establish performance when training samples are removed without data valuation.

Method:
Randomly remove a predetermined proportion of training observations and retrain the model.

Controls:
- Repeat random removal across multiple seeds.
- Use the same removal proportions for other valuation methods.

Status: Planned


### E04 — Leave-One-Out Valuation

Objective:
Evaluate whether individual marginal contributions identify harmful training samples.

Method:
Estimate the change in validation utility when each individual training sample is removed.

Record:
- Estimated data value for each sample
- Original sample identifier
- Whether the sample was corrupted
- Ranking position
- Runtime
- Number of model fits

Status: Planned


### E05 — Valuation-Based Data Removal

Objective:
Compare removal of low-value samples against random removal.

Method:
Remove samples with the lowest estimated data values and retrain the model.

Controls:
- Identical initial training datasets
- Identical corrupted sample indices
- Identical number of removed samples
- Identical model configuration

Status: Planned


### E06 — Monte Carlo Data Shapley

Objective:
Investigate the statistical reliability of approximate Shapley value estimates.

Potential investigations:
- Estimation variance
- Sampling budget
- Ranking stability
- Computational cost
- Downstream model performance

Status: Future investigation


## 11. Evaluation Methodology

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification performance |
| F1-score | Balance between precision and recall |
| Log loss | Quality of probabilistic predictions |
| Corruption detection precision | Proportion of flagged samples that are corrupted |
| Corruption detection recall | Proportion of corrupted samples successfully identified |
| Spearman correlation | Agreement between data value rankings |
| Bottom-k overlap | Agreement in identifying low-value samples |
| Estimation error | Difference from a reference data value estimate |
| Runtime | Practical computational efficiency |
| Number of model fits | Algorithmic computational cost |

### Statistical Considerations

- Initially repeat experiments across 3–5 seeds.
- Increase repetitions where variability is substantial.
- Report means and standard deviations.
- Use paired comparisons where methods share experimental conditions.
- Distinguish estimator variability from dataset variability.
- Document negative and unexpected results.
- Do not infer statistical significance from average performance alone.
- Record uncertainty when interpreting small differences in performance.


## 12. Reproducibility

### Randomness Configuration

| Source of Randomness | Seed |
|---|---|
| Dataset splitting | 42 |
| Label corruption | To be recorded |
| Random data removal | To be recorded |
| Monte Carlo sampling | To be recorded |
| Stochastic model training | To be recorded where applicable |

Use separate seeds for different sources of randomness where appropriate.

### Environment Configuration

| Component | Version |
|---|---|
| Python | 3.14.6 |
| NumPy | 2.55 |
| pandas | 3.1.2 |
| scikit-learn | 1.10.0 |
| SciPy | 1.18.1 |
| Matplotlib | 3.11.2 |
| Operating system | macOS |
| Hardware | Macbook Pro (M4 Pro) |

Record installed dependencies in requirements.txt.

### Reproducibility Checklist

- [ ] Record Python version.
- [ ] Record dependency versions.
- [ ] Record all random seeds.
- [ ] Save experimental configurations.
- [ ] Record Git commit associated with each experiment.
- [ ] Preserve raw experimental results.
- [ ] Save generated figures.
- [ ] Ensure experiments can be rerun from a clean environment.
- [ ] Document instructions for reproducing results.


## 13. Experimental Run Log

| Run ID | Experiment | Configuration | Seed | Git Commit | Result Location | Status |
|---|---|---|---|---|---|---|
| RUN-001 | | | | | | |

Detailed observations, failures and interpretations should be documented in the experiment log.

Do not overwrite previous experimental results when conducting new experiments.


## 14. Methodological Decision Log

Record substantive methodological decisions and their motivations.

| ID | Date | Decision | Justification | Potential Limitation |
|---|---|---|---|---|
| D001 | 11-12-26 | Use Digits dataset | Reduce repeated training cost | Limited generalizability |
| D002 | 11-12-26 | Select digits 3 and 8 | Simplify binary classification | Results may depend on class selection |
| D003 | 11-12-26 | Use stratified 60:20:20 split | Separate training, valuation and final evaluation | Small validation and test sets |
| D004 | TBD | Fix initial split seed | Reproducibility and fair comparisons | Single split may not be representative |
| D005 | TBD | Use logistic regression | Interpretability and computational efficiency | Limited model complexity |
| D006 | TBD | Use negative validation log loss | Sensitive to prediction confidence | Rankings may depend on utility choice |
| D007 | TBD | Use synthetic label corruption | Known corrupted samples provide ground truth | May not reflect realistic corruption |


## 15. Threats to Validity

### Internal Validity

- Incorrect preprocessing or data leakage.
- Uncontrolled differences between valuation methods.
- Implementation errors.
- Model convergence failures.

### External Validity

- Reliance on a single small dataset.
- Reliance on a single classification model.
- Artificial label corruption.
- Limited classification complexity.

### Statistical Conclusion Validity

- Small validation and test samples.
- Insufficient experimental repetitions.
- High estimator variance.
- Overinterpretation of small performance differences.

### Construct Validity

- Validation utility may not fully capture real-world data quality.
- Data value may not directly correspond to whether a label is correct.
- Ranking accuracy and downstream predictive performance measure different properties.


## 16. Knowledge Gaps and Research Questions

| ID | Concept or Question | Relevant Reading | Status |
|---|---|---|---|
| Q001 | Logistic regression optimization | ISLP Section 4.3 | Pending |
| Q002 | Data Shapley mathematical formulation | Ghorbani and Zou (2019) | Pending |
| Q003 | Monte Carlo estimation variance | ST2132 notes; Data Shapley | Pending |
| Q004 | Efficient Shapley approximation | Jia et al. (2019) | Pending |
| Q005 | Robustness of data valuation | Data Banzhaf | Future |
| Q006 | Adaptive data valuation | GPGapE; multi-armed bandits | Future |

Update this section when new theoretical or experimental questions arise.


## 17. Protocol Change Log

| Version | Date | Change | Reason | Results Observed Before Change? |
|---|---|---|---|---|
| v0.1 | 11-12-26 | Initial experimental protocol | Establish research framework | No experimental results yet |

Preserve previous protocol versions through Git.

Distinguish planned experiments from exploratory analyses conducted in response to observed results.


## 18. Research Integrity Principles

- Do not fabricate or selectively report experimental results.
- Do not claim novelty without an adequate literature investigation.
- Distinguish established findings from independent observations.
- Document failed experiments and contradictory evidence.
- Avoid modifying evaluation criteria solely to favour a method.
- Clearly communicate experimental assumptions and limitations.
- Ensure reported conclusions are supported by reproducible evidence.
