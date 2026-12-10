# Statistical Reliability and Computational Efficiency of Data Valuation

## Overview

This independent research-style project investigates the statistical reliability and computational efficiency of data valuation methods in machine learning.

The project begins by reproducing selected findings from existing data valuation literature, before investigating how factors such as label corruption and computational budget affect the reliability of estimated data values.

## Research Questions

1. Can data valuation methods effectively identify corrupted training samples?
2. How does valuation-based data removal affect model generalization compared with random removal?
3. How does the computational budget influence the reliability of data value estimates and rankings?

## Initial Methodology

- Dataset: scikit-learn Digits
- Initial model: Logistic regression
- Baselines: Random data removal and leave-one-out valuation
- Planned extension: Monte Carlo Data Shapley
- Evaluation: Predictive performance, ranking reliability, corruption detection and computational cost

## Technical Stack

Python 3.14.6, NumPy, pandas, scikit-learn, Matplotlib, Jupyter and Git.

## Project Status

Currently establishing the experimental framework and baseline model.

## References

- Ghorbani, A. & Zou, J. (2019). Data Shapley: Equitable Valuation of Data for Machine Learning.
- Jia et al. (2019). Towards Efficient Data Valuation Based on the Shapley Value.