
# Mathematical Handbook: Regularisation and Generalisation

## 0. Purpose

This document serves as a mathematical reference for understanding:

- Logistic regression and probabilistic classification.
- Empirical risk and population risk.
- Maximum likelihood estimation.
- Binary cross-entropy.
- Generalisation and overfitting.
- Regularized empirical risk minimization.
- L1 and L2 regularisation.
- Gradient-based optimization.
- The bias-variance trade-off.
- Bayesian interpretation of regularisation.
- Evaluation metrics and data valuation.

The objective is to understand not only the equations themselves,
but also the mathematical relationships between their variables,
the assumptions underlying them, and their implications for
machine learning research.

---

## 1. General Mathematical Notation

| Symbol | Definition |
|---|---|
| $X$ | Random input feature vector |
| $Y$ | Random response variable |
| $\mathbf{x}_i$ | Feature vector of observation $i$ |
| $y_i$ | True label of observation $i$ |
| $n$ | Number of training observations |
| $d$ | Number of input features |
| $i$ | Observation index |
| $j$ | Feature index |
| $D$ | Dataset of observations |
| $D_{\text{train}}$ | Training dataset |
| $D_{\text{val}}$ | Validation dataset |
| $D_{\text{test}}$ | Test dataset |
| $\theta$ | Complete set of learnable model parameters |
| $\mathbf{w}$ | Vector of model coefficients |
| $w_j$ | Coefficient corresponding to feature $j$ |
| $b$ | Model intercept |
| $f_\theta$ | Prediction function parameterized by $\theta$ |
| $\hat{y}_i$ | Predicted class of observation $i$ |
| $p_i$ | Predicted probability of observation $i$ belonging to class 1 |
| $z_i$ | Linear score of observation $i$ |
| $\mathcal{L}$ | Loss function |
| $\mathcal{J}$ | Optimization objective |
| $\lambda$ | Regularisation coefficient |
| $\Omega$ | Regularisation penalty function |
| $\eta$ | Learning rate |
| $t$ | Optimization iteration |
| $\mathbb{E}$ | Expectation operator |
| $\operatorname{Var}$ | Variance operator |
| $\nabla$ | Gradient operator |
| $\|\cdot\|_2$ | Euclidean norm |
| $\|\cdot\|_1$ | L1 norm |
| $P_{\text{data}}$ | Underlying data-generating distribution |

Unless otherwise stated, logarithms are natural logarithms.

### 1.1 Current Experimental Dimensions

For the binary digits classification experiment:

$$
n_{\text{total}} = 357
$$

$$
n_{\text{train}} = 213
$$

$$
n_{\text{val}} = 72
$$

$$
n_{\text{test}} = 72
$$

$$
d = 64
$$

Each observation is an 8-by-8 image flattened into a
64-dimensional feature vector.

$$
\mathbf{x}_i \in \mathbb{R}^{64}
$$

$$
X_{\text{train}} \in \mathbb{R}^{213 \times 64}
$$

$$
\mathbf{y}_{\text{train}} \in \{0,1\}^{213}
$$

Class encoding:

- Digit 3: $Y=0$
- Digit 8: $Y=1$

---

## 2. Logistic Regression

### 2.1 Linear Score

$$
z_i = \mathbf{w}^{T}\mathbf{x}_i+b
$$

Equivalently:

$$
z_i = \sum_{j=1}^{d} w_jx_{ij}+b
$$

#### Variable Definitions

| Symbol | Meaning |
|---|---|
| $z_i$ | Linear score for observation $i$ |
| $\mathbf{w}\in\mathbb{R}^{d}$ | Learnable coefficient vector |
| $\mathbf{x}_i\in\mathbb{R}^{d}$ | Input feature vector |
| $x_{ij}$ | Value of feature $j$ in observation $i$ |
| $b\in\mathbb{R}$ | Learnable intercept |

#### Mathematical Relationships

- Increasing $x_{ij}$ increases $z_i$ if $w_j>0$.
- Increasing $x_{ij}$ decreases $z_i$ if $w_j<0$.
- Larger $|w_j|$ implies greater sensitivity of the linear score
  to changes in feature $j$, holding other features fixed.
- The intercept shifts the linear score independently of the
  input features.

The linear score is unrestricted:

$$
z_i\in\mathbb{R}
$$

---

### 2.2 Sigmoid Function

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

The predicted conditional probability is:

$$
p_i=P_\theta(Y=1\mid X=\mathbf{x}_i)
$$

$$
p_i=\sigma(\mathbf{w}^{T}\mathbf{x}_i+b)
$$

The complementary probability is:

$$
P_\theta(Y=0\mid X=\mathbf{x}_i)=1-p_i
$$

#### Mathematical Properties

$$
0<\sigma(z)<1
$$

$$
\lim_{z\to-\infty}\sigma(z)=0
$$

$$
\lim_{z\to+\infty}\sigma(z)=1
$$

$$
\sigma(0)=\frac{1}{2}
$$

The derivative of the sigmoid is:

$$
\frac{d\sigma(z)}{dz}
=
\sigma(z)(1-\sigma(z))
$$

Equivalently:

$$
\frac{dp}{dz}=p(1-p)
$$

#### Interpretation

- As $z$ increases, $p$ increases.
- As $z$ decreases, $p$ decreases.
- The sigmoid is strictly monotonically increasing.
- Sensitivity is greatest when $p=0.5$.
- Sensitivity decreases as $p$ approaches either 0 or 1.

The maximum derivative is:

$$
\max_z \sigma'(z)=\frac{1}{4}
$$

The sigmoid maps unrestricted real-valued scores into valid
probabilities. These estimated probabilities are not necessarily
well-calibrated.

---

### 2.3 Probability, Odds and Log-Odds

The odds of an event are:

$$
\operatorname{Odds}(p)=\frac{p}{1-p}
$$

The log-odds, or logit, are:

$$
\operatorname{logit}(p)
=
\log\left(\frac{p}{1-p}\right)
$$

Logistic regression assumes:

$$
\log\left(\frac{p_i}{1-p_i}\right)
=
\mathbf{w}^{T}\mathbf{x}_i+b
$$

Therefore:

$$
\operatorname{logit}(p_i)=z_i
$$

#### Derivation of the Sigmoid from Log-Odds

$$
\log\left(\frac{p}{1-p}\right)=z
$$

$$
\frac{p}{1-p}=e^z
$$

$$
p=e^z(1-p)
$$

$$
p(1+e^z)=e^z
$$

$$
p=\frac{e^z}{1+e^z}
$$

$$
p=\frac{1}{1+e^{-z}}
$$

Hence, the sigmoid and logit functions are inverses.

$$
\sigma(\operatorname{logit}(p))=p
$$

$$
\operatorname{logit}(\sigma(z))=z
$$

#### Interpretation of Coefficients

Holding all other features constant:

$$
\frac{\partial z}{\partial x_j}=w_j
$$

A one-unit increase in feature $x_j$ increases the log-odds
by $w_j$ and multiplies the odds by:

$$
e^{w_j}
$$

The effect on predicted probability is:

$$
\frac{\partial p}{\partial x_j}
=
w_jp(1-p)
$$

Unlike the effect on log-odds, the effect on probability
depends on the current predicted probability.

| Coefficient | Effect |
|---|---|
| $w_j>0$ | Increasing feature $j$ increases probability |
| $w_j=0$ | Feature $j$ has no direct effect |
| $w_j<0$ | Increasing feature $j$ decreases probability |
| Large $|w_j|$ | Greater sensitivity of log-odds to feature $j$ |

Coefficient interpretations refer to the feature representation
actually supplied to the classifier, including standardization.

---

### 2.4 Classification Threshold

Let $q\in(0,1)$ denote the classification threshold.

$$
\hat{y}_i=
\begin{cases}
1, & p_i\geq q \\
0, & p_i<q
\end{cases}
$$

This uses an illustrative convention that assigns ties to class 1.

The default conceptual threshold is:

$$
q=0.5
$$

Since:

$$
\sigma(0)=0.5
$$

we obtain:

$$
\sigma(\mathbf{w}^{T}\mathbf{x}+b)\geq0.5
\iff
\mathbf{w}^{T}\mathbf{x}+b\geq0
$$

Therefore, the decision boundary is:

$$
\boxed{\mathbf{w}^{T}\mathbf{x}+b=0}
$$

For an arbitrary threshold:

$$
\mathbf{w}^{T}\mathbf{x}+b
=
\log\left(\frac{q}{1-q}\right)
$$

Although the sigmoid is nonlinear, the decision boundary is
an affine hyperplane in the supplied feature space.

For nonzero $\mathbf{w}$, its dimension is:

$$
d-1
$$

In the current experiment:

$$
64-1=63
$$

Nonlinear feature transformations can produce nonlinear
decision boundaries in the original feature space.

---

## 3. Maximum Likelihood Estimation

### 3.1 Bernoulli Distribution

Assume that the conditional response follows a Bernoulli
distribution:

$$
Y_i\mid\mathbf{x}_i
\sim\operatorname{Bernoulli}(p_i)
$$

where:

$$
p_i=\sigma(\mathbf{w}^{T}\mathbf{x}_i+b)
$$

The probability mass function is:

$$
P_\theta(Y_i=y_i\mid\mathbf{x}_i)
=
p_i^{y_i}(1-p_i)^{1-y_i}
$$

where:

$$
y_i\in\{0,1\}
$$

When $y_i=1$:

$$
P_\theta(Y_i=1\mid\mathbf{x}_i)=p_i
$$

When $y_i=0$:

$$
P_\theta(Y_i=0\mid\mathbf{x}_i)=1-p_i
$$

---

### 3.2 Likelihood Function

Assuming conditional independence of observations given their
features and model parameters:

$$
L(\theta;D)
=
\prod_{i=1}^{n}
p_i^{y_i}(1-p_i)^{1-y_i}
$$

where:

$$
\theta=(\mathbf{w},b)
$$

The likelihood measures how compatible the observed labels are
with a particular parameter configuration.

Maximum likelihood estimation seeks:

$$
\hat{\theta}_{\text{MLE}}
=
\arg\max_{\theta}L(\theta;D)
$$

#### Important Distinction

Probability treats the parameters as given and considers
possible outcomes.

Likelihood treats the observed outcomes as fixed and compares
different parameter configurations.

---

### 3.3 Log-Likelihood

Taking the natural logarithm:

$$
\ell(\theta;D)
=
\log L(\theta;D)
$$

$$
\ell(\theta;D)
=
\sum_{i=1}^{n}
\left[
y_i\log p_i
+
(1-y_i)\log(1-p_i)
\right]
$$

Since the logarithm is strictly increasing:

$$
\arg\max_\theta L(\theta;D)
=
\arg\max_\theta \ell(\theta;D)
$$

Taking logarithms:

- Converts products into sums.
- Preserves the maximizer.
- Simplifies differentiation.
- Improves numerical stability relative to multiplying many
  small probabilities directly.

---

### 3.4 Negative Log-Likelihood

Machine learning optimization problems are commonly expressed
as minimization problems.

$$
\hat{\theta}_{\text{MLE}}
=
\arg\min_\theta[-\ell(\theta;D)]
$$

Therefore:

$$
-\ell(\theta;D)
=
-\sum_{i=1}^{n}
\left[
y_i\log p_i
+
(1-y_i)\log(1-p_i)
\right]
$$

---

## 4. Binary Cross-Entropy

### 4.1 Individual Observation Loss

$$
\mathcal{L}_i
=
-\left[
y_i\log p_i
+
(1-y_i)\log(1-p_i)
\right]
$$

If $y_i=1$:

$$
\mathcal{L}_i=-\log p_i
$$

If $y_i=0$:

$$
\mathcal{L}_i=-\log(1-p_i)
$$

An equivalent representation using the probability assigned
to the true class, $p_{\text{true}}$, is:

$$
\mathcal{L}_i=-\log p_{\text{true}}
$$

| Probability assigned to true class | Loss |
|---:|---:|
| 0.99 | 0.0101 |
| 0.90 | 0.1054 |
| 0.51 | 0.6733 |
| 0.50 | 0.6931 |
| 0.10 | 2.3026 |
| 0.01 | 4.6052 |

#### Mathematical Relationships

$$
\lim_{p_{\text{true}}\to1}
-\log p_{\text{true}}=0
$$

$$
\lim_{p_{\text{true}}\to0^+}
-\log p_{\text{true}}=+\infty
$$

Consequently, binary cross-entropy strongly penalizes
confidently incorrect predictions.

---

### 4.2 Mean Binary Cross-Entropy

$$
\boxed{
\mathcal{L}_{\text{BCE}}(\theta)
=
-\frac{1}{n}
\sum_{i=1}^{n}
\left[
y_i\log p_i
+
(1-y_i)\log(1-p_i)
\right]
}
$$

The relationship with the log-likelihood is:

$$
\mathcal{L}_{\text{BCE}}(\theta)
=
-\frac{1}{n}\ell(\theta;D)
$$

Therefore:

$$
\arg\min_\theta\mathcal{L}_{\text{BCE}}(\theta)
=
\arg\max_\theta\ell(\theta;D)
$$

This establishes the equivalence between minimizing
unregularized binary cross-entropy and maximum likelihood
estimation, provided a finite optimum exists.

For linearly separable data, unregularized logistic regression
may not have a finite maximum likelihood estimate.

---

### 4.3 Gradient of Binary Cross-Entropy

For an individual observation:

$$
\frac{\partial\mathcal{L}_i}{\partial p_i}
=
-\frac{y_i}{p_i}
+
\frac{1-y_i}{1-p_i}
$$

Simplifying:

$$
\frac{\partial\mathcal{L}_i}{\partial p_i}
=
\frac{p_i-y_i}{p_i(1-p_i)}
$$

Recall:

$$
\frac{\partial p_i}{\partial z_i}
=
p_i(1-p_i)
$$

Applying the chain rule:

$$
\frac{\partial\mathcal{L}_i}{\partial z_i}
=
\frac{\partial\mathcal{L}_i}{\partial p_i}
\frac{\partial p_i}{\partial z_i}
$$

Therefore:

$$
\boxed{
\frac{\partial\mathcal{L}_i}{\partial z_i}
=
p_i-y_i
}
$$

Since:

$$
\frac{\partial z_i}{\partial w_j}=x_{ij}
$$

we obtain:

$$
\frac{\partial\mathcal{L}_i}{\partial w_j}
=
(p_i-y_i)x_{ij}
$$

Averaging across observations:

$$
\boxed{
\frac{\partial\mathcal{L}_{\text{BCE}}}{\partial w_j}
=
\frac{1}{n}
\sum_{i=1}^{n}
(p_i-y_i)x_{ij}
}
$$

The vector form is:

$$
\boxed{
\nabla_{\mathbf{w}}\mathcal{L}_{\text{BCE}}
=
\frac{1}{n}X^T(\mathbf{p}-\mathbf{y})
}
$$

For the intercept:

$$
\boxed{
\frac{\partial\mathcal{L}_{\text{BCE}}}{\partial b}
=
\frac{1}{n}
\sum_{i=1}^{n}(p_i-y_i)
}
$$

#### Variable Dimensions

| Variable | Dimensions |
|---|---|
| $X$ | $n\times d$ |
| $\mathbf{w}$ | $d\times1$ |
| $\mathbf{p}$ | $n\times1$ |
| $\mathbf{y}$ | $n\times1$ |
| $X^T(\mathbf{p}-\mathbf{y})$ | $d\times1$ |

The term $p_i-y_i$ represents the prediction residual in
probability space.

This relationship is particularly relevant to optimization
and the influence of individual training observations.

---

## 5. Population Risk and Empirical Risk

### 5.1 Population Risk

Assume observations are generated by an unknown underlying
distribution:

$$
(X,Y)\sim P_{\text{data}}
$$

The population risk is:

$$
\boxed{
R(\theta)
=
\mathbb{E}_{(X,Y)\sim P_{\text{data}}}
\left[
\mathcal{L}(f_\theta(X),Y)
\right]
}
$$

#### Variable Definitions

| Symbol | Meaning |
|---|---|
| $R(\theta)$ | Expected loss over the underlying population |
| $P_{\text{data}}$ | Data-generating distribution |
| $f_\theta(X)$ | Model prediction for random input $X$ |
| $\mathcal{L}$ | Loss measuring prediction error |
| $\mathbb{E}$ | Expectation over the data distribution |

The ideal population-optimal parameters are:

$$
\theta^*_{\text{population}}
=
\arg\min_\theta R(\theta)
$$

However, the underlying distribution is generally unknown.

---

### 5.2 Empirical Risk

Given a finite training dataset:

$$
D_{\text{train}}
=
\{(\mathbf{x}_i,y_i)\}_{i=1}^{n}
$$

the empirical risk is:

$$
\boxed{
\hat{R}_{\text{train}}(\theta)
=
\frac{1}{n}
\sum_{i=1}^{n}
\mathcal{L}(f_\theta(\mathbf{x}_i),y_i)
}
$$

Empirical risk minimization (ERM) seeks:

$$
\hat{\theta}_{\text{ERM}}
=
\arg\min_\theta
\hat{R}_{\text{train}}(\theta)
$$

#### Fundamental Learning Problem

In general:

$$
\arg\min_\theta
\hat{R}_{\text{train}}(\theta)
\neq
\arg\min_\theta
R(\theta)
$$

The parameter configuration that minimizes training loss
need not minimize population risk.

This distinction motivates generalisation, regularisation,
and statistical learning theory.

---

## 6. Generalisation

Generalisation is the ability of a model to achieve good
predictive performance on unseen observations drawn from
the relevant data distribution.

### 6.1 Theoretical Generalisation Gap

$$
\boxed{
G(\theta)
=
R(\theta)
-
\hat{R}_{\text{train}}(\theta)
}
$$

where:

- $R(\theta)$ is the population risk.
- $\hat{R}_{\text{train}}(\theta)$ is the training risk.
- $G(\theta)$ is their difference.

Since population risk is unknown, validation performance
can be used to estimate this difference.

---

### 6.2 Validation Risk

Let $m$ denote the number of validation observations.

$$
\hat{R}_{\text{val}}(\theta)
=
\frac{1}{m}
\sum_{i=1}^{m}
\mathcal{L}
\left(
f_\theta(\mathbf{x}^{\text{val}}_i),
y_i^{\text{val}}
\right)
$$

The estimated generalisation gap is:

$$
\boxed{
\hat{G}(\theta)
=
\hat{R}_{\text{val}}(\theta)
-
\hat{R}_{\text{train}}(\theta)
}
$$

For metrics where higher values are better, such as accuracy:

$$
\boxed{
\hat{G}_{\text{accuracy}}
=
\operatorname{Accuracy}_{\text{train}}
-
\operatorname{Accuracy}_{\text{val}}
}
$$

#### Interpretation

| Observation | Possible Explanation |
|---|---|
| Low training loss, high validation loss | Overfitting |
| High training loss, high validation loss | Underfitting |
| Low training loss, low validation loss | Good generalisation |
| Small generalisation gap | Similar train and validation performance |
| Negative generalisation gap | Validation set may be easier or sampling variation may be present |

A small generalisation gap alone does not establish good
generalisation.

Validation risk is a noisy estimate of population risk.
Repeated model selection using the same validation set
can introduce selection bias.

---

## 7. Regularized Empirical Risk Minimization

### 7.1 General Objective

Instead of minimizing training loss alone:

$$
\hat{\theta}
=
\arg\min_\theta
\hat{R}_{\text{train}}(\theta)
$$

introduce a regularisation penalty:

$$
\boxed{
\mathcal{J}(\theta)
=
\hat{R}_{\text{train}}(\theta)
+
\lambda\Omega(\theta)
}
$$

The learned parameters are:

$$
\boxed{
\hat{\theta}_{\lambda}
=
\arg\min_\theta
\left[
\hat{R}_{\text{train}}(\theta)
+
\lambda\Omega(\theta)
\right]
}
$$

#### Variable Definitions

| Symbol | Meaning |
|---|---|
| $\mathcal{J}(\theta)$ | Complete optimization objective |
| $\hat{R}_{\text{train}}(\theta)$ | Empirical prediction loss |
| $\Omega(\theta)$ | Penalty measuring undesirable parameter configurations |
| $\lambda\geq0$ | Strength of the regularisation penalty |
| $\hat{\theta}_{\lambda}$ | Parameters learned under regularisation strength $\lambda$ |

#### Mathematical Relationships

When:

$$
\lambda=0
$$

the objective reduces to ordinary empirical risk minimization.

$$
\mathcal{J}(\theta)
=
\hat{R}_{\text{train}}(\theta)
$$

As $\lambda$ increases, the penalty receives greater relative
importance.

For two values $\lambda_2>\lambda_1\geq0$, assuming global
minimizers exist and all other conditions remain fixed:

$$
\Omega(\hat{\theta}_{\lambda_2})
\leq
\Omega(\hat{\theta}_{\lambda_1})
$$

$$
\hat{R}_{\text{train}}(\hat{\theta}_{\lambda_2})
\geq
\hat{R}_{\text{train}}(\hat{\theta}_{\lambda_1})
$$

Stronger regularisation cannot increase the optimal penalty
value, but may increase unpenalized training loss.

This does not imply that validation or population loss
must improve.

---

## 8. L2 Regularisation

### 8.1 Euclidean Norm

$$
\|\mathbf{w}\|_2
=
\sqrt{\sum_{j=1}^{d}w_j^2}
$$

The squared Euclidean norm is:

$$
\|\mathbf{w}\|_2^2
=
\sum_{j=1}^{d}w_j^2
$$

The L2 regularisation penalty is:

$$
\boxed{
\Omega_{L2}(\mathbf{w})
=
\frac{1}{2}\|\mathbf{w}\|_2^2
}
$$

The factor of one-half simplifies differentiation.

---

### 8.2 L2-Regularized Logistic Regression

Using the mean negative log-likelihood convention:

$$
\boxed{
\mathcal{J}(\mathbf{w},b)
=
-\frac{1}{n}
\sum_{i=1}^{n}
\left[
y_i\log p_i
+
(1-y_i)\log(1-p_i)
\right]
+
\frac{\lambda}{2}
\sum_{j=1}^{d}w_j^2
}
$$

Equivalently:

$$
\mathcal{J}(\mathbf{w},b)
=
\mathcal{L}_{\text{BCE}}(\mathbf{w},b)
+
\frac{\lambda}{2}\|\mathbf{w}\|_2^2
$$

The intercept $b$ is assumed to be unpenalized.

#### Mathematical Relationships

- Increasing $\lambda$ increases the cost of large coefficients.
- Increasing $|w_j|$ increases the penalty quadratically.
- Larger coefficients receive larger penalty gradients.
- L2 regularisation generally shrinks coefficients without
  forcing them to be exactly zero.

Although the overall coefficient norm decreases with stronger
regularisation at a global optimum, individual coefficients
need not decrease monotonically.

---

### 8.3 Numerical Illustration

Consider two fixed candidate models:

$$
\mathbf{w}_A=(10,8)
$$

$$
\mathbf{w}_B=(2,1)
$$

Their squared norms are:

$$
\|\mathbf{w}_A\|_2^2=164
$$

$$
\|\mathbf{w}_B\|_2^2=5
$$

Suppose their training losses are:

$$
\hat{R}_A=0.05
$$

$$
\hat{R}_B=0.20
$$

Their regularized objectives become:

$$
\mathcal{J}_A=0.05+82\lambda
$$

$$
\mathcal{J}_B=0.20+2.5\lambda
$$

The critical regularisation strength at which both objectives
are equal is obtained from:

$$
0.05+82\lambda
=
0.20+2.5\lambda
$$

$$
79.5\lambda=0.15
$$

$$
\lambda^*
=
\frac{0.15}{79.5}
\approx0.001887
$$

Therefore:

- When $\lambda<\lambda^*$, Model A has a lower objective.
- When $\lambda=\lambda^*$, both objectives are equal.
- When $\lambda>\lambda^*$, Model B has a lower objective.

This illustrates how regularisation may favor a model with
higher training loss but smaller coefficients.

The example compares two fixed models rather than solving
the complete optimization problem.

---

## 9. L1 and Elastic Net Regularisation

### 9.1 L1 Regularisation

The L1 norm is:

$$
\|\mathbf{w}\|_1
=
\sum_{j=1}^{d}|w_j|
$$

The L1-regularized objective is:

$$
\boxed{
\mathcal{J}(\theta)
=
\hat{R}_{\text{train}}(\theta)
+
\lambda\|\mathbf{w}\|_1
}
$$

For nonzero coefficients:

$$
\frac{\partial |w_j|}{\partial w_j}
=
\begin{cases}
1, & w_j>0\\
-1, & w_j<0
\end{cases}
$$

At zero, the subgradient is:

$$
\partial |w_j|\big|_{w_j=0}=[-1,1]
$$

Unlike L2 regularisation, L1 regularisation can encourage
coefficients to become exactly zero.

---

### 9.2 Elastic Net

Elastic Net combines L1 and L2 penalties.

$$
\boxed{
\mathcal{J}(\theta)
=
\hat{R}_{\text{train}}(\theta)
+
\lambda
\left[
\rho\|\mathbf{w}\|_1
+
\frac{1-\rho}{2}\|\mathbf{w}\|_2^2
\right]
}
$$

where:

$$
\rho\in[0,1]
$$

| Symbol | Meaning |
|---|---|
| $\lambda$ | Overall regularisation strength |
| $\rho$ | Relative contribution of L1 regularisation |
| $1-\rho$ | Relative contribution of L2 regularisation |

Special cases:

$$
\rho=0
\implies
\text{L2 regularisation}
$$

$$
\rho=1
\implies
\text{L1 regularisation}
$$

$$
0<\rho<1
\implies
\text{Elastic Net}
$$

### 9.3 Comparison

| Property | L1 | L2 |
|---|---|---|
| Penalty | $\sum_j |w_j|$ | $\frac{1}{2}\sum_j w_j^2$ |
| Penalty growth | Linear | Quadratic |
| Exact zero coefficients | Possible | Generally uncommon |
| Sparsity | Encouraged | Not directly encouraged |
| Differentiability | Not at zero | Everywhere |
| Bayesian interpretation | Laplace prior | Gaussian prior |

---

## 10. Gradient-Based Optimization

### 10.1 Unregularized Gradient Descent

Gradient descent updates model parameters in the opposite
direction of the objective gradient.

$$
\boxed{
\theta^{(t+1)}
=
\theta^{(t)}
-
\eta\nabla_\theta\mathcal{J}(\theta^{(t)})
}
$$

#### Variable Definitions

| Symbol | Meaning |
|---|---|
| $\theta^{(t)}$ | Parameters at iteration $t$ |
| $\theta^{(t+1)}$ | Updated parameters |
| $\eta>0$ | Learning rate |
| $\nabla_\theta\mathcal{J}$ | Gradient of objective with respect to parameters |

The learning rate determines the magnitude of the update.

A larger learning rate produces a larger update for the
same gradient but may cause instability.

---

### 10.2 Gradient of the L2 Penalty

$$
\Omega_{L2}(\mathbf{w})
=
\frac{1}{2}
\sum_{j=1}^{d}w_j^2
$$

Differentiating with respect to $w_j$:

$$
\frac{\partial\Omega_{L2}}{\partial w_j}
=
w_j
$$

Including regularisation strength:

$$
\frac{\partial}{\partial w_j}
\left(
\frac{\lambda}{2}\|\mathbf{w}\|_2^2
\right)
=
\lambda w_j
$$

In vector form:

$$
\nabla_{\mathbf{w}}
\left(
\frac{\lambda}{2}\|\mathbf{w}\|_2^2
\right)
=
\lambda\mathbf{w}
$$

---

### 10.3 Regularized Logistic Regression Gradient

Combining the binary cross-entropy gradient and L2 penalty:

$$
\boxed{
\nabla_{\mathbf{w}}\mathcal{J}
=
\frac{1}{n}X^T(\mathbf{p}-\mathbf{y})
+
\lambda\mathbf{w}
}
$$

For an individual coefficient:

$$
\frac{\partial\mathcal{J}}{\partial w_j}
=
\frac{1}{n}
\sum_{i=1}^{n}
(p_i-y_i)x_{ij}
+
\lambda w_j
$$

Since the intercept is unpenalized:

$$
\frac{\partial\mathcal{J}}{\partial b}
=
\frac{1}{n}
\sum_{i=1}^{n}(p_i-y_i)
$$

At a differentiable optimum:

$$
\nabla_{\mathbf{w}}\mathcal{J}=0
$$

Therefore:

$$
\frac{1}{n}X^T(\mathbf{p}-\mathbf{y})
=
-\lambda\mathbf{w}
$$

The optimum balances the prediction-loss gradient against
the regularisation gradient.

---

### 10.4 Weight Decay Interpretation

Using ordinary gradient descent:

$$
\mathbf{w}^{(t+1)}
=
\mathbf{w}^{(t)}
-
\eta
\left[
\nabla_{\mathbf{w}}\hat{R}_{\text{train}}
+
\lambda\mathbf{w}^{(t)}
\right]
$$

Rearranging:

$$
\boxed{
\mathbf{w}^{(t+1)}
=
(1-\eta\lambda)\mathbf{w}^{(t)}
-
\eta\nabla_{\mathbf{w}}\hat{R}_{\text{train}}
}
$$

The update consists of:

1. Coefficient shrinkage.
2. A gradient update that reduces prediction loss.

The shrinkage component is:

$$
(1-\eta\lambda)\mathbf{w}^{(t)}
$$

For:

$$
0<\eta\lambda<1
$$

the multiplicative shrinkage factor satisfies:

$$
0<1-\eta\lambda<1
$$

Consequently, the shrinkage component moves coefficients
towards zero without changing their signs.

This derivation applies to ordinary gradient descent.
The current logistic regression implementation uses L-BFGS,
so its literal update rule is different.

---

### 10.5 Convexity of Logistic Regression

Define the diagonal matrix:

$$
W=\operatorname{diag}
\left(
p_1(1-p_1),\ldots,p_n(1-p_n)
\right)
$$

where:

$$
W\in\mathbb{R}^{n\times n}
$$

The Hessian of the L2-regularized objective with respect
to the coefficients, holding the intercept fixed, is:

$$
\boxed{
H=
\frac{1}{n}X^TWX+\lambda I_d
}
$$

where:

- $H$ is the matrix of second-order partial derivatives.
- $I_d$ is the $d$-dimensional identity matrix.
- $W$ contains the sigmoid derivatives.
- $\lambda I_d$ is the curvature introduced by L2 regularisation.

Since:

$$
p_i(1-p_i)\geq0
$$

we have:

$$
X^TWX\succeq0
$$

For $\lambda>0$:

$$
H\succ0
$$

Thus, the objective is strictly convex in $\mathbf{w}$
for a fixed intercept.

The complete regularized logistic regression objective
is convex jointly in the coefficients and intercept.

Convexity is useful for data valuation because it reduces
the complications associated with non-convex optimization
when repeatedly retraining models.

---

## 11. Feature Standardization

### 11.1 Feature Mean

For feature $j$:

$$
\mu_j
=
\frac{1}{n}
\sum_{i=1}^{n}x_{ij}
$$

### 11.2 Feature Variance

Using the population variance convention employed by
StandardScaler:

$$
s_j^2
=
\frac{1}{n}
\sum_{i=1}^{n}
(x_{ij}-\mu_j)^2
$$

### 11.3 Standard Deviation

$$
s_j
=
\sqrt{
\frac{1}{n}
\sum_{i=1}^{n}
(x_{ij}-\mu_j)^2
}
$$

### 11.4 Standardized Feature

$$
\boxed{
x'_{ij}
=
\frac{x_{ij}-\mu_j}{s_j}
}
$$

For a nonconstant training feature:

$$
\operatorname{Mean}(x'_j)=0
$$

$$
\operatorname{Var}(x'_j)=1
$$

For constant features, a scaling factor of 1 is used
to avoid division by zero.

All preprocessing statistics must be learned using the
training dataset only.

Validation and test observations are transformed using
the corresponding training statistics.

---

### 11.5 Relationship Between Feature Scale and Regularisation

Suppose a feature is rescaled by a nonzero constant $c$:

$$
x'_j=cx_j
$$

To preserve the same linear contribution:

$$
w'_jx'_j=w_jx_j
$$

Therefore:

$$
w'_j=\frac{w_j}{c}
$$

The corresponding squared coefficient becomes:

$$
(w'_j)^2=\frac{w_j^2}{c^2}
$$

Consequently, changing feature scale can change the
regularisation penalty without changing the original
predictive contribution.

Standardization makes coefficient penalties more comparable
across features.

---

### 11.6 Coefficients in the Original Feature Space

Suppose logistic regression is trained on standardized features.

$$
z
=
\sum_{j=1}^{d}
w_j\frac{x_j-\mu_j}{s_j}
+b
$$

Expanding:

$$
z
=
\sum_{j=1}^{d}
\frac{w_j}{s_j}x_j
+
b
-
\sum_{j=1}^{d}
\frac{w_j\mu_j}{s_j}
$$

The equivalent original-scale coefficients are:

$$
w_j^{\text{original}}
=
\frac{w_j}{s_j}
$$

The equivalent original-scale intercept is:

$$
b^{\text{original}}
=
b-
\sum_{j=1}^{d}
\frac{w_j\mu_j}{s_j}
$$

For constant features, use the actual scaling factor
implemented by the scaler.

This distinction matters when interpreting learned coefficients
or comparing models fitted with different preprocessing
statistics.

---

## 12. Bias-Variance Trade-Off

### 12.1 Expected Prediction

Let $\hat{f}_D(x)$ denote a model trained on random dataset $D$.

Its expected prediction across possible training datasets is:

$$
\bar{f}(x)
=
\mathbb{E}_D[\hat{f}_D(x)]
$$

The expectation is over the randomness of the training dataset
and, where applicable, the learning procedure.

---

### 12.2 Bias

$$
\boxed{
\operatorname{Bias}[\hat{f}(x)]
=
\mathbb{E}_D[\hat{f}_D(x)]-f^*(x)
}
$$

where:

$$
f^*(x)=\mathbb{E}[Y\mid X=x]
$$

Bias measures the systematic difference between the average
learned prediction and the target conditional expectation.

---

### 12.3 Variance

$$
\boxed{
\operatorname{Var}[\hat{f}(x)]
=
\mathbb{E}_D
\left[
\left(
\hat{f}_D(x)-\bar{f}(x)
\right)^2
\right]
}
$$

Variance measures how sensitive learned predictions are to
changes in the training dataset.

---

### 12.4 Bias-Variance Decomposition

For squared-error prediction loss, assuming the test
observation is independent of the training procedure:

$$
\boxed{
\mathbb{E}_{D,Y\mid x}
\left[
(Y-\hat{f}_D(x))^2
\right]
=
\operatorname{Bias}[\hat{f}(x)]^2
+
\operatorname{Var}[\hat{f}(x)]
+
\operatorname{Var}(Y\mid X=x)
}
$$

The three components are:

| Component | Interpretation |
|---|---|
| Bias squared | Systematic prediction error |
| Variance | Sensitivity to training data |
| Conditional response variance | Irreducible uncertainty |

For binary classification with true conditional probability
$p^*(x)$:

$$
p^*(x)=P(Y=1\mid X=x)
$$

$$
\operatorname{Var}(Y\mid X=x)
=
p^*(x)(1-p^*(x))
$$

The standard additive bias-variance decomposition above
applies to squared-error loss, including squared error
on binary probabilities (Brier loss).

It should not be assumed to apply unchanged to binary
cross-entropy or classification error.

---

### 12.5 Effect of Regularisation

Typical qualitative relationships:

$$
\lambda\uparrow
\implies
\|\mathbf{w}\|_2\downarrow
$$

Stronger regularisation often:

- Increases bias.
- Reduces variance.
- Reduces sensitivity to individual observations.
- Improves generalisation when the variance reduction
  outweighs the additional bias.

These are typical tendencies rather than universal
guarantees, particularly for bias and variance at
individual input points.

---

### 12.6 Extreme Regularisation

Assuming the intercept is unpenalized and both classes
are present:

$$
\lambda\to+\infty
\implies
\mathbf{w}\to\mathbf{0}
$$

Consequently:

$$
p(x)
=
\sigma(\mathbf{w}^T\mathbf{x}+b)
\to
\sigma(b)
$$

The optimal intercept-only prediction approaches the
empirical positive-class proportion:

$$
\bar{y}
=
\frac{1}{n}\sum_{i=1}^{n}y_i
$$

$$
b
\to
\log\left(\frac{\bar{y}}{1-\bar{y}}\right)
$$

Therefore:

$$
p(x)\to\bar{y}
$$

The model becomes approximately independent of the input
features, illustrating how excessive regularisation can
cause underfitting.

---

## 13. Bayesian Interpretation of Regularisation

### 13.1 Bayes' Theorem

For continuous model parameters, using probability densities:

$$
\boxed{
p(\theta\mid D)
=
\frac{p(D\mid\theta)p(\theta)}
{p(D)}
}
$$

#### Variable Definitions

| Symbol | Meaning |
|---|---|
| $p(\theta\mid D)$ | Posterior density |
| $p(D\mid\theta)$ | Likelihood |
| $p(\theta)$ | Prior density |
| $p(D)$ | Marginal likelihood or evidence |
| $D$ | Observed dataset |
| $\theta$ | Unknown model parameters |

The evidence is:

$$
p(D)
=
\int p(D\mid\theta)p(\theta)\,d\theta
$$

Since the observed features are treated as given in logistic
regression, the conditioning on them is omitted here for
notational simplicity.

---

### 13.2 Maximum Likelihood Estimation

$$
\hat{\theta}_{\text{MLE}}
=
\arg\max_\theta p(D\mid\theta)
$$

Equivalently:

$$
\hat{\theta}_{\text{MLE}}
=
\arg\min_\theta
[-\log p(D\mid\theta)]
$$

MLE uses the likelihood without incorporating a prior
penalty.

---

### 13.3 Maximum A Posteriori Estimation

$$
\hat{\theta}_{\text{MAP}}
=
\arg\max_\theta p(\theta\mid D)
$$

Applying Bayes' theorem:

$$
\hat{\theta}_{\text{MAP}}
=
\arg\max_\theta
\frac{p(D\mid\theta)p(\theta)}
{p(D)}
$$

Since the evidence does not depend on $\theta$:

$$
\hat{\theta}_{\text{MAP}}
=
\arg\max_\theta
p(D\mid\theta)p(\theta)
$$

Taking logarithms:

$$
\hat{\theta}_{\text{MAP}}
=
\arg\max_\theta
\left[
\log p(D\mid\theta)
+
\log p(\theta)
\right]
$$

Equivalently:

$$
\boxed{
\hat{\theta}_{\text{MAP}}
=
\arg\min_\theta
\left[
-\log p(D\mid\theta)
-
\log p(\theta)
\right]
}
$$

The negative log-prior acts as a regularisation penalty.

---

### 13.4 Gaussian Prior and L2 Regularisation

Assume an isotropic Gaussian prior over the coefficients:

$$
\mathbf{w}
\sim
\mathcal{N}(\mathbf{0},\tau^2I_d)
$$

where:

| Symbol | Meaning |
|---|---|
| $\mathbf{0}$ | Prior mean vector |
| $\tau^2$ | Prior variance of each coefficient |
| $\tau$ | Prior standard deviation |
| $I_d$ | Identity matrix |
| $\tau^{-2}$ | Prior precision |

The prior density is:

$$
p(\mathbf{w})
=
\frac{1}{(2\pi\tau^2)^{d/2}}
\exp
\left(
-\frac{\|\mathbf{w}\|_2^2}{2\tau^2}
\right)
$$

Taking logarithms:

$$
\log p(\mathbf{w})
=
-\frac{d}{2}\log(2\pi\tau^2)
-
\frac{\|\mathbf{w}\|_2^2}{2\tau^2}
$$

For fixed $\tau$, discard terms independent of the
coefficients:

$$
-\log p(\mathbf{w})
=
\frac{1}{2\tau^2}\|\mathbf{w}\|_2^2
+\text{constant}
$$

Treating the intercept separately with a flat prior for
the MAP calculation:

$$
\boxed{
(\hat{\mathbf{w}},\hat{b})_{\text{MAP}}
=
\arg\min_{\mathbf{w},b}
\left[
-\log p(D\mid\mathbf{w},b)
+
\frac{1}{2\tau^2}\|\mathbf{w}\|_2^2
\right]
}
$$

This establishes the relationship between Gaussian priors
and L2 regularisation.

---

### 13.5 Regularisation Strength and Prior Precision

Using the summed negative log-likelihood convention:

$$
\mathcal{J}_{\text{sum}}
=
-\log p(D\mid\mathbf{w},b)
+
\frac{\lambda_{\text{sum}}}{2}
\|\mathbf{w}\|_2^2
$$

we obtain:

$$
\boxed{
\lambda_{\text{sum}}=\frac{1}{\tau^2}
}
$$

Using the mean negative log-likelihood convention:

$$
\mathcal{J}_{\text{mean}}
=
-\frac{1}{n}\log p(D\mid\mathbf{w},b)
+
\frac{\lambda_{\text{mean}}}{2}
\|\mathbf{w}\|_2^2
$$

we obtain:

$$
\boxed{
\lambda_{\text{mean}}
=
\frac{1}{n\tau^2}
}
$$

Therefore:

$$
\boxed{
\lambda_{\text{sum}}
=
n\lambda_{\text{mean}}
}
$$

#### Mathematical Relationships

$$
\tau^2\uparrow
\implies
\lambda_{\text{sum}}\downarrow
$$

$$
\tau^2\downarrow
\implies
\lambda_{\text{sum}}\uparrow
$$

For a fixed prior variance:

$$
n\uparrow
\implies
\lambda_{\text{mean}}\downarrow
$$

Interpretation:

- Smaller prior variance implies stronger preference for
  coefficients close to zero.
- Larger prior variance permits larger coefficient values.
- A fixed prior becomes relatively less influential as the
  amount of observed data increases.

The distinction between summed and averaged objectives
must be retained when comparing regularisation parameters.

---

### 13.6 Laplace Prior and L1 Regularisation

Assume independent Laplace priors for each coefficient:

$$
w_j\sim\operatorname{Laplace}(0,a)
$$

where $a>0$ is the prior scale parameter.

The prior density is:

$$
p(w_j)
=
\frac{1}{2a}
\exp\left(-\frac{|w_j|}{a}\right)
$$

Assuming independence:

$$
p(\mathbf{w})
=
\prod_{j=1}^{d}p(w_j)
$$

Taking the negative logarithm:

$$
-\log p(\mathbf{w})
=
\frac{1}{a}
\sum_{j=1}^{d}|w_j|
+\text{constant}
$$

Therefore:

$$
\hat{\mathbf{w}}_{\text{MAP}}
=
\arg\min_{\mathbf{w}}
\left[
-\log p(D\mid\mathbf{w})
+
\frac{1}{a}\|\mathbf{w}\|_1
\right]
$$

The intercept is omitted here for simplicity.

Using the summed negative log-likelihood:

$$
\lambda_{\text{sum}}=\frac{1}{a}
$$

Using the mean negative log-likelihood:

$$
\lambda_{\text{mean}}=\frac{1}{na}
$$

This establishes the relationship between Laplace priors
and L1 regularisation.

---

### 13.7 MAP versus Full Bayesian Inference

MAP produces a single parameter estimate:

$$
\hat{\theta}_{\text{MAP}}
=
\arg\max_\theta p(\theta\mid D)
$$

Full Bayesian inference retains the posterior distribution:

$$
p(\theta\mid D)
$$

The posterior predictive distribution is:

$$
\boxed{
p(y_*\mid x_*,D)
=
\int
p(y_*\mid x_*,\theta)
p(\theta\mid D)\,d\theta
}
$$

where:

- $x_*$ is an unseen input.
- $y_*$ is its unknown response.
- $\theta$ represents possible parameter configurations.

MAP uses one parameter configuration.

Full Bayesian prediction averages over parameter uncertainty.

For Bayesian logistic regression, this integral generally
does not have a simple closed-form solution.

This motivates computational inference techniques such as:

- Monte Carlo methods.
- Markov chain Monte Carlo.
- Variational inference.
- Laplace approximation.

---

## 14. Evaluation Metrics

### 14.1 Confusion Matrix Notation

| Symbol | Meaning |
|---|---|
| $TP$ | True positives |
| $TN$ | True negatives |
| $FP$ | False positives |
| $FN$ | False negatives |

For the current experiment, the positive class is digit 8.

---

### 14.2 Accuracy

$$
\boxed{
\operatorname{Accuracy}
=
\frac{TP+TN}{TP+TN+FP+FN}
}
$$

For $m$ evaluation observations:

$$
\operatorname{Accuracy}
=
\frac{1}{m}
\sum_{i=1}^{m}
\mathbb{1}(\hat{y}_i=y_i)
$$

where $\mathbb{1}$ is the indicator function.

Accuracy lies within:

$$
0\leq\operatorname{Accuracy}\leq1
$$

For a validation set containing 72 observations, the smallest
nonzero change in accuracy is:

$$
\Delta\operatorname{Accuracy}
=
\frac{1}{72}
\approx0.01389
$$

This corresponds to approximately 1.39 percentage points.

Accuracy may therefore be too coarse to detect subtle
changes in predictive probabilities.

---

### 14.3 Precision

$$
\boxed{
\operatorname{Precision}
=
\frac{TP}{TP+FP}
}
$$

Precision measures the fraction of predicted positives
that are actually positive.

---

### 14.4 Recall

$$
\boxed{
\operatorname{Recall}
=
\frac{TP}{TP+FN}
}
$$

Recall measures the fraction of actual positives that
are correctly identified.

---

### 14.5 F1-Score

$$
\boxed{
F_1
=
2
\frac{
\operatorname{Precision}
\cdot
\operatorname{Recall}
}{
\operatorname{Precision}
+
\operatorname{Recall}
}
}
$$

Equivalently:

$$
F_1
=
\frac{2TP}{2TP+FP+FN}
$$

These ratios require nonzero denominators. Undefined
cases must be handled using a documented convention.

---

### 14.6 Log Loss

$$
\boxed{
\operatorname{LogLoss}
=
-\frac{1}{m}
\sum_{i=1}^{m}
\left[
y_i\log p_i
+
(1-y_i)\log(1-p_i)
\right]
}
$$

Log loss is binary cross-entropy evaluated on the
specified evaluation dataset.

Unlike accuracy and F1-score, log loss accounts for
predicted probabilities.

For example, if the true class is positive:

$$
p_A=0.51
$$

$$
p_B=0.99
$$

Both predictions are correct at threshold 0.5.

However:

$$
\mathcal{L}_A=-\log(0.51)\approx0.6733
$$

$$
\mathcal{L}_B=-\log(0.99)\approx0.0101
$$

This sensitivity makes log loss a useful candidate
utility function for data valuation.

---

## 15. Relationship to Implementation

### 15.1 Regularisation Hyperparameters

The theoretical coefficient $\lambda$ controls the strength
of the penalty in a specified mathematical objective.

In the scikit-learn version used for the current experiment,
the reported API relationship is:

$$
\alpha=\frac{1}{C}
$$

where:

| Parameter | Meaning |
|---|---|
| `alpha` | Direct regularisation strength |
| `C` | Previous inverse regularisation parameter |
| `l1_ratio` | Relative L1 contribution |
| `max_iter` | Maximum optimization iterations |
| `solver` | Optimization algorithm |

Consequently:

$$
C\uparrow
\implies
\alpha\downarrow
$$

$$
\alpha\uparrow
\implies
\text{Stronger regularisation}
$$

The current baseline configuration uses:

- alpha = 1.0
- l1_ratio = 0.0
- solver = lbfgs
- max_iter = 1000
- Preprocessing = StandardScaler

### Important Normalisation Caveat

Do not automatically assume:

$$
\alpha=\lambda_{\text{mean}}
$$

The relationship between an implementation's hyperparameter
and the theoretical regularisation coefficient depends on:

- Summed versus averaged training loss.
- Sample weighting.
- Solver-specific conventions.
- Library version.

Always verify the exact objective implemented by the library.

This is especially important when comparing models trained
on subsets of different sizes.

---

## 16. Mathematical Foundations of Data Valuation

### 16.1 Training Subsets

Let the complete training dataset be:

$$
D=\{z_1,\ldots,z_n\}
$$

where, in this section only:

$$
z_i=(\mathbf{x}_i,y_i)
$$

denotes a training observation rather than a logistic
regression linear score.

A training subset satisfies:

$$
S\subseteq D
$$

Let $A$ denote a learning algorithm.

The model trained on subset $S$ is:

$$
f_S=A(S)
$$

The learning algorithm includes the defined preprocessing,
model architecture, optimization procedure, and
regularisation configuration.

---

### 16.2 Utility Function

Let:

$$
V:2^D\to\mathbb{R}
$$

where:

- $2^D$ is the collection of all subsets of $D$.
- $V(S)$ measures the utility of training subset $S$.

Accuracy-based utility:

$$
V_{\text{acc}}(S)
=
\operatorname{Accuracy}_{\text{val}}(f_S)
$$

Log-loss-based utility:

$$
V_{\text{loss}}(S)
=
-\operatorname{LogLoss}_{\text{val}}(f_S)
$$

The negative sign ensures that higher utility corresponds
to better model performance.

Utility must also be explicitly defined for subsets on
which logistic regression cannot ordinarily be fitted,
including empty and single-class subsets.

---

### 16.3 Marginal Contribution

For observation $z_i\notin S$:

$$
\boxed{
\Delta_i(S)
=
V(S\cup\{z_i\})-V(S)
}
$$

#### Variable Definitions

| Symbol | Meaning |
|---|---|
| $S$ | Existing training subset |
| $z_i$ | Candidate training observation |
| $V(S)$ | Utility without observation $i$ |
| $V(S\cup\{z_i\})$ | Utility after adding observation $i$ |
| $\Delta_i(S)$ | Marginal contribution of observation $i$ |

Interpretation:

$$
\Delta_i(S)>0
\implies
\text{Positive marginal contribution}
$$

$$
\Delta_i(S)=0
\implies
\text{No measured marginal contribution}
$$

$$
\Delta_i(S)<0
\implies
\text{Negative marginal contribution}
$$

The contribution of an observation depends on the subset
to which it is added.

---

### 16.4 Exact Data Shapley Value

The Shapley value of observation $i$ is:

$$
\boxed{
\phi_i
=
\sum_{S\subseteq D\setminus\{z_i\}}
\frac{|S|!(n-|S|-1)!}{n!}
\left[
V(S\cup\{z_i\})-V(S)
\right]
}
$$

where:

| Symbol | Meaning |
|---|---|
| $\phi_i$ | Shapley value of observation $i$ |
| $n$ | Total number of training observations |
| $S$ | Subset excluding observation $i$ |
| $|S|$ | Cardinality of subset $S$ |
| $V$ | Utility function |
| $!$ | Factorial operation |

An equivalent representation is:

$$
\boxed{
\phi_i
=
\mathbb{E}_{\pi}
\left[
V(P_i^\pi\cup\{z_i\})
-
V(P_i^\pi)
\right]
}
$$

where:

- $\pi$ is a uniformly sampled permutation of the dataset.
- $P_i^\pi$ is the set of observations preceding
  observation $i$ in permutation $\pi$.

The Shapley value averages marginal contributions across
possible contexts.

The exact subset-based computation involves an exponential
number of potential training subsets.

---

### 16.5 Relationship Between Regularisation and Data Value

Explicitly include the regularisation coefficient in
the learning algorithm:

$$
f_{S,\lambda}=A_\lambda(S)
$$

Define utility as:

$$
V_\lambda(S)
=
-\operatorname{LogLoss}_{\text{val}}(f_{S,\lambda})
$$

Then the marginal contribution becomes:

$$
\Delta_{i,\lambda}(S)
=
V_\lambda(S\cup\{z_i\})
-
V_\lambda(S)
$$

Consequently, the Shapley value also depends on the
regularisation configuration:

$$
\phi_i=\phi_i(\lambda)
$$

In general, it is possible that:

$$
\phi_i(\lambda_1)
\neq
\phi_i(\lambda_2)
$$

even when the dataset and utility metric remain unchanged.

Data value is therefore not necessarily an intrinsic
property of an observation.

It depends on:

- The learning algorithm.
- The regularisation configuration.
- The available training observations.
- The preprocessing procedure.
- The utility function.
- The evaluation dataset.

---

### 16.6 Effect of Training Subset Size

Suppose the learning objective is:

$$
\mathcal{J}_S(\theta)
=
\frac{1}{|S|}
\sum_{z_i\in S}\mathcal{L}_i(\theta)
+
\frac{\lambda_{\text{mean}}}{2}
\|\mathbf{w}\|_2^2
$$

Holding $\lambda_{\text{mean}}$ fixed maintains a fixed
penalty coefficient relative to the mean training loss.

Alternatively, consider:

$$
\mathcal{J}_S(\theta)
=
\sum_{z_i\in S}\mathcal{L}_i(\theta)
+
\frac{\lambda_{\text{sum}}}{2}
\|\mathbf{w}\|_2^2
$$

Dividing by $|S|$:

$$
\mathcal{J}'_S(\theta)
=
\frac{1}{|S|}
\sum_{z_i\in S}\mathcal{L}_i(\theta)
+
\frac{\lambda_{\text{sum}}}{2|S|}
\|\mathbf{w}\|_2^2
$$

The equivalent coefficient is:

$$
\lambda_{\text{mean}}(S)
=
\frac{\lambda_{\text{sum}}}{|S|}
$$

Thus, holding a summed-loss penalty fixed causes its
relative strength in the mean-loss objective to increase
as the training subset becomes smaller.

This relationship must be considered when repeatedly
training models on subsets of different cardinalities.

Both conventions are valid, but they define different
learning procedures and potentially different data values.

---

## 17. Quick Mathematical Relationship Reference

| Relationship | Consequence |
|---|---|
| $z\uparrow$ | Predicted probability increases |
| $z=0$ | Predicted probability equals 0.5 |
| $w_j\uparrow$ | Greater signed contribution per unit of feature $j$ |
| $|w_j|\uparrow$ | Greater log-odds sensitivity to feature $j$ |
| $p_{\text{true}}\uparrow$ | Cross-entropy decreases |
| $p_{\text{true}}\to0$ | Cross-entropy approaches infinity |
| $\lambda\uparrow$ | Optimal L2 coefficient norm cannot increase |
| $\lambda\uparrow$ | Unpenalized optimal training loss cannot decrease |
| $\lambda\to0$ | Objective approaches unregularized ERM |
| $\lambda\to\infty$ | Penalized coefficients approach zero |
| $\eta\uparrow$ | Larger gradient descent update for fixed gradient |
| $\tau^2\uparrow$ | Gaussian prior precision decreases |
| $\tau^2\downarrow$ | Gaussian prior precision increases |
| $C\uparrow$ | Regularisation weakens under the inverse-strength convention |
| $\alpha\uparrow$ | Regularisation strengthens under the direct-strength convention |
| $|S|\downarrow$ | Effective mean-loss penalty increases for fixed summed-loss penalty |
| $\Delta_i(S)>0$ | Observation improves the specified subset utility |
| $\Delta_i(S)<0$ | Observation reduces the specified subset utility |
| $\lambda$ changes | Data Shapley values may change |
| $V$ changes | Data Shapley values may change |

---

## 18. Core Equations at a Glance

### Logistic Regression

$$
p=\sigma(\mathbf{w}^T\mathbf{x}+b)
$$

### Sigmoid

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

### Log-Odds

$$
z=\log\left(\frac{p}{1-p}\right)
$$

### Binary Cross-Entropy

$$
\mathcal{L}_{\text{BCE}}
=
-\frac{1}{n}
\sum_{i=1}^{n}
[y_i\log p_i+(1-y_i)\log(1-p_i)]
$$

### Population Risk

$$
R(\theta)
=
\mathbb{E}_{(X,Y)\sim P_{\text{data}}}
[\mathcal{L}(f_\theta(X),Y)]
$$

### Empirical Risk

$$
\hat{R}_{\text{train}}(\theta)
=
\frac{1}{n}
\sum_{i=1}^{n}
\mathcal{L}(f_\theta(\mathbf{x}_i),y_i)
$$

### Generalisation Gap

$$
\hat{G}
=
\hat{R}_{\text{val}}
-
\hat{R}_{\text{train}}
$$

### L2-Regularized Objective

$$
\mathcal{J}
=
\mathcal{L}_{\text{BCE}}
+
\frac{\lambda}{2}\|\mathbf{w}\|_2^2
$$

### Regularized Gradient

$$
\nabla_{\mathbf{w}}\mathcal{J}
=
\frac{1}{n}X^T(\mathbf{p}-\mathbf{y})
+
\lambda\mathbf{w}
$$

### Gradient Descent Update

$$
\mathbf{w}^{(t+1)}
=
(1-\eta\lambda)\mathbf{w}^{(t)}
-
\eta\nabla_{\mathbf{w}}\hat{R}_{\text{train}}
$$

### Bayes' Theorem

$$
p(\theta\mid D)
=
\frac{p(D\mid\theta)p(\theta)}{p(D)}
$$

### MAP Estimation

$$
\hat{\theta}_{\text{MAP}}
=
\arg\min_\theta
[-\log p(D\mid\theta)-\log p(\theta)]
$$

### Gaussian Prior and L2 Regularisation

$$
\mathbf{w}\sim\mathcal{N}(\mathbf{0},\tau^2I_d)
$$

$$
\lambda_{\text{sum}}=\frac{1}{\tau^2}
$$

$$
\lambda_{\text{mean}}=\frac{1}{n\tau^2}
$$

### Marginal Data Contribution

$$
\Delta_i(S)
=
V(S\cup\{z_i\})-V(S)
$$

### Data Shapley

$$
\phi_i
=
\mathbb{E}_{\pi}[\Delta_i(P_i^\pi)]
$$

---

## 19. Research Principles

1. Minimizing empirical risk does not necessarily minimize
   population risk.

2. Regularisation modifies the learning objective rather
   than directly minimizing generalisation error.

3. Stronger regularisation can reduce sensitivity to training
   observations but can also cause underfitting.

4. Generalisation must be evaluated using observations not
   used to fit the model.

5. Preprocessing is part of the learning procedure.

6. Validation accuracy and log loss measure different
   aspects of predictive performance.

7. Mathematical objective normalisation must be documented.

8. Data valuation depends on the learning procedure and
   utility function.

9. Theoretical expectations must be distinguished from
   empirical observations.

10. Every experimental variable should have a precise
    mathematical or operational definition.

---

## 20. References for Further Study

- An Introduction to Statistical Learning
  - Statistical learning
  - Logistic regression
  - Regularisation
  - Model assessment

- The Elements of Statistical Learning
  - Linear methods for classification
  - Model assessment and selection

- Pattern Recognition and Machine Learning
  - Probabilistic classification
  - Bayesian inference
  - Regularisation

- Probabilistic Machine Learning: An Introduction
  - Probability theory
  - Generalized linear models
  - Optimization
  - Bayesian decision theory

- Boyd and Vandenberghe, Convex Optimization
  - Convex functions
  - Gradients and Hessians
  - Unconstrained minimization

- Stanford CS229 Lecture Notes
  - Logistic regression
  - Generalized linear models
  - Regularisation and learning theory

- Ghorbani and Zou, Data Shapley:
  Equitable Valuation of Data for Machine Learning (2019)
  - Utility functions
  - Marginal data contributions
  - Shapley-based data valuation