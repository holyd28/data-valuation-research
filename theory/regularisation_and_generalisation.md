# Mathematical Handbook: Regularisation and Generalisation

## 0. Purpose

A reference for the mathematical relationships underlying logistic regression, statistical inference, regularisation, generalisation, optimization, evaluation and data valuation. Each section defines its notation, states the relevant assumptions and explains how changing one variable affects another.

## Contents

- [1. General mathematical notation](#1-general-mathematical-notation)
- [2. Logistic regression](#2-logistic-regression)
- [3. Maximum likelihood estimation](#3-maximum-likelihood-estimation)
- [4. Binary cross-entropy](#4-binary-cross-entropy)
- [5. Population risk and empirical risk](#5-population-risk-and-empirical-risk)
- [6. Generalisation](#6-generalisation)
- [7. Regularized empirical risk minimization](#7-regularized-empirical-risk-minimization)
- [8. L2 regularisation](#8-l2-regularisation)
- [9. L1 and Elastic Net regularisation](#9-l1-and-elastic-net-regularisation)
- [10. Gradient-based optimization](#10-gradient-based-optimization)
- [11. Feature standardization](#11-feature-standardization)
- [12. Bias-variance trade-off](#12-bias-variance-trade-off)
- [13. Bayesian interpretation of regularisation](#13-bayesian-interpretation-of-regularisation)
- [14. Evaluation metrics](#14-evaluation-metrics)
- [15. Relationship to implementation](#15-relationship-to-implementation)
- [16. Mathematical foundations of data valuation](#16-mathematical-foundations-of-data-valuation)
- [17. Quick mathematical relationship reference](#17-quick-mathematical-relationship-reference)
- [18. Core equations at a glance](#18-core-equations-at-a-glance)
- [19. Research principles](#19-research-principles)
- [20. References for further study](#20-references-for-further-study)

---

## 1. General mathematical notation

| Symbol | Definition |
| --- | --- |
| $`X`$ | Random input feature vector; also used for a design matrix when explicitly indicated |
| $`Y`$ | Random response variable |
| $`\mathbf{x}_i`$ | Feature vector of observation i |
| $`x_{ij}`$ | Value of feature j for observation i |
| $`y_i`$ | Observed binary label of observation i |
| $`n`$ | Number of training observations |
| $`d`$ | Number of input features |
| $`m`$ | Number of evaluation observations |
| $`i,j`$ | Observation and feature indices, respectively |
| $`D`$ | Dataset of observations |
| $`D_{\text{train}},D_{\text{val}},D_{\text{test}}`$ | Training, validation and test datasets |
| $`\theta`$ | Complete set of learnable model parameters |
| $`\mathbf{w}`$ | Vector of model coefficients |
| $`w_j`$ | Coefficient corresponding to feature j |
| $`b`$ | Model intercept |
| $`f_\theta`$ | Prediction function parameterized by theta |
| $`\hat{y}_i`$ | Predicted class |
| $`p_i`$ | Predicted probability of class 1 |
| $`z_i`$ | Linear score (Section 16 uses this symbol for a training observation instead) |
| $`\mathcal{L}`$ | Prediction loss function |
| $`\mathcal{J}`$ | Complete optimization objective |
| $`\lambda`$ | Regularisation coefficient |
| $`\Omega`$ | Regularisation penalty function |
| $`\eta`$ | Learning rate |
| $`t`$ | Optimization iteration |
| $`\mathbb{E}`$ | Expectation operator |
| Var(A) | Variance of random quantity A |
| $`\nabla`$ | Gradient operator |
| $`\Vert\cdot\Vert_2`$ | Euclidean norm |
| $`\Vert\cdot\Vert_1`$ | L1 norm |
| $`P_{\text{data}}`$ | Underlying data-generating distribution |

All logarithms are natural unless otherwise stated. Vector quantities are column vectors. When standardization is used, the model equations operate on the transformed features unless explicitly stated otherwise.

### 1.1 Current experimental dimensions

For the binary digits classification experiment:

```math
\begin{aligned}
n_{\text{total}} &= 357 \\
n_{\text{train}} &= 213 \\
n_{\text{val}} &= 72 \\
n_{\text{test}} &= 72 \\
d &= 64
\end{aligned}
```

Each 8-by-8 image is flattened into a 64-dimensional feature vector.

```math
\mathbf{x}_i \in \mathbb{R}^{64},\qquad
X_{\text{train}} \in \mathbb{R}^{213\times64},\qquad
\mathbf{y}_{\text{train}} \in \{0,1\}^{213}
```

Class encoding: digit 3 is class 0; digit 8 is class 1. Keep the test set untouched during model development and valuation.

---

## 2. Logistic regression

### 2.1 Linear score

```math
z_i = \mathbf{w}^{T}\mathbf{x}_i+b = \sum_{j=1}^{d}w_jx_{ij}+b
```

Here $`\mathbf{w},\mathbf{x}_i\in\mathbb{R}^{d}`$, $`b\in\mathbb{R}`$ and $`z_i\in\mathbb{R}`$. The coefficient sign determines the direction of the feature's effect, its magnitude determines the sensitivity of the score, and the intercept shifts the score independently of the features.

```math
\frac{\partial z_i}{\partial x_{ij}} = w_j
```

### 2.2 Sigmoid function

```math
\sigma(z) = \frac{1}{1+e^{-z}}
```

```math
p_i = P_\theta(Y=1\mid X=\mathbf{x}_i) = \sigma(\mathbf{w}^{T}\mathbf{x}_i+b)
```

```math
P_\theta(Y=0\mid X=\mathbf{x}_i) = 1-p_i
```

Properties:

```math
\begin{aligned}
0 &< \sigma(z) < 1 \\
\lim_{z\to-\infty}\sigma(z) &= 0 \\
\lim_{z\to+\infty}\sigma(z) &= 1 \\
\sigma(0) &= \frac{1}{2} \\
\frac{d\sigma(z)}{dz} &= \sigma(z)(1-\sigma(z)) = p(1-p) \\
\max_z\sigma'(z) &= \frac{1}{4}
\end{aligned}
```

The sigmoid is strictly increasing. Sensitivity to the score is greatest at probability 0.5 and decreases toward either extreme. Valid estimated probabilities are not necessarily calibrated probabilities.

### 2.3 Probability, odds and log-odds

For $`0<p<1`$:

```math
Odds(p) = \frac{p}{1-p},\qquad Logit(p) = \log\left(\frac{p}{1-p}\right)
```

Logistic regression models log-odds as an affine function of features:

```math
\log\left(\frac{p_i}{1-p_i}\right) = \mathbf{w}^{T}\mathbf{x}_i+b = z_i
```

Derivation of the sigmoid:

```math
\begin{aligned}
\log\left(\frac{p}{1-p}\right) &= z \\
\frac{p}{1-p} &= e^z \\
p &= e^z(1-p) \\
p(1+e^z) &= e^z \\
p &= \frac{e^z}{1+e^z} = \frac{1}{1+e^{-z}}
\end{aligned}
```

```math
\sigma(Logit(p)) = p,\qquad Logit(\sigma(z)) = z
```

A one-unit increase in feature j changes log-odds by its coefficient and multiplies the odds by $`e^{w_j}`$, holding all other features fixed.

```math
\frac{\partial p}{\partial x_j} = w_jp(1-p)
```

Unlike the effect on log-odds, the effect on probability depends on the current probability. A positive coefficient increases probability, a negative coefficient decreases it, and zero has no direct effect.

### 2.4 Classification threshold

Let $`q\in(0,1)`$ be the threshold. Using an illustrative convention assigning ties to class 1:

```math
\hat{y}_i =
\begin{cases}
1, & p_i \geq q \\
0, & p_i < q
\end{cases}
```

For threshold 0.5:

```math
\sigma(\mathbf{w}^{T}\mathbf{x}+b)\geq0.5
\iff \mathbf{w}^{T}\mathbf{x}+b\geq0
```

```math
\boxed{\mathbf{w}^{T}\mathbf{x}+b=0}
```

For arbitrary q:

```math
\mathbf{w}^{T}\mathbf{x}+b = \log\left(\frac{q}{1-q}\right)
```

The boundary is an affine hyperplane of dimension d minus 1 for nonzero weights (63 dimensions in this experiment). The sigmoid is nonlinear, but the decision boundary is linear in the supplied features. Nonlinear feature transformations can change the geometry in the original space. Library tie-breaking may differ from the illustrative convention.

---

## 3. Maximum likelihood estimation

### 3.1 Bernoulli distribution

```math
Y_i\mid\mathbf{x}_i\sim\mathrm{Bernoulli}(p_i),\qquad y_i\in\{0,1\}
```

```math
P_\theta(Y_i=y_i\mid\mathbf{x}_i)=p_i^{y_i}(1-p_i)^{1-y_i}
```

This gives probability p for label 1 and 1 minus p for label 0.

### 3.2 Likelihood function

Assuming conditional independence of labels given features and parameters $`\theta=(\mathbf{w},b)`$:

```math
L(\theta;D)=\prod_{i=1}^{n}p_i^{y_i}(1-p_i)^{1-y_i}
```

```math
\hat{\theta}_{\text{MLE}}=\arg\max_\theta L(\theta;D)
```

Likelihood compares parameters for fixed observed data; probability describes possible outcomes for fixed parameters.

### 3.3 Log-likelihood

```math
\ell(\theta;D)=\log L(\theta;D)=\sum_{i=1}^{n}\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right]
```

```math
\arg\max_\theta L(\theta;D)=\arg\max_\theta\ell(\theta;D)
```

The logarithm preserves the maximizer, converts products to sums, simplifies differentiation and improves numerical stability compared with multiplying small probabilities.

### 3.4 Negative log-likelihood

```math
\hat{\theta}_{\text{MLE}}=\arg\min_\theta[-\ell(\theta;D)]
```

```math
-\ell(\theta;D)=-\sum_{i=1}^{n}\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right]
```

---

## 4. Binary cross-entropy

### 4.1 Individual observation loss

```math
\mathcal{L}_i=-\left[y_i\log p_i+(1-y_i)\log(1-p_i)\right]
```

```math
\mathcal{L}_i=\begin{cases}
-\log p_i, & y_i=1 \\
-\log(1-p_i), & y_i=0
\end{cases}
```

Writing $`p_{\text{true}}`$ for the probability assigned to the observed class:

```math
\mathcal{L}_i=-\log p_{\text{true}}
```

| Probability of true class | Loss |
| ---: | ---: |
| 0.99 | 0.0101 |
| 0.90 | 0.1054 |
| 0.51 | 0.6733 |
| 0.50 | 0.6931 |
| 0.10 | 2.3026 |
| 0.01 | 4.6052 |

```math
\lim_{p_{\text{true}}\to1}(-\log p_{\text{true}})=0,\qquad
\lim_{p_{\text{true}}\to0^+}(-\log p_{\text{true}})=+\infty
```

BCE strongly penalizes confidently incorrect predictions.

### 4.2 Mean binary cross-entropy

```math
\boxed{\mathcal{L}_{\text{BCE}}(\theta)=-\frac{1}{n}\sum_{i=1}^{n}[y_i\log p_i+(1-y_i)\log(1-p_i)]}
```

```math
\mathcal{L}_{\text{BCE}}(\theta)=-\frac{1}{n}\ell(\theta;D)
```

```math
\arg\min_\theta\mathcal{L}_{\text{BCE}}(\theta)=\arg\max_\theta\ell(\theta;D)
```

Minimizing unregularized BCE is equivalent to MLE if a finite optimum exists. Linearly separable data may yield no finite unregularized logistic regression MLE.

### 4.3 Gradient of binary cross-entropy

```math
\begin{aligned}
\frac{\partial\mathcal{L}_i}{\partial p_i}&=-\frac{y_i}{p_i}+\frac{1-y_i}{1-p_i} \\
&=\frac{p_i-y_i}{p_i(1-p_i)} \\
\frac{\partial p_i}{\partial z_i}&=p_i(1-p_i) \\
\frac{\partial\mathcal{L}_i}{\partial z_i}&=\frac{\partial\mathcal{L}_i}{\partial p_i}\frac{\partial p_i}{\partial z_i}=p_i-y_i
\end{aligned}
```

Since $`\partial z_i/\partial w_j=x_{ij}`$ and $`\partial z_i/\partial b=1`$:

```math
\frac{\partial\mathcal{L}_i}{\partial w_j}=(p_i-y_i)x_{ij}
```

```math
\boxed{\frac{\partial\mathcal{L}_{\text{BCE}}}{\partial w_j}=\frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)x_{ij}}
```

```math
\boxed{\nabla_{\mathbf{w}}\mathcal{L}_{\text{BCE}}=\frac{1}{n}X^T(\mathbf{p}-\mathbf{y})}
```

```math
\frac{\partial\mathcal{L}_{\text{BCE}}}{\partial b}=\frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)
```

| Variable | Dimensions / purpose |
| --- | --- |
| X | n by d design matrix, containing the features supplied to the classifier |
| w | d by 1 coefficient vector |
| p | n by 1 predicted probability vector |
| y | n by 1 observed label vector |
| p minus y | n by 1 probability residual vector |
| $`X^T(\mathbf{p}-\mathbf{y})`$ | d by 1 summed coefficient gradient |

The residual measures prediction error in probability space. Its product with the feature vector determines the observation's contribution to the gradient; high loss does not by itself establish that an observation is harmful.

---

## 5. Population risk and empirical risk

### 5.1 Population risk

Assume future observations are drawn from the target distribution:

```math
(X,Y)\sim P_{\text{data}}
```

```math
\boxed{R(\theta)=\mathbb{E}_{(X,Y)\sim P_{\text{data}}}[\mathcal{L}(f_\theta(X),Y)]}
```

R is expected prediction loss. The expectation averages over future observations; the prediction function uses parameters theta.

```math
\theta^*_{\text{population}}=\arg\min_\theta R(\theta)
```

The population distribution is generally unknown, so this objective cannot be computed directly.

### 5.2 Empirical risk

```math
D_{\text{train}}=\{(\mathbf{x}_i,y_i)\}_{i=1}^{n}
```

```math
\boxed{\hat{R}_{\text{train}}(\theta)=\frac{1}{n}\sum_{i=1}^{n}\mathcal{L}(f_\theta(\mathbf{x}_i),y_i)}
```

```math
\hat{\theta}_{\text{ERM}}=\arg\min_\theta\hat{R}_{\text{train}}(\theta)
```

In general these minimizers need not coincide:

```math
\arg\min_\theta\hat{R}_{\text{train}}(\theta)\neq\arg\min_\theta R(\theta)
```

Training loss reflects a finite sample. Population risk reflects expected performance on new observations. The best fit to a finite sample need not be the best population predictor.

---

## 6. Generalisation

Generalisation is the ability to perform well on unseen observations from the relevant target distribution.

### 6.1 Theoretical generalisation gap

```math
G(\theta)=R(\theta)-\hat{R}_{\text{train}}(\theta)
```

G is the difference between population and training risk. It can be positive or negative.

### 6.2 Validation risk and observed gap

For m validation observations, with features and labels denoted by the superscript val:

```math
\hat{R}_{\text{val}}(\theta)=\frac{1}{m}\sum_{i=1}^{m}\mathcal{L}(f_\theta(\mathbf{x}^{\text{val}}_i),y_i^{\text{val}})
```

```math
\boxed{\hat{G}(\theta)=\hat{R}_{\text{val}}(\theta)-\hat{R}_{\text{train}}(\theta)}
```

For accuracy (higher is better), reverse the subtraction:

```math
\hat{G}_{\text{acc}}=Accuracy_{\text{train}}-Accuracy_{\text{val}}
```

| Training accuracy | Validation accuracy | Gap | Possible interpretation |
| ---: | ---: | ---: | --- |
| 75% | 73% | 2 percentage points | Underfitting |
| 97% | 95% | 2 percentage points | Good generalisation |
| 100% | 82% | 18 percentage points | Overfitting |

These are illustrative results, not measured outcomes. Low training and validation loss together are more informative than a small gap alone. A negative gap can arise from sampling variation or an easier validation set. Repeated selection using the same validation data can bias the estimated performance. Preserve independent final evaluation data.

---

## 7. Regularized empirical risk minimization

### 7.1 General objective

```math
\boxed{\mathcal{J}(\theta)=\hat{R}_{\text{train}}(\theta)+\lambda\Omega(\theta)}
```

```math
\hat{\theta}_{\lambda}=\arg\min_\theta[\hat{R}_{\text{train}}(\theta)+\lambda\Omega(\theta)]
```

| Symbol | Meaning |
| --- | --- |
| J | Complete optimization objective |
| Training risk | Unpenalized mean prediction loss |
| Omega | Penalty measuring undesirable parameter configurations |
| lambda | Nonnegative regularisation strength |
| $`\hat{\theta}_{\lambda}`$ | Parameters learned at that strength |

For zero regularisation, the objective reduces to ERM:

```math
\lambda=0\implies\mathcal{J}(\theta)=\hat{R}_{\text{train}}(\theta)
```

For two strengths with $`\lambda_2>\lambda_1\geq0`$, assuming global minimizers exist, with the dataset, loss and penalty fixed:

```math
\Omega(\hat{\theta}_{\lambda_2})\leq\Omega(\hat{\theta}_{\lambda_1})
```

```math
\hat{R}_{\text{train}}(\hat{\theta}_{\lambda_2})\geq\hat{R}_{\text{train}}(\hat{\theta}_{\lambda_1})
```

Proof: each minimizer has an objective value no larger than that of the other candidate under its own strength. Adding the two inequalities yields the first relationship; substituting it into the inequality for the smaller strength yields the second. Validation and population loss need not be monotonic.

---

## 8. L2 regularisation

### 8.1 Euclidean norm and penalty

```math
\Vert\mathbf{w}\Vert_2=\sqrt{\sum_{j=1}^{d}w_j^2},\qquad
\Vert\mathbf{w}\Vert_2^2=\sum_{j=1}^{d}w_j^2
```

```math
\Omega_{L2}(\mathbf{w})=\frac{1}{2}\Vert\mathbf{w}\Vert_2^2
```

The factor of one-half simplifies differentiation.

### 8.2 L2-regularized logistic regression

Using the mean-loss convention and an unpenalized intercept:

```math
\boxed{\mathcal{J}(\mathbf{w},b)=-\frac{1}{n}\sum_{i=1}^{n}[y_i\log p_i+(1-y_i)\log(1-p_i)]+\frac{\lambda}{2}\sum_{j=1}^{d}w_j^2}
```

```math
\mathcal{J}(\mathbf{w},b)=\mathcal{L}_{\text{BCE}}(\mathbf{w},b)+\frac{\lambda}{2}\Vert\mathbf{w}\Vert_2^2
```

Increasing lambda raises the cost of large coefficients. The penalty grows quadratically with coefficient magnitude. The optimal overall norm cannot increase as lambda increases, but individual coefficients need not decrease monotonically. L2 does not generally force coefficients to exactly zero.

### 8.3 Numerical illustration

```math
\mathbf{w}_A=(10,8),\qquad\mathbf{w}_B=(2,1)
```

```math
\Vert\mathbf{w}_A\Vert_2^2=164,\qquad\Vert\mathbf{w}_B\Vert_2^2=5
```

Assume training losses of 0.05 and 0.20 respectively:

```math
\hat{R}_A=0.05,\qquad\hat{R}_B=0.20
```

```math
\mathcal{J}_A=0.05+82\lambda,\qquad\mathcal{J}_B=0.20+2.5\lambda
```

The critical strength at which the objectives are equal:

```math
\begin{aligned}
0.05+82\lambda&=0.20+2.5\lambda \\
79.5\lambda&=0.15 \\
\lambda^*&=\frac{0.15}{79.5}\approx0.001887
\end{aligned}
```

Below this strength Model A is preferred; at the critical value both tie; above it Model B is preferred. This compares two fixed candidate models, not the full optimization problem. A smaller objective does not establish better generalisation.

---

## 9. L1 and Elastic Net regularisation

### 9.1 L1 regularisation

```math
\Vert\mathbf{w}\Vert_1=\sum_{j=1}^{d}\lvert w_j\rvert
```

```math
\mathcal{J}(\theta)=\hat{R}_{\text{train}}(\theta)+\lambda\Vert\mathbf{w}\Vert_1
```

```math
\frac{d\lvert w_j\rvert}{dw_j}=\begin{cases}
1, & w_j>0 \\
-1, & w_j<0
\end{cases}
```

At zero the ordinary derivative does not exist; the subgradient is:

```math
\partial\lvert w_j\rvert\big\rvert_{w_j=0}=[-1,1]
```

L1 can yield exactly zero coefficients, encouraging sparse solutions.

### 9.2 Elastic Net

```math
\boxed{\mathcal{J}(\theta)=\hat{R}_{\text{train}}(\theta)+\lambda\left[\rho\Vert\mathbf{w}\Vert_1+\frac{1-\rho}{2}\Vert\mathbf{w}\Vert_2^2\right]}
```

Lambda controls overall penalty strength; rho controls the L1 fraction, with $`\rho\in[0,1]`$. At rho = 0, the penalty is L2; at rho = 1 it is L1; intermediate values combine both.

### 9.3 Comparison

| Property | L1 | L2 |
| --- | --- | --- |
| Penalty | Sum of absolute coefficients | Half the sum of squared coefficients |
| Growth | Linear | Quadratic |
| Exact zero coefficients | Possible | Generally uncommon |
| Sparsity | Encouraged | Not directly encouraged |
| Differentiability | Not at zero | Everywhere |
| Bayesian interpretation | Independent Laplace prior | Isotropic Gaussian prior |

---

## 10. Gradient-based optimization

### 10.1 Gradient descent

```math
\boxed{\theta^{(t+1)}=\theta^{(t)}-\eta\nabla_\theta\mathcal{J}(\theta^{(t)})}
```

The superscript t denotes iteration; eta is a positive learning rate; the gradient points toward increasing objective values. The update takes the opposite direction. A larger step size yields a larger update for a fixed gradient, but may destabilize optimization. For unregularized gradient descent, J equals the empirical risk.

### 10.2 Gradient of the L2 penalty

```math
\frac{\partial}{\partial w_j}\left(\frac{1}{2}\sum_{k=1}^{d}w_k^2\right)=w_j
```

```math
\frac{\partial}{\partial w_j}\left(\frac{\lambda}{2}\Vert\mathbf{w}\Vert_2^2\right)=\lambda w_j
```

```math
\nabla_{\mathbf{w}}\left(\frac{\lambda}{2}\Vert\mathbf{w}\Vert_2^2\right)=\lambda\mathbf{w}
```

### 10.3 Regularized logistic regression gradient

```math
\boxed{\nabla_{\mathbf{w}}\mathcal{J}=\frac{1}{n}X^T(\mathbf{p}-\mathbf{y})+\lambda\mathbf{w}}
```

```math
\frac{\partial\mathcal{J}}{\partial w_j}=\frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)x_{ij}+\lambda w_j
```

For the unpenalized intercept:

```math
\frac{\partial\mathcal{J}}{\partial b}=\frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)
```

At a differentiable optimum the gradient vanishes:

```math
\frac{1}{n}X^T(\mathbf{p}-\mathbf{y})=-\lambda\mathbf{w},\qquad\sum_{i=1}^{n}(p_i-y_i)=0
```

The first equation balances the prediction gradient against the penalty gradient. The second implies that the mean predicted training probability equals the observed positive proportion when the intercept is unpenalized.

### 10.4 Weight decay interpretation

```math
\begin{aligned}
\mathbf{w}^{(t+1)}&=\mathbf{w}^{(t)}-\eta[\nabla_{\mathbf{w}}\hat{R}_{\text{train}}+\lambda\mathbf{w}^{(t)}] \\
&=(1-\eta\lambda)\mathbf{w}^{(t)}-\eta\nabla_{\mathbf{w}}\hat{R}_{\text{train}}
\end{aligned}
```

When $`0<\eta\lambda<1`$, the factor $`1-\eta\lambda`$ is between zero and one. The shrinkage component alone moves weights toward zero without changing their sign. The data gradient may counteract that shrinkage. All gradients in the update are evaluated at the current parameters.

This is the ordinary gradient descent update; the project's L-BFGS optimizer does not use this literal rule.

### 10.5 Convexity of logistic regression

Define W as the n by n diagonal matrix with entries equal to sigmoid derivatives:

```math
W=\mathrm{diag}(p_1(1-p_1),\ldots,p_n(1-p_n))
```

The coefficient Hessian, holding the intercept fixed, is:

```math
\boxed{H=\frac{1}{n}X^TWX+\lambda I_d}
```

H is the d by d second-derivative matrix; I is the identity matrix; W weights each observation by its probability curvature.

```math
p_i(1-p_i)\geq0\implies X^TWX\succeq0
```

```math
\lambda>0\implies H\succ0
```

The objective is strictly convex in the coefficients for a fixed intercept and positive L2 penalty. The complete objective is jointly convex in coefficients and intercept. With finite parameters and both classes present, positive L2 regularisation also gives a unique finite optimum. Convexity helps make repeated retraining more tractable for valuation.

---

## 11. Feature standardization

### 11.1 Feature mean, variance and standard deviation

For feature j, compute the following using only the n training observations:

```math
\mu_j=\frac{1}{n}\sum_{i=1}^{n}x_{ij}
```

```math
s_j^2=\frac{1}{n}\sum_{i=1}^{n}(x_{ij}-\mu_j)^2,\qquad s_j=\sqrt{s_j^2}
```

Mu is the training mean, s squared is the variance using the population variance convention (denominator n), and s is the standard deviation. This matches StandardScaler's variance convention.

### 11.2 Standardized feature

```math
\boxed{x'_{ij}=\frac{x_{ij}-\mu_j}{s_j}}
```

For a nonconstant training feature:

```math
Mean(x'_j)=0,\qquad Var(x'_j)=1
```

For a constant feature, use the scaler's actual scaling factor of 1 instead of dividing by zero; its centered training values remain zero. All preprocessing statistics must be learned using the training dataset only. Validation and test features must be transformed with those same statistics.

### 11.3 Relationship between feature scale and regularisation

Let c be a nonzero rescaling constant. To preserve the original linear contribution:

```math
x'_j=cx_j,\qquad w'_jx'_j=w_jx_j
```

```math
w'_j=\frac{w_j}{c},\qquad (w'_j)^2=\frac{w_j^2}{c^2}
```

Rescaling features can alter their penalty without changing their predictive contribution. Standardization makes penalties more comparable across features.

### 11.4 Coefficients in the original feature space

If the model is trained on standardized features, its score is:

```math
\begin{aligned}
z&=\sum_{j=1}^{d}w_j\frac{x_j-\mu_j}{s_j}+b \\
&=\sum_{j=1}^{d}\frac{w_j}{s_j}x_j+b-\sum_{j=1}^{d}\frac{w_j\mu_j}{s_j}
\end{aligned}
```

The equivalent raw-feature coefficients and intercept are:

```math
w_j^{\text{original}}=\frac{w_j}{s_j},\qquad b^{\text{original}}=b-\sum_{j=1}^{d}\frac{w_j\mu_j}{s_j}
```

Here w and b refer to the trained standardized-feature model; use the scaler's actual positive scaling factor for s, including constant features. This transformation is useful when comparing models fitted with different preprocessing statistics.

---

## 12. Bias-variance trade-off

### 12.1 Expected prediction

Let D denote a randomly drawn training dataset, and let the fitted prediction at a fixed input x be $`\hat{f}_D(x)`$. The expectation is over training datasets and any randomness in the learning procedure:

```math
\bar{f}(x)=\mathbb{E}_D[\hat{f}_D(x)]
```

### 12.2 Bias

```math
f^*(x)=\mathbb{E}[Y\mid X=x]
```

```math
\boxed{Bias(\hat{f}(x))=\mathbb{E}_D[\hat{f}_D(x)]-f^*(x)}
```

The target conditional mean is f-star; bias measures the systematic deviation of the average prediction from that target.

### 12.3 Variance

```math
\boxed{Var(\hat{f}(x))=\mathbb{E}_D[(\hat{f}_D(x)-\bar{f}(x))^2]}
```

Variance measures sensitivity of predictions to changes in the training sample and, if included in the expectation, randomness of training.

### 12.4 Bias-variance decomposition

For squared-error loss, at a fixed x, assuming the test response is independent of the training procedure conditional on x:

```math
\boxed{\mathbb{E}_{D,Y\mid x}[(Y-\hat{f}_D(x))^2]=Bias(\hat{f}(x))^2+Var(\hat{f}(x))+Var(Y\mid X=x)}
```

| Component | Interpretation |
| --- | --- |
| Squared bias | Systematic prediction error |
| Variance | Sensitivity to training randomness |
| Conditional response variance | Irreducible uncertainty |

For a binary response with true conditional probability p-star:

```math
p^*(x)=P(Y=1\mid X=x),\qquad Var(Y\mid X=x)=p^*(x)(1-p^*(x))
```

The additive decomposition applies to squared error, including the binary Brier loss; it does not apply unchanged to binary cross-entropy or classification error.

### 12.5 Effect of regularisation

For a fixed dataset and global minimizers, increasing L2 penalty strength cannot increase the coefficient norm:

```math
\lambda_2>\lambda_1\geq0\implies\Vert\hat{\mathbf{w}}_{\lambda_2}\Vert_2\leq\Vert\hat{\mathbf{w}}_{\lambda_1}\Vert_2
```

Stronger regularisation often increases bias and reduces variance. Generalisation improves only if the overall expected prediction loss decreases. These are typical tendencies, not universal pointwise guarantees.

### 12.6 Extreme regularisation

Assuming the training sample contains both classes and the intercept is unpenalized:

```math
\lambda\to+\infty\implies\hat{\mathbf{w}}_\lambda\to\mathbf{0}
```

The empirical positive-class fraction is:

```math
\bar{y}=\frac{1}{n}\sum_{i=1}^{n}y_i
```

```math
\hat{b}_\lambda\to\log\left(\frac{\bar{y}}{1-\bar{y}}\right)
```

```math
p_\lambda(x)=\sigma(\hat{\mathbf{w}}_\lambda^Tx+\hat{b}_\lambda)\to\bar{y}
```

The prediction becomes independent of the features, illustrating underfitting due to excessive regularisation.

---

## 13. Bayesian interpretation of regularisation

### 13.1 Bayes' theorem

For continuous model parameters, use densities:

```math
\boxed{p(\theta\mid D)=\frac{p(D\mid\theta)p(\theta)}{p(D)}}
```

| Symbol | Definition |
| --- | --- |
| $`p(\theta\mid D)`$ | Posterior density |
| $`p(D\mid\theta)`$ | Likelihood |
| $`p(\theta)`$ | Prior density |
| $`p(D)`$ | Marginal likelihood or evidence |
| theta | Unknown model parameters |
| D | Observed dataset |

The marginal likelihood for a proper prior is:

```math
p(D)=\int p(D\mid\theta)p(\theta)\,d\theta
```

For logistic regression the input features are conditioned on; this conditioning is omitted here for notational simplicity.

### 13.2 Maximum likelihood estimation

```math
\hat{\theta}_{\text{MLE}}=\arg\max_\theta p(D\mid\theta)=\arg\min_\theta[-\log p(D\mid\theta)]
```

MLE uses the likelihood without introducing a prior penalty.

### 13.3 Maximum a posteriori estimation

```math
\begin{aligned}
\hat{\theta}_{\text{MAP}}&=\arg\max_\theta p(\theta\mid D) \\
&=\arg\max_\theta p(D\mid\theta)p(\theta) \\
&=\arg\max_\theta[\log p(D\mid\theta)+\log p(\theta)]
\end{aligned}
```

The evidence is constant with respect to theta. Negating the objective gives:

```math
\boxed{\hat{\theta}_{\text{MAP}}=\arg\min_\theta[-\log p(D\mid\theta)-\log p(\theta)]}
```

The negative log-prior acts as a regularisation penalty.

### 13.4 Gaussian prior and L2 regularisation

Assume an isotropic Gaussian prior on the coefficients:

```math
\mathbf{w}\sim\mathcal{N}(\mathbf{0},\tau^2I_d)
```

| Symbol | Meaning |
| --- | --- |
| Zero vector | Prior mean of coefficients |
| $`\tau^2`$ | Prior variance of each coefficient, strictly positive |
| tau | Prior standard deviation |
| $`I_d`$ | d by d identity matrix |
| $`\tau^{-2}`$ | Prior precision (inverse variance) |

```math
p(\mathbf{w})=\frac{1}{(2\pi\tau^2)^{d/2}}\exp\left(-\frac{\Vert\mathbf{w}\Vert_2^2}{2\tau^2}\right)
```

```math
\log p(\mathbf{w})=-\frac{d}{2}\log(2\pi\tau^2)-\frac{\Vert\mathbf{w}\Vert_2^2}{2\tau^2}
```

For fixed prior variance, discarding terms independent of the coefficients:

```math
-\log p(\mathbf{w})=\frac{1}{2\tau^2}\Vert\mathbf{w}\Vert_2^2+\text{constant}
```

Using a flat prior on the intercept for the MAP objective:

```math
\boxed{(\hat{\mathbf{w}},\hat{b})_{\text{MAP}}=\arg\min_{\mathbf{w},b}\left[-\log p(D\mid\mathbf{w},b)+\frac{1}{2\tau^2}\Vert\mathbf{w}\Vert_2^2\right]}
```

An improper flat prior is a convenient optimization convention; full Bayesian inference requires a proper posterior (and a proper prior for ordinary marginal likelihood calculations).

### 13.5 Regularisation strength and prior precision

Summed negative log-likelihood convention:

```math
\mathcal{J}_{\text{sum}}=-\log p(D\mid\mathbf{w},b)+\frac{\lambda_{\text{sum}}}{2}\Vert\mathbf{w}\Vert_2^2
```

```math
\boxed{\lambda_{\text{sum}}=\frac{1}{\tau^2}}
```

Mean negative log-likelihood convention:

```math
\mathcal{J}_{\text{mean}}=-\frac{1}{n}\log p(D\mid\mathbf{w},b)+\frac{\lambda_{\text{mean}}}{2}\Vert\mathbf{w}\Vert_2^2
```

```math
\boxed{\lambda_{\text{mean}}=\frac{1}{n\tau^2}}
```

```math
\lambda_{\text{sum}}=n\lambda_{\text{mean}}
```

Relationships:

```math
\begin{aligned}
\tau^2\uparrow&\implies\lambda_{\text{sum}}\downarrow \\
\tau^2\downarrow&\implies\lambda_{\text{sum}}\uparrow \\
n\uparrow&\implies\lambda_{\text{mean}}\downarrow\quad\text{(fixed prior variance)}
\end{aligned}
```

A narrower prior favors coefficients closer to zero. A fixed prior becomes relatively less influential in the mean-loss objective as the sample size grows. Always distinguish summed and averaged objectives.

### 13.6 Laplace prior and L1 regularisation

Assume independent Laplace priors, each with positive scale a:

```math
w_j\sim\mathrm{Laplace}(0,a),\qquad p(w_j)=\frac{1}{2a}\exp\left(-\frac{\lvert w_j\rvert}{a}\right)
```

```math
p(\mathbf{w})=\prod_{j=1}^{d}p(w_j)
```

```math
-\log p(\mathbf{w})=\frac{1}{a}\sum_{j=1}^{d}\lvert w_j\rvert+\text{constant}
```

For the MAP calculation (intercept omitted for simplicity):

```math
\hat{\mathbf{w}}_{\text{MAP}}=\arg\min_{\mathbf{w}}\left[-\log p(D\mid\mathbf{w})+\frac{1}{a}\Vert\mathbf{w}\Vert_1\right]
```

```math
\lambda_{\text{sum}}=\frac{1}{a},\qquad\lambda_{\text{mean}}=\frac{1}{na}
```

A smaller prior scale produces stronger L1 regularisation. This connects the Laplace prior to sparse MAP solutions.

### 13.7 MAP versus full Bayesian inference

MAP produces a single posterior mode:

```math
\hat{\theta}_{\text{MAP}}=\arg\max_\theta p(\theta\mid D)
```

Full Bayesian inference retains the posterior distribution and integrates over parameter uncertainty for prediction:

```math
\boxed{p(y_*\mid x_*,D)=\int p(y_*\mid x_*,\theta)p(\theta\mid D)\,d\theta}
```

Here x-star is an unseen input, y-star is its unknown response, and theta ranges over parameter configurations. The posterior predictive integral for Bayesian logistic regression generally lacks a simple closed-form solution. This motivates Monte Carlo methods, MCMC, variational inference and Laplace approximation.

---

## 14. Evaluation metrics

### 14.1 Confusion matrix notation

Digit 8 is the positive class; digit 3 is the negative class.

| Symbol | Meaning |
| --- | --- |
| TP | True positives: predicted and actual positive |
| TN | True negatives: predicted and actual negative |
| FP | False positives: predicted positive, actual negative |
| FN | False negatives: predicted negative, actual positive |
| m | Number of evaluation observations |
| $`\mathbb{1}`$ | Indicator function, equal to one when a condition holds and zero otherwise |

### 14.2 Accuracy

```math
\boxed{Accuracy=\frac{TP+TN}{TP+TN+FP+FN}=\frac{1}{m}\sum_{i=1}^{m}\mathbb{1}(\hat{y}_i=y_i)}
```

```math
0\leq Accuracy\leq1
```

For 72 validation observations, one changed correct/incorrect prediction changes accuracy by:

```math
\Delta Accuracy=\frac{1}{72}\approx0.01389
```

This is approximately 1.39 percentage points, so accuracy may miss subtle changes in predicted probabilities.

### 14.3 Precision

```math
\boxed{Precision=\frac{TP}{TP+FP}}
```

Fraction of predicted positives that are actually positive.

### 14.4 Recall

```math
\boxed{Recall=\frac{TP}{TP+FN}}
```

Fraction of actual positives correctly identified.

### 14.5 F1-score

```math
\boxed{F_1=2\frac{Precision\cdot Recall}{Precision+Recall}=\frac{2TP}{2TP+FP+FN}}
```

F1 is the harmonic mean of precision and recall where defined. Document how zero denominators are handled. Binary F1 evaluates the positive class; macro-F1 averages class-specific F1 scores with equal weights.

### 14.6 Log loss

```math
\boxed{LogLoss=-\frac{1}{m}\sum_{i=1}^{m}[y_i\log p_i+(1-y_i)\log(1-p_i)]}
```

This is BCE evaluated on a specified dataset. Lower values are better. For a true positive label, compare two predicted positive probabilities:

```math
p_A=0.51,\qquad p_B=0.99
```

```math
\mathcal{L}_A=-\log(0.51)\approx0.6733,\qquad\mathcal{L}_B=-\log(0.99)\approx0.0101
```

Both predictions are correct at threshold 0.5, but log loss distinguishes their confidence. This makes negative validation log loss a useful candidate utility for valuation.

---

## 15. Relationship to implementation

### 15.1 Regularisation hyperparameters

The theoretical lambda is the coefficient of the penalty in a specified objective. The warning from the installed scikit-learn version reports the following API relationship:

```math
\alpha=\frac{1}{C}
```

| Parameter | Definition |
| --- | --- |
| `alpha` | Direct regularisation strength in the reported API |
| `C` | Previous inverse regularisation strength |
| `l1_ratio` | Relative L1 contribution, corresponding to rho |
| `solver` | Numerical optimization algorithm |
| `max_iter` | Maximum permitted optimization iterations |

```math
C\uparrow\implies\alpha\downarrow\implies\text{weaker regularisation}
```

Baseline configuration (as specified for the project):

- `alpha=1.0` (equivalent to the previous `C=1.0` according to the warning).
- `l1_ratio=0.0` (L2).
- `solver="lbfgs"`.
- `max_iter=1000`.
- Preprocessing: StandardScaler fitted on training data only.

### 15.2 Important normalisation caveat

Do not automatically identify the API parameter alpha with the mean-loss regularisation coefficient:

```math
\alpha\text{ need not equal }\lambda_{\text{mean}}
```

The exact correspondence depends on the library version, normalisation of the training loss, sample weighting and solver conventions. Verify the implemented objective and record the installed library version before interpreting changes in subset size. The handbook does not independently establish the installed version's exact normalisation.

---

## 16. Mathematical foundations of data valuation

### 16.1 Training subsets

In this section only, z denotes an indexed training observation, not a logistic regression score. Treat observations as distinct indexed records even if their feature vectors and labels coincide.

```math
D=\{z_1,\ldots,z_n\},\qquad z_i=(\mathbf{x}_i,y_i),\qquad S\subseteq D
```

Let A denote the learning procedure and f-sub-S the model trained on subset S:

```math
f_S=A(S)
```

A includes preprocessing, model architecture, optimization, regularisation and any specified handling of training randomness.

### 16.2 Utility function

```math
V:2^D\to\mathbb{R}
```

Here the power set contains every subset of D, and V(S) measures the value of training on S under a fixed evaluation protocol.

```math
V_{\text{acc}}(S)=Accuracy_{\text{val}}(f_S)
```

```math
V_{\text{loss}}(S)=-LogLoss_{\text{val}}(f_S)
```

The negative sign makes higher utility correspond to better performance. Define utility even for empty and single-class subsets, for which ordinary binary logistic regression may not fit. A constant-probability fallback is one option, but its rule and probability smoothing must be documented.

### 16.3 Marginal contribution

For an observation not in S:

```math
\boxed{\Delta_i(S)=V(S\cup\{z_i\})-V(S)}
```

| Symbol | Meaning |
| --- | --- |
| S | Existing training subset |
| $`z_i`$ | Candidate training observation |
| $`V(S)`$ | Utility before addition |
| $`V(S\cup\{z_i\})`$ | Utility after addition |
| $`\Delta_i(S)`$ | Marginal contribution of observation i in context S |

Positive contribution increases utility; negative contribution decreases it; zero means no measured difference. The contribution depends on which other observations are present. It does not by itself prove that the observation is mislabeled.

### 16.4 Exact Data Shapley value

```math
\boxed{\phi_i=\sum_{S\subseteq D\setminus\{z_i\}}\frac{\lvert S\rvert!(n-\lvert S\rvert-1)!}{n!}[V(S\cup\{z_i\})-V(S)]}
```

| Symbol | Meaning |
| --- | --- |
| $`\phi_i`$ | Shapley value of observation i |
| n | Total number of training observations |
| S | Subset excluding observation i |
| $`\lvert S\rvert`$ | Number of observations in S |
| ! | Factorial |
| V | Fixed utility function |

Equivalent permutation representation:

```math
\boxed{\phi_i=\mathbb{E}_\pi[V(P_i^\pi\cup\{z_i\})-V(P_i^\pi)]}
```

Here pi is a uniformly sampled permutation of the indexed observations, and P is the set of observations preceding i in that permutation. The value averages marginal contributions across contexts. There are 2 to the power n minus 1 subsets excluding a fixed observation; caching utility values for all points may still require up to 2 to the power n distinct subset evaluations in general. Special utility functions can allow more efficient exact computation.

### 16.5 Relationship between regularisation and data value

Make the regularisation convention explicit in the learning procedure:

```math
f_{S,\lambda}=A_\lambda(S)
```

```math
V_\lambda(S)=-LogLoss_{\text{val}}(f_{S,\lambda})
```

```math
\Delta_{i,\lambda}(S)=V_\lambda(S\cup\{z_i\})-V_\lambda(S)
```

```math
\phi_i=\phi_i(\lambda)
```

Changing regularisation can change Shapley values even with the same dataset and evaluation metric:

```math
\phi_i(\lambda_1)\neq\phi_i(\lambda_2)\quad\text{is possible}
```

Data value depends on the learning algorithm, preprocessing, regularisation, available training observations, utility metric and evaluation set. Strong regularisation may reduce sensitivity to corrupted observations, but this is an empirical hypothesis rather than a universal guarantee.

### 16.6 Effect of training subset size

For a nonempty training subset S, consider the mean-loss objective:

```math
\mathcal{J}_S(\theta)=\frac{1}{\lvert S\rvert}\sum_{z_i\in S}\mathcal{L}_i(\theta)+\frac{\lambda_{\text{mean}}}{2}\Vert\mathbf{w}\Vert_2^2
```

Holding the mean-loss penalty coefficient fixed maintains a fixed explicit relative coefficient on the penalty.

Alternatively, start with summed loss:

```math
\mathcal{J}_S(\theta)=\sum_{z_i\in S}\mathcal{L}_i(\theta)+\frac{\lambda_{\text{sum}}}{2}\Vert\mathbf{w}\Vert_2^2
```

Divide by the subset cardinality without changing the minimizer:

```math
\mathcal{J}'_S(\theta)=\frac{1}{\lvert S\rvert}\sum_{z_i\in S}\mathcal{L}_i(\theta)+\frac{\lambda_{\text{sum}}}{2\lvert S\rvert}\Vert\mathbf{w}\Vert_2^2
```

```math
\boxed{\lambda_{\text{mean}}(S)=\frac{\lambda_{\text{sum}}}{\lvert S\rvert}}
```

Holding a summed-loss penalty fixed increases its effective mean-loss coefficient as the subset gets smaller. The two conventions define different learning procedures unless appropriately adjusted. This matters when comparing leave-one-out, Shapley and other subset-based methods.

---

## 17. Quick mathematical relationship reference

| Relationship | Consequence |
| --- | --- |
| $`z\uparrow`$ | Predicted probability increases |
| $`z=0`$ | Probability equals 0.5 |
| $`w_j\uparrow`$ | Signed log-odds effect per unit of feature j increases |
| $`\lvert w_j\rvert\uparrow`$ | Log-odds sensitivity to feature j increases |
| $`p_{\text{true}}\uparrow`$ | Cross-entropy decreases |
| $`p_{\text{true}}\to0`$ | Cross-entropy approaches infinity |
| $`\lambda\uparrow`$ | Optimal L2 coefficient norm cannot increase, under fixed conditions |
| $`\lambda\uparrow`$ | Unpenalized training loss at the global optimum cannot decrease |
| $`\lambda\to0`$ | Objective approaches ERM |
| $`\lambda\to\infty`$ | Penalized coefficients approach zero under the stated conditions |
| $`\eta\uparrow`$ | Larger gradient descent update for a fixed gradient |
| $`\tau^2\uparrow`$ | Gaussian prior precision decreases |
| $`\tau^2\downarrow`$ | Gaussian prior precision increases |
| $`C\uparrow`$ | Regularisation weakens under inverse-strength convention |
| $`\alpha\uparrow`$ | Regularisation strengthens under direct-strength convention |
| $`\lvert S\rvert\downarrow`$ | Mean-loss penalty coefficient increases for a fixed summed-loss penalty |
| $`\Delta_i(S)>0`$ | Observation improves the specified utility in context S |
| $`\Delta_i(S)<0`$ | Observation reduces the specified utility in context S |
| Lambda changes | Data Shapley values may change |
| Utility changes | Data Shapley values may change |

---

## 18. Core equations at a glance

**Logistic regression, sigmoid and log-odds**

```math
p=\sigma(\mathbf{w}^T\mathbf{x}+b),\qquad\sigma(z)=\frac{1}{1+e^{-z}},\qquad z=\log\left(\frac{p}{1-p}\right)
```

**Binary cross-entropy**

```math
\mathcal{L}_{\text{BCE}}=-\frac{1}{n}\sum_{i=1}^{n}[y_i\log p_i+(1-y_i)\log(1-p_i)]
```

**Population and empirical risk**

```math
R(\theta)=\mathbb{E}_{(X,Y)\sim P_{\text{data}}}[\mathcal{L}(f_\theta(X),Y)]
```

```math
\hat{R}_{\text{train}}(\theta)=\frac{1}{n}\sum_{i=1}^{n}\mathcal{L}(f_\theta(\mathbf{x}_i),y_i)
```

**Observed generalisation gap**

```math
\hat{G}=\hat{R}_{\text{val}}-\hat{R}_{\text{train}}
```

**L2-regularized objective and gradient**

```math
\mathcal{J}=\mathcal{L}_{\text{BCE}}+\frac{\lambda}{2}\Vert\mathbf{w}\Vert_2^2
```

```math
\nabla_{\mathbf{w}}\mathcal{J}=\frac{1}{n}X^T(\mathbf{p}-\mathbf{y})+\lambda\mathbf{w}
```

**Gradient descent update**

```math
\mathbf{w}^{(t+1)}=(1-\eta\lambda)\mathbf{w}^{(t)}-\eta\nabla_{\mathbf{w}}\hat{R}_{\text{train}}
```

**Bayes' theorem and MAP**

```math
p(\theta\mid D)=\frac{p(D\mid\theta)p(\theta)}{p(D)}
```

```math
\hat{\theta}_{\text{MAP}}=\arg\min_\theta[-\log p(D\mid\theta)-\log p(\theta)]
```

**Gaussian prior and L2**

```math
\mathbf{w}\sim\mathcal{N}(\mathbf{0},\tau^2I_d),\qquad\lambda_{\text{sum}}=\frac{1}{\tau^2},\qquad\lambda_{\text{mean}}=\frac{1}{n\tau^2}
```

**Marginal contribution and Data Shapley**

```math
\Delta_i(S)=V(S\cup\{z_i\})-V(S)
```

```math
\phi_i=\mathbb{E}_\pi[\Delta_i(P_i^\pi)]
```

---

## 19. Research principles

1. Minimizing empirical risk does not necessarily minimize population risk.
2. Regularisation modifies the learning objective rather than directly minimizing generalisation error.
3. Strong regularisation may reduce sensitivity to training observations but can cause underfitting.
4. Generalisation must be evaluated on observations not used to fit the model.
5. Preprocessing is part of the learning procedure.
6. Accuracy and log loss measure different aspects of predictive performance.
7. Document objective normalisation and the software version used.
8. Data valuation depends on the learning procedure and utility function.
9. Distinguish theoretical expectations, empirical findings and untested hypotheses.
10. Give every experimental variable a precise mathematical or operational definition.

---

## 20. References for further study

- [An Introduction to Statistical Learning](https://www.statlearning.com/): statistical learning, logistic regression, regularization and model assessment.
- The Elements of Statistical Learning: linear classification, model assessment and selection.
- Pattern Recognition and Machine Learning: probabilistic classification, Bayesian inference and regularization.
- [Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/): probability, generalized linear models, optimization and Bayesian decision theory.
- [Boyd and Vandenberghe, Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/): convex functions, gradients, Hessians and unconstrained optimization.
- [Stanford CS229](https://cs229.stanford.edu/): logistic regression, generalized linear models and learning theory.
- [Ghorbani and Zou, Data Shapley: Equitable Valuation of Data for Machine Learning (2019)](https://proceedings.mlr.press/v97/ghorbani19c.html): utility functions, marginal contributions and Shapley-based data valuation.
- [GitHub Docs: Writing mathematical expressions](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions): Markdown rendering conventions used in this handbook.
