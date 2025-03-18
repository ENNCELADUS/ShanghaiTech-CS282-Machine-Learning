## Lecture 3: Linear Models - Regression

### Linear Regression
- **Definition**: A supervised learning approach that models the relationship between a dependent variable and one or more independent variables using a linear function.
- **Representation**: $h(x; \theta) = \theta_0 + \theta_1x$ (for single variable) or $h(x; \theta) = \theta_0 + \theta_1x_1 + \theta_2x_2 + ... + \theta_nx_n$ (for multiple variables)
- **Hypothesis class**: $\mathcal{H} = \{\theta_0 + \theta_1x \mid \theta_0, \theta_1 \in \mathbb{R}\}$
- **Goal**: Find parameters $\theta$ that minimize the error between predictions and actual values

### Loss Functions
- **Mean Squared Error (MSE)**:
  - $J(\theta) = \frac{1}{2m} \sum_{i=1}^{m}(h(x_i; \theta) - y_i)^2$
  - Quadratic function of parameters
  - Sensitive to outliers
  - Corresponds to maximum likelihood estimation under Gaussian noise assumption
- **Mean Absolute Error (MAE)**:
  - Uses absolute differences: $\frac{1}{m} \sum_{i=1}^{m}|h(x_i; \theta) - y_i|$
  - More robust to outliers than MSE
  - Corresponds to maximum likelihood estimation under Laplace noise assumption

### Optimization Methods
- **Gradient Descent**:
  - Iterative optimization algorithm to minimize the cost function
  - Updates parameters: $\theta_j := \theta_j - \alpha \frac{\partial}{\partial\theta_j} J(\theta)$
  - Learning rate $\alpha$ controls step size
  - Requires multiple iterations to converge

- **Normal Equation**:
  - Analytical solution to linear regression: $\theta = (X^T X)^{-1} X^T y$
  - No need for iterations or learning rate
  - Computationally expensive for large datasets (O($n^3$) complexity)
  - No guarantee of invertibility of $X^T X$

### Maximum Likelihood Estimation (MLE)
- **Principle**: Choose parameters that maximize the likelihood of observing the training data
- **For regression**: Under assumption of Gaussian noise, MLE is equivalent to minimizing MSE
- **Procedure**:
  1. Define likelihood function $P(y|X; \theta)$
  2. Take logarithm for easier computation
  3. Maximize log-likelihood (or minimize negative log-likelihood)

### Effects of Different Loss Functions
- **MSE**: Penalizes larger errors more heavily (squared term)
- **MAE**: Equal penalty for all error magnitudes (linear term)
- **Choice of loss function**: Depends on the problem context and noise distribution assumptions
