# Lecture 8: Overfitting, Regularization, Validation

## 1. Overfitting

### What is Overfitting?

Overfitting occurs when a model fits the training data more than is warranted, capturing noise rather than the underlying pattern. It's essentially fitting the data too well, resulting in poor generalization to unseen data.

### When Does Overfitting Happen?

- **High dimensionality**: Too many features relative to sample size
- **Model complexity**: Too many parameters or overly flexible models
- **Noise**: Excessive noise in the training data
- **Limited data**: Insufficient training examples

### Human Overfitting Analogy

- Humans are natural "overfitting machines" who excel at finding coincidences
- Example: Superstition (like paraskevidekatriaphobia - fear of Friday the 13th) can be viewed as overfitting random occurrences

### Case Study: Polynomial Regression

- **2nd order polynomial** ($\mathcal{H}_2$): Simple model with limited flexibility
- **10th order polynomial** ($\mathcal{H}_{10}$): Complex model with high flexibility

When is $\mathcal{H}_2$ better than $\mathcal{H}_{10}$?
- When training data is limited
- When there's significant noise in the data
- When the true underlying function is simple

### Overfitting Measure

We can quantify overfitting as:
$\text{Overfitting} = E_{out}(g) - E_{in}(g)$

This measures the gap between training and testing performance.

### High-Dimensional Classification Example

In high-dimensional spaces, classifiers can more easily separate points, leading to:
- Perfect classification on training data
- Poor generalization to test data

As dimensionality increases relative to sample size, overfitting becomes more likely.

## 2. Regularization

### Overcoming Overfitting

There are several approaches to combat overfitting:
1. **Get more data**: Often impractical
2. **Feature selection**: Reduce dimensionality
3. **Regularization**: Constrain model complexity
4. **Cross-validation**: Choose optimal complexity

### $\ell_2$ Regularization (Ridge Regression)

#### Basic Concept
Ridge regression adds a penalty on the squared magnitude of coefficients:

$\min_w \sum_{i=1}^m (y_i - w^T x_i)^2 + \lambda \|w\|_2^2$

Alternative formulation (constrained version):
$\min_w \sum_{i=1}^m (y_i - w^T x_i)^2 \quad \text{subject to} \quad \|w\|_2^2 \leq t$

#### Properties of $\ell_2$ Regularization
- **Shrinks coefficients**: All coefficients are reduced in magnitude
- **No sparsity**: Rarely sets coefficients exactly to zero
- **Stable solution**: Works well with correlated features
- **Analytical solution**: $w = (X^TX + \lambda I)^{-1}X^Ty$

#### Ridge Regression Path
The coefficient path (how coefficients change with $\lambda$) is smooth:
- As $\lambda \rightarrow 0$: Approaches ordinary least squares
- As $\lambda \rightarrow \infty$: All coefficients approach zero

#### Why "Ridge"?
The term comes from adding a "ridge" to the diagonal of $X^TX$, which helps with:
- Ill-posed problems (singular $X^TX$)
- Ill-conditioned problems (nearly singular $X^TX$)

### $\ell_1$ Regularization (LASSO)

#### Basic Concept
LASSO (Least Absolute Shrinkage and Selection Operator) adds a penalty on the absolute value of coefficients:

$\min_w \sum_{i=1}^m (y_i - w^T x_i)^2 + \lambda \|w\|_1$

Alternative formulation:
$\min_w \sum_{i=1}^m (y_i - w^T x_i)^2 \quad \text{subject to} \quad \|w\|_1 \leq t$

#### Properties of $\ell_1$ Regularization
- **Feature selection**: Automatically sets some coefficients to exactly zero
- **Sparse solutions**: Results in models with fewer active variables
- **Variable selection**: Can identify the most important variables
- **No analytical solution**: Requires optimization algorithms

#### Sparsity and Exact Zeros
$\ell_1$ regularization produces exact zeros because:
- The $\ell_1$ constraint has corners at the axes
- The optimal solution often occurs at these corners
- At corners, some coefficients are exactly zero

#### LASSO Algorithms
Several algorithms exist for solving LASSO:
- **ISTA** (Iterative Soft-Thresholding Algorithm)
- **Coordinate Descent**
- **Gradient Projection Method**

#### Soft Thresholding vs. Hard Thresholding
- **Soft thresholding**: $S_\lambda(w) = \text{sign}(w) \cdot \max(|w| - \lambda, 0)$
- **Hard thresholding**: $H_\lambda(w) = w \cdot \mathbf{1}_{|w| > \lambda}$

LASSO uses soft thresholding, which shrinks values above threshold and zeroes values below.

### Group Regularization

#### Basic Concept
Group LASSO extends regularization to groups of related features:

$\min_w \sum_{i=1}^m (y_i - w^T x_i)^2 + \lambda \sum_{g=1}^G \|w_g\|_2$

#### Properties
- **Group selection**: Selects or eliminates entire groups of variables together
- **Structural information**: Leverages known structure in the features
- **Useful for**: Categorical variables, multi-task learning, etc.

### Maximum A Posteriori (MAP) Interpretation

Regularization can be viewed from a Bayesian perspective:
- $\ell_2$ regularization corresponds to a Gaussian prior on parameters
- $\ell_1$ regularization corresponds to a Laplace prior on parameters

$\hat{\theta} = \arg\max_\theta p(\theta|y) \propto p(y|\theta)p(\theta)$

This shows how regularization relates to prior beliefs about parameter distributions.

### Comparison of Regularizers

Different regularizers have different geometry:
- $\ell_2$: Circular/spherical constraints (smooth)
- $\ell_1$: Diamond-shaped constraints (corners)
- $\ell_0$: Directly counts non-zero coefficients (not convex)
- Elastic net: Combines $\ell_1$ and $\ell_2$ properties

The choice of regularizer depends on the problem context and desired properties:
- Need sparsity? Consider $\ell_1$
- Dealing with correlated features? Consider $\ell_2$ or elastic net
- Need group selection? Consider group LASSO