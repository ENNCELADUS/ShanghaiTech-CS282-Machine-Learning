# %% [markdown]
# ## Imports and Helper Functions

# %%
import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import inv

def generatedata(rad, thk, sep, n, x1=0, y1=0):
    """
    Generate the dataset as described on page 109 of the textbook.
    Parameters:
    - rad: radius of the semicircles
    - thk: thickness of the semicircle rings
    - sep: separation between upper and lower semicircles
    - n: total number of data points
    - x1, y1: center of the upper semicircle
    """
    # Center of the upper semicircle
    X1 = x1
    Y1 = y1

    # Center of the lower semicircle
    X2 = X1 + rad + thk / 2.0
    Y2 = Y1 - sep

    # Generate angles theta
    Theta = np.random.uniform(0, 2*np.pi, n)
    # Generate distances r
    R = np.random.uniform(rad, rad+thk, n)

    # Generate labels based on Theta: Theta < pi is upper semicircle (label +1), Theta >= pi is lower semicircle (label -1)
    y = 2 * (Theta < np.pi) - 1

    # Generate point set X, first by determining the center based on the label y
    X = np.zeros((n, 2))
    X[y > 0] = np.array([X1, Y1])
    X[y < 0] = np.array([X2, Y2])

    # Then generate coordinates using parametric equations
    X[:, 0] += np.cos(Theta) * R
    X[:, 1] += np.sin(Theta) * R

    return X, y

def Judge(X, y, w):
    """
    Evaluation function to check if all data points are correctly classified.
    """
    n = X.shape[0]
    # Check if classification is complete
    # If X.dot(w)*y > 0 for all points, all are correctly classified
    num = np.sum(X.dot(w) * y > 0)
    return num == n

def PLA(X, y, eta=1, max_step=np.inf):
    """
    Perceptron Learning Algorithm (PLA)
    Parameters:
    - X, y: input data and labels
    - eta: step size (default=1)
    - max_step: maximum number of iterations (default=infinity)
    X is assumed to already include a bias term (column of 1's)
    """
    n, d = X.shape
    # Initialize weight vector
    w = np.zeros(d)
    # Track iteration count
    t = 0
    # Data index for iteration
    i = 0
    
    while not Judge(X, y, w) and t < max_step:
        # If misclassified
        if np.sign(X[i, :].dot(w)) != np.sign(y[i]):
            # Update w
            w += eta * y[i] * X[i, :]
            t += 1
        
        i += 1
        if i == n:
            i = 0
    
    return w

# %% [markdown]
# ## Generate the Data
# 
# * `rad = 10`
# * `thk = 5`
# * `sep = 5`
# * `N = 2000`
# 
# We will generate 2,000 points. Approximately half will come from the upper semicircle and half from the lower semicircle.

# %%
# Set parameters
rad = 10
thk = 5
sep = 5
N = 2000

# Generate data
X, y = generatedata(rad, thk, sep, N)

# Plot the generated data
plt.figure(figsize=(6,6))
plt.scatter(X[y > 0][:, 0], X[y > 0][:, 1], s=2, label="Class +1")
plt.scatter(X[y < 0][:, 0], X[y < 0][:, 1], s=2, label="Class -1")
plt.legend()
plt.title("Generated Semicircle Data")
plt.show()

# %% [markdown]
# ## PLA
# 
# We add a bias term (an extra column of 1's) to our data matrix and run the PLA until it converges or we exceed the maximum iteration limit.

# %%
# Prepare data by adding a column of 1's for bias
X_tilde = np.c_[np.ones(N), X]

# Run PLA
w_pla = PLA(X_tilde, y)
print("Final PLA weight vector:", w_pla)

# %%
# Plot the data and the decision boundary
plt.figure(figsize=(6,6))
plt.scatter(X[y > 0][:, 0], X[y > 0][:, 1], s=2, label="Class +1")
plt.scatter(X[y < 0][:, 0], X[y < 0][:, 1], s=2, label="Class -1")

# Decision boundary: w0 + w1*x + w2*y = 0 => y = -(w0 + w1*x)/w2
w0, w1, w2 = w_pla[0], w_pla[1], w_pla[2]

# For plotting the line, choose a range of x values.
x_vals = np.linspace(X[:,0].min()-5, X[:,0].max()+5, 200)
if abs(w2) > 1e-7:  # to avoid division by zero
    y_vals = -(w0 + w1*x_vals)/w2
    plt.plot(x_vals, y_vals, 'r-', label="PLA boundary")

plt.legend()
plt.title("PLA on Semicircle Data")
plt.show()

# %% [markdown]
# ## Linear Regression for Classification
# 
# We use the closed‐form solution for linear regression:
# $$w = (X^T X)^{-1} X^T y. $$
# 
# Then we treat $ \hat{y} = \mathrm{sign}(w^T x) $ as the classifier.
# We plot the resulting decision boundary on the same dataset.

# %%
# Linear Regression weights
w_linreg = inv(X_tilde.T.dot(X_tilde)).dot(X_tilde.T).dot(y)
print("Linear Regression weight vector:", w_linreg)

# %%
# Plot data + decision boundary
plt.figure(figsize=(6,6))
plt.scatter(X[y > 0][:, 0], X[y > 0][:, 1], s=2, label="Class +1")
plt.scatter(X[y < 0][:, 0], X[y < 0][:, 1], s=2, label="Class -1")

w0_lr, w1_lr, w2_lr = w_linreg[0], w_linreg[1], w_linreg[2]
x_vals_lr = np.linspace(X[:,0].min()-5, X[:,0].max()+5, 200)
if abs(w2_lr) > 1e-7:
    y_vals_lr = -(w0_lr + w1_lr*x_vals_lr)/w2_lr
    plt.plot(x_vals_lr, y_vals_lr, 'r-', label="Linear Regression boundary")

plt.legend()
plt.title("Linear Regression on Semicircle Data")
plt.show()

# %% [markdown]
# ## Compare Both Methods

# %%
# Compare both methods on the same plot
plt.figure(figsize=(6,6))
plt.scatter(X[y > 0][:, 0], X[y > 0][:, 1], s=2, label="Class +1")
plt.scatter(X[y < 0][:, 0], X[y < 0][:, 1], s=2, label="Class -1")

# PLA boundary
if abs(w2) > 1e-7:
    y_vals = -(w0 + w1*x_vals)/w2
    plt.plot(x_vals, y_vals, 'r-', label="PLA boundary")

# Linear Regression boundary
if abs(w2_lr) > 1e-7:
    y_vals_lr = -(w0_lr + w1_lr*x_vals_lr)/w2_lr
    plt.plot(x_vals_lr, y_vals_lr, 'g--', label="Linear Regression boundary")

plt.legend()
plt.title("Comparison of PLA and Linear Regression Boundaries")
plt.show()

# %% [markdown]
# ## Observations
# 
# * **PLA**: Finds a separating hyperplane (line in 2D) by misclassified point updates. The boundary will often just barely separate the two classes.
# * **Linear Regression** (for classification): Minimizes the squared error. The resulting weight vector often has a margin that is larger or different, because it's effectively fitting the data in a least-squares sense, not strictly by misclassification.
# 
# Both methods succeed here because the data is linearly separable when `sep >= 0`.


