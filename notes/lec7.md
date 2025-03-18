# Theory of Generalization

## Part I: Growth Function and Break Points

### Introduction to Generalization Theory

In machine learning, we aim to ensure that models trained on data will perform well on unseen data. The key generalization bounds we've encountered are:

For testing a fixed hypothesis $h$:
$\mathbb{P}[|E_{in}(h) - E_{out}(h)| > \epsilon] \leq 2e^{-2\epsilon^2N}$

For training with a finite hypothesis set of size $M$:
$\mathbb{P}[|E_{in}(g) - E_{out}(g)| > \epsilon] \leq 2Me^{-2\epsilon^2N}$

The challenge is extending this to infinite hypothesis sets.

### Growth Function and Dichotomies

When dealing with infinite hypothesis sets, we need a new approach to quantify model complexity.

**Dichotomies: Mini-Hypotheses**

- A hypothesis: $h: \mathcal{X} \rightarrow \{-1, +1\}$
- A dichotomy: $h: \{x_1,x_2,...,x_N\} \rightarrow \{-1,+1\}^N$
- Number of hypotheses $|\mathcal{H}|$ can be infinite
- Number of dichotomies $|\mathcal{H}(x_1,x_2,...,x_N)|$ is at most $2^N$

Instead of counting all possible hypotheses, we count the number of different ways that hypotheses can classify a finite set of points.

**The Growth Function**

The growth function $m_\mathcal{H}(N)$ counts the maximum number of dichotomies achievable on any $N$ points:

$m_\mathcal{H}(N) = \max_{x_1,...,x_N \in \mathcal{X}} |\mathcal{H}(x_1,...,x_N)|$

The growth function is bounded: $m_\mathcal{H}(N) \leq 2^N$

### Break Point

**Definition**: A break point $k$ is the smallest value for which no set of $k$ points can be shattered by the hypothesis set $\mathcal{H}$.

For a hypothesis set with break point $k$:
- For any $N < k$, some sets of $N$ points can be shattered ($m_\mathcal{H}(N) = 2^N$)
- For $N \geq k$, no set of $N$ points can be shattered ($m_\mathcal{H}(N) < 2^N$)

**Examples of Break Points:**
- Positive rays on a line: $k = 2$
- Positive intervals on a line: $k = 3$
- Convex sets in a plane: $k = \infty$ (no break point)

### Shattering

A hypothesis set $\mathcal{H}$ shatters a set of points $\{x_1,x_2,...,x_N\}$ if it can realize all $2^N$ possible dichotomies on these points.

**Key distinction**:
- "Shattering" applies to a specific data set
- "Break point" applies to any arrangement of a certain number of data points

### Bounding the Growth Function

For a hypothesis set with break point $k$, we can bound the growth function:

$m_\mathcal{H}(N) \leq B(N,k)$

Where $B(N,k)$ satisfies the recurrence relation:
$B(N,k) \leq B(N-1,k) + B(N-1,k-1)$

This leads to:
$B(N,k) \leq \sum_{i=0}^{k-1} \binom{N}{i}$

This is a polynomial in $N$ of degree $(k-1)$, much better than the exponential $2^N$.

**Implications**: When a hypothesis set has a break point $k$, its growth function is bounded by a polynomial, which leads to better generalization guarantees.

For the generalization bound:
$\mathbb{P}[|E_{in}(g) - E_{out}(g)| > \epsilon] \leq 2m_\mathcal{H}(N)e^{-2\epsilon^2N}$

With polynomial growth function, the bound becomes meaningful for large enough $N$.

## Part II: Variance-Bias Decomposition

### The Approximation-Generalization Tradeoff

When selecting a hypothesis set $\mathcal{H}$, we face a fundamental tradeoff:

- **More complex** $\mathcal{H}$ → better chance of approximating target function $f$
- **Less complex** $\mathcal{H}$ → better chance of generalizing out of sample

The ideal would be $\mathcal{H} = \{f\}$, but we don't know $f$.

Two complementary approaches to analyzing this tradeoff:
1. **VC analysis**: $E_{out} \leq E_{in} + \Omega$
2. **Bias-variance analysis**: Decomposes $E_{out}$ into components

### Variance-Bias Decomposition

The bias-variance analysis applies to:
- Real-valued targets
- Squared error loss

Let's denote:
- $f(x)$: Target function
- $h(x)$: Hypothesis from training
- $\bar{h}(x)$: Average hypothesis across all possible training sets of size $N$

#### Decomposing $E_{out}$

We can decompose the expected out-of-sample error as:

$\mathbb{E}_\mathcal{D}[E_{out}] = \mathbb{E}_\mathcal{D}[\mathbb{E}_x[(h(x) - f(x))^2]]$

Using the average hypothesis $\bar{h}(x)$:

$\mathbb{E}_\mathcal{D}[E_{out}] = \mathbb{E}_x[\mathbb{E}_\mathcal{D}[(h(x) - f(x))^2]]$

$= \mathbb{E}_x[\mathbb{E}_\mathcal{D}[(h(x) - \bar{h}(x) + \bar{h}(x) - f(x))^2]]$

This expands to:

$= \mathbb{E}_x[\mathbb{E}_\mathcal{D}[(h(x) - \bar{h}(x))^2]] + \mathbb{E}_x[(\bar{h}(x) - f(x))^2]$

$= \text{variance} + \text{bias}^2$

Where:
- **Variance**: Measures how much hypotheses vary across different training sets
- **Bias**: Measures how far the average hypothesis is from the target

### The Bias-Variance Tradeoff

- **Simple models** (e.g., $\mathcal{H}_0$):
  - Low variance: Hypotheses don't vary much across training sets
  - High bias: Average hypothesis may be far from target
  
- **Complex models** (e.g., $\mathcal{H}_1$):
  - High variance: Hypotheses vary significantly across training sets
  - Low bias: Average hypothesis can be close to target

### Learning Curves

Learning curves show how error changes with training set size $N$:

- **Training error** ($E_{in}$): Typically decreases with $N$
- **Testing error** ($E_{out}$): Initially decreases then potentially increases due to overfitting

For the expected error:
- $\mathbb{E}_\mathcal{D}[E_{in}]$ decreases with $N$
- $\mathbb{E}_\mathcal{D}[E_{out}]$ decreases with $N$ and approaches asymptotic error
- Asymptotic error = bias + variance as $N \rightarrow \infty$

### Connection between VC and Bias-Variance Analysis

Both VC theory and bias-variance decomposition address the same fundamental issue but from different perspectives:

- **VC theory**: Provides bounds on $|E_{in} - E_{out}|$ based on model complexity
- **Bias-variance**: Decomposes $E_{out}$ into components related to model complexity

Key insight: Match model complexity to data resources, not to target complexity.

The optimal model complexity depends on:
1. The complexity of the target function
2. The amount of training data available
3. The noise in the data

## Conclusion

The theory of generalization provides frameworks to understand how models learn from data and generalize to new examples:

1. **Growth functions and break points** help us quantify the complexity of hypothesis sets and derive generalization bounds
2. **Bias-variance decomposition** helps us understand the tradeoff between approximation power and generalization ability

Together, these frameworks guide us in selecting models with appropriate complexity for given problems and data resources.