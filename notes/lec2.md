# Machine Learning Lecture 2: Is Learning Feasible?

## Core Question

**Central Challenge**: 
- Can we reliably learn patterns from data that will generalize to unseen examples?
- How can we ensure that what we learn from training data will work on test data?

---

## Fundamental Concepts

### Learning Framework Components

**Sample and Label Spaces**:
- **Sample space** ($\mathcal{X}$): The set of all possible inputs
- **Label space** ($\mathcal{Y}$): The set of all possible outputs/labels
  - For binary classification: $\mathcal{Y} = \{+1, -1\}$

**Learning Elements**:
- **Training set** ($\mathcal{D} \subset \mathcal{X}$): The sample set to work on
- **Target concept** ($f: \mathcal{X} \rightarrow \mathcal{Y}$): The true underlying function we're trying to learn
- **Concept class** ($\mathcal{C}$): The class of all possible target concepts

### Probability Distributions

**Key Distributions**:
- **Joint distribution** ($p_{X,Y}(x, y)$): Distribution over input objects and their corresponding labels
- **Conditional distribution** ($p_{Y|X}(y|x)$): Probability of the label given the input
- **Marginal distribution** ($p_X(x)$): Probability distribution of just the inputs

**Relationship**:
$p_{X,Y}(x, y) = p_{Y|X}(y|x) \cdot p_X(x)$

---

## Learning Models and Evaluation

### Hypothesis Framework

**Core Definitions**:
- **Hypothesis** ($h: \mathcal{X} \rightarrow \mathcal{Y}$): A predictor function that maps inputs to outputs
- **Hypothesis class/set/space** ($\mathcal{H}$): A set of predictors we consider

**Examples of Hypothesis Classes**:
- Linear classifiers: $\mathcal{H} = \{sign(w^T x + b) | w \in \mathbb{R}^2, b \in \mathbb{R}\}$
- Threshold functions: $\mathcal{H} = \{\sum_{i=1}^2 x_i \leq \theta | \theta \in \mathbb{R}^+\}$

### Performance Evaluation

**Loss Functions**:
- **Definition**: Measures the performance of a hypothesis on a given (input, label) pair
- **0-1 loss**: Binary loss that is 1 if prediction is wrong, 0 if correct
  - $loss(h(x), y) = \mathbb{I}(h(x) \neq y)$ where $\mathbb{I}$ is the indicator function

**Risk Measures**:
1. **Expected Risk** (Out-of-sample Error):
   $R[h] = \mathbb{E}_{(X,Y)\sim p_{X,Y}}[loss(h(x), y)] = \sum_{X,Y} p(x, y)loss(h(x), y)$

   For 0-1 loss:
   $R[h] = \mathbb{P}_{(X,Y)\sim p_{X,Y}}\{h(X) \neq Y\}$

2. **Empirical Risk** (In-sample Error):
   $E_{in}(h) = \frac{1}{m} \sum_{i=1}^m loss(h(x_i), y_i)$

---

## Optimization Approaches

### Expected Risk Minimization (Ideal Case)

**Objective**:
$g = \arg\min_{h \in \mathcal{H}} R[h]$

where $g$ is our final hypothesis that approximates $f$.

### Empirical Risk Minimization (ERM)

**Practical Approach**:
$g = \arg\min_{h \in \mathcal{H}} E_{in}(h) = \arg\min_{h \in \mathcal{H}} \frac{1}{m} \sum_{i=1}^m loss(h(x_i), y_i)$

**Parameterized Form**:
$\theta^* = \arg\min_{\theta} \frac{1}{m} \sum_{i=1}^m loss(h(x_i; \theta), y_i)$

---

## Understanding Generalization

### Bin Model Analogy

**Key Insights**:
- Sample frequency $\nu$ (like $E_{in}$) approximates true bin frequency $\mu$ (like $E_{out}$)
- Law of Large Numbers: as sample size increases, $\nu$ approaches $\mu$

### Verification vs. Learning

**Distinction**:
- **Verification**: Testing if a single hypothesis generalizes well
- **Learning**: Selecting the best hypothesis from a set and testing if it generalizes well
- Learning introduces selection bias that must be accounted for

### Hoeffding's Inequality and Bounds

**For Single Hypothesis** (probability ≥ $1-\delta$):
$|E_{in}(h) - E_{out}(h)| \leq \sqrt{\frac{1}{2m}\ln\frac{2}{\delta}}$

**For Finite Hypothesis Set** ($|\mathcal{H}| = M$, probability ≥ $1-\delta$):
$|E_{in}(g) - E_{out}(g)| \leq \sqrt{\frac{1}{2m}\ln\frac{2M}{\delta}}$

where $g$ is selected by minimizing $E_{in}$ over $\mathcal{H}$.

---

## Theoretical Limits of Learning

### No Free Lunch (NFL) Theorem

**Statement**:
When averaged over all possible target functions $f$, all learning algorithms perform equally well, with expected error rate 1/2.

$\sum_f E(\mathcal{A}|X,f) = \frac{1}{2}\sum_{x\in\mathcal{X}-X} P(x) \cdot 1$

**Implications**:
- No universally superior learning algorithm exists
- Learning algorithms must be tailored to specific problems
- Assumptions about the target function or distribution are necessary for effective learning

### PAC-Learnability

**Definition**:
A concept class $\mathcal{C}$ is PAC-learnable (Probably Approximately Correct) by learning algorithm $L$ using hypothesis class $\mathcal{H}$ if:
- For any target concept $c \in \mathcal{C}$
- For any distribution $D$ over the instance space
- For any error parameter $\epsilon > 0$
- For any confidence parameter $\delta > 0$

The algorithm $L$ will, with probability at least $1-\delta$, output a hypothesis $h$ with error at most $\epsilon$, given a sufficiently large training set.

---

## Key Takeaways

1. Learning from finite samples is possible despite the No Free Lunch theorem
2. Training and test data must come from the same distribution for learning to work
3. The gap between empirical and expected risk decreases as sample size increases
4. A fundamental trade-off exists between hypothesis set complexity and generalization error
5. Effective machine learning balances representation (explanation) and generalization (prediction)