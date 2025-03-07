# Chapter 1: The learning problem

## Main Components of the Learning Problem

Based on the credit approval example, here are the key components in a machine learning process:

1. **Input ($\mathbf{x}$)**: 
   - Customer information used to make credit decisions
   - Belongs to the input space $\mathcal{X}$ (set of all possible inputs)

2. **Target Function ($f: \mathcal{X} \rightarrow \mathcal{Y}$)**:
   - The unknown ideal formula for credit approval
   - Maps from input space to output space
   - What we're trying to approximate

3. **Output Space ($\mathcal{Y}$)**:
   - Set of all possible outputs
   - In the credit example, this is a binary yes/no decision

4. **Dataset ($\mathcal{D}$)**:
   - Collection of input-output examples: $(\mathbf{x}_1, y_1), (\mathbf{x}_2, y_2), ..., (\mathbf{x}_N, y_N)$
   - Where $y_n = f(\mathbf{x}_n)$ for $n = 1, ..., N$
   - Represents historical data (previous customers and correct credit decisions)
   - Individual examples are called data points

5. **Learning Algorithm**:
   - Uses dataset $\mathcal{D}$ to select a formula $g: \mathcal{X} \rightarrow \mathcal{Y}$ that approximates $f$
   - The function $g$ is our model or hypothesis

6. **Hypothesis Set ($\mathcal{H}$)**:
   - Set of candidate formulas considered by the learning algorithm
   - For example, $\mathcal{H}$ could be the set of all linear formulas
   - The algorithm selects the best formula from this set based on the data

The goal of machine learning is to find a hypothesis $g$ that closely approximates the unknown target function $f$, allowing us to make accurate predictions on new, unseen inputs.


## Visual Representation

![Components of Machine Learning](img/1.1)

The diagram above illustrates how these components work together:
- The unknown target function $f$ maps inputs $\mathbf{x}$ to outputs $y$
- We only see examples of this mapping in our training dataset $\mathcal{D}$
- The learning algorithm uses $\mathcal{D}$ to select a hypothesis $g$ from $\mathcal{H}$
- We hope $g$ will approximate $f$ well on new inputs

