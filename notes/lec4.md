## Lecture 4: Linear Classification

### Perceptron
- **Definition**: A binary linear classifier that predicts class labels based on a linear function
- **Decision rule**: $y = \text{sign}(w^T x)$
- **Algorithm**: Iteratively updates weights when classification errors occur
- **Update rule**: $w := w + y \cdot x$ for misclassified points
- **Convergence**: Guaranteed to converge if data is linearly separable

### Logistic Regression
- **Definition**: A probabilistic classification model that estimates the probability of class membership
- **Model**: $p(x) = \sigma(w^T x)$ where $\sigma$ is the logistic (sigmoid) function
- **Sigmoid function**: $\sigma(s) = \frac{1}{1+e^{-s}}$, maps any real value to $(0,1)$
- **Interpretation**: Output represents probability of positive class
- **Loss function**: Negative log-likelihood = $-\sum[y \log(p(x)) + (1-y)\log(1-p(x))]$

### Softmax Regression
- **Definition**: Extension of logistic regression to multi-class classification
- **Model**: Probability of class k given by softmax function:
  $p(y=k|x) = \frac{e^{w_k^T x}}{\sum_j e^{w_j^T x}}$
- **Loss function**: Cross-entropy loss

### Error Measures for Classification
- **Confusion matrix elements**:
  - True Positive (TP): Correctly predicted positive
  - False Positive (FP): Incorrectly predicted positive
  - True Negative (TN): Correctly predicted negative
  - False Negative (FN): Incorrectly predicted negative

- **Metrics**:
  - Precision = $\frac{TP}{TP+FP}$ - Accuracy of positive predictions
  - Recall = $\frac{TP}{TP+FN}$ - Fraction of actual positives correctly identified
  - Accuracy = $\frac{TP+TN}{TP+TN+FP+FN}$ - Overall correctness
  - F1 Score = $\frac{2 \times (\text{Precision} \times \text{Recall})}{\text{Precision}+\text{Recall}}$ - Harmonic mean of precision and recall

- **ROC Curve**:
  - Plot of True Positive Rate vs. False Positive Rate at various threshold settings
  - Area Under Curve (AUC): Measure of classifier performance
  - Higher AUC indicates better classifier performance

### Advantages of Logistic Regression
- Directly outputs probability estimates
- Simple and interpretable model
- Efficient training process
- Works well with regularization to prevent overfitting