# Random Forests — From Scratch
## Overview
This notebook explores **Random Forests**, an ensemble machine learning algorithm that combines multiple decision trees to improve prediction stability and generalisation.
Random Forests use two important sources of randomness:
1. Bootstrap sampling — training each tree on a randomly sampled dataset.
2. Random feature selection — considering a subset of features at each split.
Predictions from individual trees are combined using majority voting for classification or averaging for regression.
The core implementation is built from scratch using **NumPy**, with Scikit-learn used for comparison and evaluation.

## Objectives
- Understand ensemble learning.
- Understand Bagging and Bootstrap Sampling.
- Understand how Decision Trees form the foundation of Random Forests.
- Understand Gini Impurity and Information Gain.
- Understand random feature selection.
- Implement a Decision Tree classifier using NumPy.
- Build a Random Forest classifier using bootstrap sampling.
- Implement majority voting and probability averaging.
- Understand Out-of-Bag evaluation.
- Explore feature importance.
- Compare the implementation with Scikit-learn.

## Mathematical Foundation
### 1. Gini Impurity
Measures the impurity of a classification node.
\[
Gini=1-\sum_{i=1}^{C}p_i^2
\]

### 2. Weighted Gini
Measures the impurity after splitting a node.
\[
Gini_{split}=
\frac{N_L}{N}Gini_L+
\frac{N_R}{N}Gini_R
\]

### 3. Impurity Reduction
\[
\Delta Gini=Gini_{parent}-Gini_{split}
\]
The decision tree selects splits that maximise impurity reduction.

### 4. Bootstrap Sampling
Each tree is trained on a sample drawn with replacement from the original training dataset.
This creates different training subsets for individual trees.

### 5. Random Feature Selection
At each split, a random subset of features is considered instead of evaluating every feature.
This reduces correlation between individual trees.

### 6. Majority Voting
For classification, the final prediction is the most frequently predicted class.

\[
\hat{y}=\operatorname{mode}(T_1(x),...,T_n(x))
\]

## Implementation
The NumPy implementation includes:
- Gini impurity calculation.
- Weighted split impurity.
- Best split selection.
- Recursive decision tree construction.
- Maximum depth and minimum sample constraints.
- Random feature selection at each split.
- Bootstrap sampling.
- Multiple decision trees.
- Probability averaging.
- Majority voting.
- Feature importance based on impurity reduction.


## Limitations
- Higher computational and memory requirements than a single tree.
- Less interpretable than an individual decision tree.
- Feature importance can be biased.
- Regression forests generally do not extrapolate well beyond observed target values.
- More trees do not necessarily improve performance indefinitely.

## Key Takeaways
- Random Forests are ensemble learning models.
- Bagging introduces variation through bootstrap sampling.
- Random feature selection reduces correlation between trees.
- Majority voting combines classification predictions.
- Probability averaging provides another way to combine predictions.
- Ensemble averaging can reduce prediction variance.
- Out-of-Bag observations can provide an additional evaluation estimate.
