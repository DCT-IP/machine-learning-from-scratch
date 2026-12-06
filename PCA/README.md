# Principal Component Analysis (PCA) — From Scratch
## Overview
This notebook explores **Principal Component Analysis (PCA)**, an unsupervised dimensionality reduction technique used to reduce the number of features in a dataset while preserving as much of its variance as possible.

PCA transforms the original features into a new set of variables called principal components. These components are ordered according to the amount of variance they explain.

The implementation is built from scratch using **NumPy**, with Scikit-learn used for comparison and experimentation.

## Objectives
- Understand dimensionality reduction.
- Understand variance and covariance.
- Understand principal components.
- Derive and implement the covariance matrix.
- Understand eigenvalues and eigenvectors.
- Calculate explained variance and cumulative explained variance.
- Implement PCA using NumPy.
- Perform dimensionality reduction and data reconstruction.
- Evaluate reconstruction error.
- Understand the effects of feature scaling.
- Compare the implementation with Scikit-learn.

## Mathematical Foundation
### 1. Mean Centering
Before applying PCA, the dataset is centred by subtracting the feature-wise mean.

\[
X_c=X-\mu
\]

### 2. Covariance Matrix
The covariance matrix describes how features vary together.

\[
\Sigma=\frac{1}{n-1}X_c^TX_c
\]

### 3. Eigenvalue Decomposition
PCA obtains principal component directions by calculating the eigenvalues and eigenvectors of the covariance matrix.

\[
\Sigma v=\lambda v
\]

- Eigenvectors represent principal component directions.
- Eigenvalues represent the variance captured along those directions.

### 4. Explained Variance Ratio
The explained variance ratio measures the proportion of total variance captured by each principal component.

\[
EVR_i=\frac{\lambda_i}{\sum_j\lambda_j}
\]

### 5. Dimensionality Reduction
The selected eigenvectors form a projection matrix.

\[
Z=X_cW
\]

Where:
- \(X_c\): Centred original dataset.
- \(W\): Selected eigenvectors.
- \(Z\): Reduced-dimensional representation.

### 6. Reconstruction
The reduced dataset can be approximately transformed back into the original feature space.

\[
\hat{X}=ZW^T+\mu
\]

## Implementation
The core PCA implementation uses NumPy and includes:

- Feature mean calculation.
- Mean centering.
- Covariance matrix calculation.
- Eigenvalue and eigenvector decomposition.
- Sorting principal components.
- Explained variance ratio calculation.
- Cumulative explained variance.
- Principal component selection.
- Dataset projection.
- Inverse transformation.
- Reconstruction error calculation.

A reusable PCA class is implemented with:

- `fit()`
- `transform()`
- `fit_transform()`
- `inverse_transform()`

## Limitations
- PCA is a linear dimensionality reduction technique.
- Sensitive to feature scaling.
- Sensitive to outliers.
- Discarded components result in information loss.
- Principal components can be difficult to interpret.
- High variance does not necessarily indicate high predictive importance.

## Key Takeaways
- PCA reduces dimensionality while preserving variance.
- Principal components are derived from eigenvectors of the covariance matrix.
- Eigenvalues determine the amount of variance captured.
- Explained variance helps determine how many components to retain.
- Reconstruction error measures information loss.
- Feature scaling can significantly affect PCA results.
- PCA is useful for visualisation, compression, and preprocessing.

