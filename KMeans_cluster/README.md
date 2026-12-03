# K-Means Clustering — From Scratch
## Overview
This notebook explores **K-Means Clustering**, an unsupervised machine learning algorithm used to partition data into distinct clusters based on similarity.
The algorithm groups observations by assigning them to their nearest centroid and iteratively updating centroid positions to minimise within-cluster variation.
The implementation is built from scratch using **NumPy**, with visualisation and evaluation tools used to understand its behaviour.

## Objectives
- Understand unsupervised learning and clustering.
- Understand centroids and Euclidean distance.
- Derive and implement the K-Means objective function.
- Implement K-Means using NumPy.
- Understand random initialisation and K-Means++.
- Explore convergence and local minima.
- Determine the number of clusters using the Elbow Method.
- Evaluate clustering quality using Silhouette Score and Adjusted Rand Index.
- Compare the implementation with Scikit-learn.

## Mathematical Foundation
### 1. Euclidean Distance
K-Means assigns observations to the nearest centroid using Euclidean distance.
\[
d(x,\mu)=\sqrt{\sum_{j=1}^{n}(x_j-\mu_j)^2}
\]
### 2. Centroid Calculation
The centroid represents the mean position of all observations assigned to a cluster.
\[
\mu_k=\frac{1}{|C_k|}\sum_{x_i\in C_k}x_i
\]
### 3. Objective Function — WCSS
K-Means attempts to minimise the Within-Cluster Sum of Squares (WCSS), also known as inertia.
\[
J=\sum_{k=1}^{K}\sum_{x_i\in C_k}
\|x_i-\mu_k\|^2
\]
A lower WCSS indicates that observations are closer to their respective centroids.

## Algorithm
K-Means operates through two repeating steps:
1. **Assignment:** Assign each observation to its nearest centroid.
2. **Update:** Recalculate each centroid using the mean of its assigned observations.
These steps repeat until convergence or until the maximum number of iterations is reached.

## Implementation
The core implementation uses NumPy and includes:
- Random centroid initialisation.
- K-Means++ initialisation.
- Euclidean distance calculation.
- Cluster assignment.
- Centroid updates.
- Empty-cluster handling.
- Convergence checking.
- Inertia calculation.
- Prediction on new observations.
- Multiple initialisations to reduce sensitivity to starting positions.

## Experiments and Evaluation
The notebook explores:
| Experiment | Purpose |
|---|---|
| Synthetic dataset | Understand cluster formation |
| Cluster visualisation | Observe assignments and centroids |
| Elbow Method | Estimate a suitable number of clusters |
| K-Means++ | Study improved centroid initialisation |
| Multiple initialisations | Reduce the effect of poor initialisation |
| Silhouette Score | Evaluate cluster cohesion and separation |
| Adjusted Rand Index | Compare discovered clusters with reference labels |
| Feature scaling | Understand the effect of feature magnitudes |
| Scikit-learn comparison | Validate the NumPy implementation |

## Libraries Used
- NumPy — Mathematical operations and implementation.
- Matplotlib — Data and cluster visualisation.
- Scikit-learn — Evaluation metrics, feature scaling, and implementation comparison.
The core K-Means algorithm is implemented independently using NumPy.

## Limitations
- The number of clusters must be specified beforehand.
- Results can depend on initial centroid positions.
- Sensitive to outliers and feature scaling.
- Works best with relatively compact, spherical clusters.
- Can struggle with clusters of varying densities and irregular shapes.
- Convergence does not guarantee a global optimum.

## Key Takeaways
- K-Means is an unsupervised learning algorithm.
- Cluster assignment is based on distance to centroids.
- Centroid updates minimise within-cluster squared error.
- K-Means++ improves initial centroid selection.
- The Elbow Method and Silhouette Score help evaluate clustering.
- Feature scaling is important for distance-based algorithms.
