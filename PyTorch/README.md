# PyTorch
A learning repository documenting my journey into **PyTorch and Deep Learning**, focusing on understanding tensor computation, automatic differentiation, neural network construction and model training.
The objective is to understand how modern deep learning frameworks operate internally while developing practical skills in building, training and evaluating neural networks.

## Objectives
- Understand tensors and tensor operations.
- Explore computational graphs and automatic differentiation.
- Learn dataset handling and batch processing.
- Build neural networks using `torch.nn`.
- Understand loss functions and optimization algorithms.
- Implement training and validation pipelines.
- Learn model checkpointing and GPU computation.
- Transition from manually implemented ML algorithms to framework-based deep learning.

## Topics
### 01. Tensors and Tensor Operations
- Tensor creation and initialization.
- Tensor dimensions, shapes and data types.
- Indexing, slicing and reshaping.
- Broadcasting.
- Matrix multiplication and element-wise operations.
- CPU and GPU tensors.

### 02. Computational Graphs
- Computational graph fundamentals.
- Forward computation.
- Graph nodes and dependencies.
- Dynamic computational graphs.
- Leaf and non-leaf tensors.

### 03. Automatic Differentiation
- `requires_grad`
- `grad_fn`
- Backpropagation using `.backward()`.
- Gradient accumulation.
- `torch.no_grad()`
- `detach()` and gradient tracking.

### 04. Datasets and DataLoaders
- Dataset abstraction.
- Custom Dataset implementation.
- DataLoader.
- Batching and shuffling.
- Training and validation splits.
- Data preprocessing.

### 05. Neural Network Modules
- `torch.nn.Module`
- Forward propagation.
- Linear layers.
- Activation functions.
- Model parameters and initialization.
- Sequential models.

### 06. Loss Functions and Optimizers
- Mean Squared Error.
- Mean Absolute Error.
- Cross Entropy.
- Stochastic Gradient Descent.
- Momentum.
- Adam.
- Learning rates and weight decay.

### 07. Training and Validation Loops
- Forward pass.
- Loss calculation.
- Backpropagation.
- Optimizer updates.
- Training and evaluation modes.
- Validation.
- Overfitting and loss monitoring.

### 08. Checkpointing and GPU Basics
- Saving and loading models.
- State dictionaries.
- Training checkpoints.
- Resuming training.
- CUDA basics.
- Device management.
- CPU and GPU execution.

---
## Learning Approach
Each topic is approached through:

1. **Theory:** Understanding the mathematical and computational concepts.
2. **Documentation:** Studying official PyTorch documentation and relevant technical articles.
3. **Implementation:** Writing code independently while using documentation as a reference.
4. **Verification:** Comparing results with mathematical expectations and previous NumPy implementations.
5. **Experimentation:** Testing different configurations and observing their effects.

## Technology Stack
- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## References
- [PyTorch Official Documentation](https://docs.pytorch.org/docs/stable/index.html)
- [PyTorch - Learn the Basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)
- [Learning PyTorch with Examples](https://docs.pytorch.org/tutorials/beginner/pytorch_with_examples.html)
- [PyTorch Examples](https://github.com/pytorch/examples)

---

**Focus:** Understanding and implementing deep learning workflows using PyTorch, with emphasis on computational fundamentals rather than treating the framework as a black box.