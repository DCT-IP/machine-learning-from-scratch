import torch

# 1. Scalar broadcasting
x = torch.tensor([1, 2, 3, 4])
print("Scalar broadcasting:")
print(x + 10)


# 2. Vector broadcasting
a = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])
b = torch.tensor([10, 20, 30])
print("\nMatrix + vector:")
print(a + b)


# 3. Broadcasting using dimensions of size 1
x = torch.tensor([
    [1],
    [2],
    [3]
])
y = torch.tensor([10, 20, 30, 40])
result = x + y
print("\nColumn vector + row vector:")
print(result)
print("Result shape:", result.shape)


# 4. Explicit dimension manipulation
a = torch.randn(3, 1)
b = torch.randn(1, 4)
print("\nShapes:")
print("A:", a.shape)
print("B:", b.shape)

result = a + b
print("Result:", result)
print("Result shape:", result.shape)


# 5. Higher-dimensional broadcasting
a = torch.randn(2, 3, 4)
b = torch.randn(4)
result = a + b
print("\nHigher-dimensional broadcasting:")
print("A:", a.shape)
print("B:", b.shape)
print("Result:", result.shape)


# 6. Incompatible dimensions
a = torch.randn(3, 4)
b = torch.randn(3, 5)
try:
    result = a + b
except RuntimeError as e:
    print("\nIncompatible shapes:")
    print(e)


# 7. Broadcasting in ML: Bias addition
X = torch.randn(5, 3)
weights = torch.randn(3, 2)
bias = torch.randn(2)
output = X @ weights + bias
print("\nLinear layer:")
print("Input shape:", X.shape)
print("Weights shape:", weights.shape)
print("Bias shape:", bias.shape)
print("Output shape:", output.shape)


# 8. Broadcasting vs explicit replication
a = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])
b = torch.tensor([10, 20, 30])
broadcast_result = a + b
expanded_b = b.expand(2, 3)
explicit_result = a + expanded_b

print("\nBroadcasting result:")
print(broadcast_result)
print("\nExpanded tensor:")
print(expanded_b)
print("\nResults equal:", torch.equal(
    broadcast_result,
    explicit_result
))
