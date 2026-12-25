import torch

# 1. Indexing and slicing
x = torch.tensor([
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
])

print("First row:", x[0])
print("Second column:", x[:, 1])
print("Element at (1, 2):", x[1, 2])
print("Submatrix:")
print(x[:2, 1:])


# 2. Reshaping and flattening
x = torch.arange(1, 13)
print("\nOriginal:")
print(x)

reshaped = x.reshape(3, 4)
print("\nReshaped:")
print(reshaped)

flattened = reshaped.flatten()
print("\nFlattened:")
print(flattened)

# Alternative
print("\nUsing view:")
print(x.view(3, 4))


# 3. Transposing and permuting
matrix = torch.arange(1, 7).reshape(2, 3)
print("\nOriginal matrix:")
print(matrix)

print("\nTranspose:")
print(matrix.T)

tensor_3d = torch.randn(2, 3, 4)
permuted = tensor_3d.permute(2, 0, 1)

print("\nOriginal 3D shape:", tensor_3d.shape)
print("Permuted shape:", permuted.shape)


# 4. Concatenation
a = torch.tensor([
    [1, 2],
    [3, 4]
])
b = torch.tensor([
    [5, 6],
    [7, 8]
])

print("\nConcatenate along dim=0:")
print(torch.cat((a, b), dim=0))
print("\nConcatenate along dim=1:")
print(torch.cat((a, b), dim=1))


# 5. Stacking
print("\nStack along dim=0:")
print(torch.stack((a, b), dim=0))
print("\nStack along dim=1:")
print(torch.stack((a, b), dim=1))


# 6. Squeezing and unsqueezing
x = torch.randn(1, 3, 1, 4)
print("\nOriginal shape:", x.shape)

squeezed = x.squeeze()
print("Squeezed shape:", squeezed.shape)

unsqueezed = squeezed.unsqueeze(0)
print("Unsqueezed shape:", unsqueezed.shape)


# 7. Views versus copies
x = torch.arange(1, 7)
view = x.view(2, 3)

print("\nOriginal:")
print(x)

view[0, 0] = 100
print("After modifying view:")
print(x)

# reshape may return a view or a copy,
# depending on the tensor's layout.


# 8. Cloning and contiguous tensors
x = torch.arange(1, 7).reshape(2, 3)
cloned = x.clone()
cloned[0, 0] = 100
print("\nOriginal after cloning:")
print(x)
print("Cloned tensor:")
print(cloned)

transposed = x.T
print("\nTransposed strides:", transposed.stride())
print("Is contiguous:", transposed.is_contiguous())

contiguous = transposed.contiguous()
print("After contiguous():", contiguous.is_contiguous())
