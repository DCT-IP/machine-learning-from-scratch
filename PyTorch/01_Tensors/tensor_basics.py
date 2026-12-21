import torch
import numpy as np

# 1. tensor creation
scalar = torch.tensor(5)
vector = torch.tensor([1,2,3,4])
mat = torch.tensor([
    [1,2,3],
    [5,4,6]
])
ten3d = torch.tensor([
    [[1, 2], [3, 4]],
    [[5, 6], [7, 8]]
])
print(scalar,vector,mat,ten3d)


#2. tensor initialization
zeros = torch.zeros((2,3))
ones = torch.ones((2,3))
random_uniform = torch.rand((2,3))
random_normal = torch.randn((2,3))
seq = torch.arange(0,10,2)
print("\n",zeros,'\n',ones,"\n",random_uniform,"\n",random_normal,"\n",seq)


#3. tensor properties
tensor = torch.rand(3,4)

print(f"Shape of tensor: {tensor.shape}")
print(f"Datatype of tensor: {tensor.dtype}")
print(f"Device tensor is stored on: {tensor.device}")

tensors = {
    "scalar": scalar,
    "vector": vector,
    "matrix": mat,
    "tensor_3d": ten3d
}

for name, tensor in tensors.items():
    print(f"\n{name}")
    print("Value:", tensor)
    print("Shape:", tensor.shape)
    print("Dimensions:", tensor.ndim)
    print("Data type:", tensor.dtype)
    print("Device:", tensor.device)


#4. Reproducibility

torch.manual_seed(42)

random_tensor_1 = torch.rand((2, 3))

torch.manual_seed(42)

random_tensor_2 = torch.rand((2, 3))

print("\nReproducibility:")
print(torch.equal(random_tensor_1, random_tensor_2))