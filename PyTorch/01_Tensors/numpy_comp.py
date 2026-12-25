import numpy as np
import torch

# 1. NumPy array to PyTorch tensor
np_array = np.array([1, 2, 3, 4], dtype=np.float32)
tensor_from_numpy = torch.from_numpy(np_array)
tensor_from_tensor = torch.tensor(np_array)
print("NumPy array:", np_array)
print("Using from_numpy:", tensor_from_numpy)
print("Using torch.tensor:", tensor_from_tensor)


# 2. PyTorch tensor to NumPy array
tensor = torch.tensor(
    [10, 20, 30, 40],
    dtype=torch.float32
)
numpy_array = tensor.numpy()
print("\nPyTorch tensor:", tensor)
print("NumPy array:", numpy_array)


# 3. Shared memory: NumPy -> PyTorch
np_array = np.array([1, 2, 3], dtype=np.float32)
tensor = torch.from_numpy(np_array)
tensor[0] = 100
print("\nShared memory experiment:")
print("Modified tensor:", tensor)
print("Original NumPy array:", np_array)


# 4. Shared memory: PyTorch -> NumPy
tensor = torch.tensor(
    [1, 2, 3],
    dtype=torch.float32
)
np_array = tensor.numpy()
np_array[1] = 200
print("\nReverse shared memory experiment:")
print("Modified NumPy array:", np_array)
print("Original tensor:", tensor)


# 5. Independent copies
np_array = np.array([1, 2, 3], dtype=np.float32)
tensor = torch.tensor(np_array)
tensor[0] = 999
print("\nIndependent copy:")
print("NumPy array:", np_array)
print("Tensor:", tensor)


# 6. Data type compatibility
np_array = np.array([1, 2, 3], dtype=np.float64)
tensor = torch.from_numpy(np_array)
print("\nData types:")
print("NumPy dtype:", np_array.dtype)
print("Tensor dtype:", tensor.dtype)
float_tensor = tensor.float()
print("Converted dtype:", float_tensor.dtype)


# 7. CPU and GPU interoperability
tensor = torch.tensor(
    [1, 2, 3],
    dtype=torch.float32
)
if torch.cuda.is_available():
    gpu_tensor = tensor.to("cuda")
    print("\nGPU tensor:", gpu_tensor)

    # NumPy cannot directly access CUDA tensor memory.
    cpu_tensor = gpu_tensor.cpu()
    numpy_array = cpu_tensor.numpy()
    print("Converted NumPy array:", numpy_array)

else:
    print("\nCUDA unavailable. Running on CPU.")
    numpy_array = tensor.numpy()
    print("NumPy array:", numpy_array)


# 8. Numerical operation comparison

np_a = np.array([
    [1, 2],
    [3, 4]
], dtype=np.float32)
np_b = np.array([
    [5, 6],
    [7, 8]
], dtype=np.float32)


torch_a = torch.from_numpy(np_a.copy())
torch_b = torch.from_numpy(np_b.copy())
np_result = np_a @ np_b
torch_result = torch_a @ torch_b

print("\nNumPy result:")
print(np_result)
print("\nPyTorch result:")
print(torch_result)
print("\nResults equal:",
      np.allclose(np_result, torch_result.numpy()))