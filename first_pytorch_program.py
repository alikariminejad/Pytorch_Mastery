import torch

# create two random tensors
tensor_a = torch.rand(4,4)
tensor_b = torch.rand(4, 4)

# Perform matrix multiplication
result = torch.matmul(tensor_a, tensor_b)

# print the tensors and the result
print("Tensor A:")
print(tensor_a)
print("\nTensor B:")
print(tensor_b)
print("\nResult of matrix multiplications:")
print(result)

if torch.cuda.is_available():
    tensor_a = tensor_a.to('cuda')
    tensor_b = tensor_b.to('cuda')
    result = torch.matmul(tensor_a, tensor_b)
    print("Result on GPU:")
    print(result)