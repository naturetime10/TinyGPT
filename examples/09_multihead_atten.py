import torch
from tinygpt.attention import MultiHeadAttention

def main():
    torch.manual_seed(123)
    inputs = torch.tensor([
                [0.43, 0.15, 0.89], # Your     (x^1)
                [0.55, 0.87, 0.66], # journey  (x^2)
                [0.57, 0.85, 0.64], # starts   (x^3)
                [0.22, 0.58, 0.33], # with     (x^4)
                [0.77, 0.25, 0.10], # one      (x^5)
                [0.05, 0.80, 0.55]  # step     (x^6)
            ])
    batch = torch.stack((inputs, inputs), dim=0)
    context_length = batch.shape[1]
    dim_in, dim_out = batch.shape[2], 2
    mha = MultiHeadAttention(dim_in, dim_out, context_length, 0.0, num_heads=2)
    context_vecs = mha(batch)
    print("context_vecs:", context_vecs)
    print("context_vecs.shape", context_vecs.shape)

if __name__ == "__main__":
    main()