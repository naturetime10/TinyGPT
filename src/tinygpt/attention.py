import torch.nn as nn
from torch import rand, softmax

class SelfAttention(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.W_query = nn.Parameter(rand(d_in, d_out))
        self.W_key = nn.Parameter(rand(d_in, d_out))
        self.W_value = nn.Parameter(rand(d_in, d_out))

    def forward(self, x):
        queries = x @ self.W_query
        keys = x @ self.W_key

        attn_scores = (queries @ keys.T) / self.W_query.shape[-1] ** 0.5
        attn_weights = softmax(attn_scores, dim=-1)

        values = x @ self.W_value
        context_vec = attn_weights @ values
        return context_vec
