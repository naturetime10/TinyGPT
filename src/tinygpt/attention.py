import torch.nn as nn
from torch import softmax, ones, triu, inf

class SelfAttention(nn.Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=False)
        self.W_key = nn.Linear(d_in, d_out, bias=False)
        self.W_value = nn.Linear(d_in, d_out, bias=False)

    def forward(self, x):
        queries = self.W_query(x)
        keys = self.W_key(x)

        attn_scores = queries @ keys.T

        context_length = attn_scores.shape[0]
        causal_mask = triu(ones(context_length, context_length), diagonal=1)
        masked_attn_scores = attn_scores.masked_fill(causal_mask.bool(), -inf)

        # Softmax turns each row of scaled scores into nonnegative weights that sum to 1.
        attn_weights = softmax(masked_attn_scores / queries.shape[-1] ** 0.5, dim=-1)

        values =self.W_value(x)
        context_vec = attn_weights @ values
        return context_vec
