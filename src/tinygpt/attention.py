import torch.nn as nn
from torch import softmax, tril, ones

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

        # Softmax turns each row of scaled scores into nonnegative weights that sum to 1.
        attn_weights = softmax(attn_scores / queries.shape[-1] ** 0.5, dim=-1)

        context_length = attn_scores.shape[0]
        causal_mask = tril(ones(context_length, context_length))

        # Masking and renormalizing gives the same weights as softmax over only current and past tokens.
        masked_attn_weights = attn_weights * causal_mask

        row_sums = masked_attn_weights.sum(dim=-1, keepdim=True)
        masked_attn_weights_norm = masked_attn_weights / row_sums

        print(masked_attn_weights_norm)

        values =self.W_value(x)
        context_vec = masked_attn_weights_norm @ values
        return context_vec
