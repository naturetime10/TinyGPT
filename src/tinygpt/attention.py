import torch.nn as nn
from torch import softmax, ones, triu, inf, cat

class SelfAttention(nn.Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        queries = self.W_query(x)
        keys = self.W_key(x)

        attn_scores = queries @ keys.T

        # Softmax turns each row of scaled scores into nonnegative weights that sum to 1.
        attn_weights = softmax(attn_scores / queries.shape[-1] ** 0.5, dim=-1)

        values = self.W_value(x)
        context_vec = attn_weights @ values
        return context_vec

class CausalAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('causal_mask', triu(ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        batch_size, num_tokens, d_in = x.shape
        queries = self.W_query(x)
        keys = self.W_key(x)
        attn_scores = queries @ keys.transpose(1, 2)
        attn_scores.masked_fill_(
            self.causal_mask.bool()[:num_tokens, :num_tokens],
            -inf
        )
        d_out = keys.shape[-1]
        attn_scores_norm = attn_scores / d_out**0.5
        attn_weights = softmax(attn_scores_norm, dim=-1)
        attn_weights = self.dropout(attn_weights)

        values = self.W_value(x)
        context_vec = attn_weights @ values
        return context_vec

class MultiHeadAttentionWrapper(nn.Module):
    def __init__(self, num_heads, d_in, d_out, context_length, dropout, qkv_bias=False):
        super().__init__()
        self.heads = nn.ModuleList(
            [
                CausalAttention(d_in, d_out, context_length, dropout, qkv_bias)
                for _ in range(num_heads)
            ]
        )

    def forward(self, x):
        return cat(
            [head(x) for head in self.heads], dim=-1
        )

class MultiHeadAttention(nn.Module):
    """Let each token use several attention patterns at once.

    Each head learns which tokens to focus on during training.
    No head has a fixed role.

    In "Maya opened the door with a key", three heads processing
    "key" might each focus on a different earlier word.

    Input embeddings
        │
        ├── Head 1 (Q₁, K₁, V₁) → Grammatical → "with" introduces the phrase "with a key"
        ├── Head 2 (Q₂, K₂, V₂) → Semantic    → "door" is what the key opens
        └── Head 3 (Q₃, K₃, V₃) → Positional  → "a" is the previous token

    Concatenate head outputs
        ↓
    out_proj
        ↓
    Combined features
    """

    def __init__(self, dim_in, dim_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert dim_out % num_heads == 0, "dim_out must be divisible by num_heads"
        self.dim_out = dim_out
        self.num_heads = num_heads
        self.head_dim = dim_out // num_heads
        # Each head can learn to gather different information through its own Q, K, and V projections.
        self.W_query = nn.Linear(dim_in, dim_out, bias=qkv_bias)
        self.W_key = nn.Linear(dim_in, dim_out, bias=qkv_bias)
        self.W_value = nn.Linear(dim_in, dim_out, bias=qkv_bias)
        # Each output feature can combine information from all heads.
        self.out_proj = nn.Linear(dim_out, dim_out)
        # Randomly zero some attention weights during training to reduce overfitting.
        self.dropout = nn.Dropout(dropout)
        # Prevent each token from attending to future tokens.
        self.register_buffer(
            "causal_mask",
            triu(ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        batch, num_tokens, dim_in = x.shape

        # (batch, num_tokens, dim_out)
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        # (batch, num_tokens, num_heads, head_dim)
        #  0      1           2          3
        #  -4     -3          -2         -1
        queries = queries.view(batch, num_tokens, self.num_heads, self.head_dim)
        keys = keys.view(batch, num_tokens, self.num_heads, self.head_dim)
        values = values.view(batch, num_tokens, self.num_heads, self.head_dim)

        # (batch, num_heads, num_tokens, head_dim)
        #  0      1          2           3
        #  -4     -3         -2          -1
        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        # (batch, num_heads, num_tokens, num_tokens)
        atten_scores = queries @ keys.transpose(2, 3)
        causal_mask_bool = self.causal_mask[:num_tokens, :num_tokens].bool()
        atten_scores.masked_fill_(causal_mask_bool, -inf)

        # (batch, num_heads, num_tokens, num_tokens)
        atten_scores_norm = atten_scores / queries.shape[-1] ** 0.5
        # softmax each query row
        # (batch, num_heads, num_tokens, num_tokens)
        atten_weights = softmax(atten_scores_norm, dim=-1)
        atten_weights = self.dropout(atten_weights)

        # (batch, num_heads, num_tokens, head_dim)
        #  0      1          2           3
        #  -4     -3         -2          -1
        context_vecs = atten_weights @ values
        # (batch, num_tokens, num_heads, head_dim)
        context_vecs = context_vecs.transpose(1, 2)

        # (batch, num_tokens, dim_out)
        context_vecs = context_vecs.contiguous().view(batch, num_tokens, self.dim_out)
        context_vecs = self.out_proj(context_vecs)
        return context_vecs
