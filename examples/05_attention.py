import torch


def main():
    inputs = torch.tensor([
        [0.43, 0.15, 0.89], # Your     (x^1)
        [0.55, 0.87, 0.66], # journey  (x^2)
        [0.57, 0.85, 0.64], # starts   (x^3)
        [0.22, 0.58, 0.33], # with     (x^4)
        [0.77, 0.25, 0.10], # one      (x^5)
        [0.05, 0.80, 0.55]  # step     (x^6)
    ])
    # query = inputs[1]
    # attn_score_2 = torch.empty(inputs.shape[0])
    # for i, x_i in enumerate(inputs):
    #     attn_score_2[i] = torch.dot(query, x_i)
    # print("Attention score:", attn_score_2)
    # attn_weights_2_norm = torch.softmax(attn_score_2, dim=0)
    # # attn_weights_2_tmp = attn_score_2 / attn_score_2.sum()
    # print("Attention weights:", attn_weights_2_norm)
    # print("Sum:", attn_weights_2_norm.sum())

    # context_vec_2 = torch.zeros(query.shape)
    # for i, x_i in enumerate(inputs):
    #     context_vec_2 += attn_weights_2_norm[i] * x_i
    # print("Context vec 2:", context_vec_2)

    attn_scores = inputs @ inputs.T
    print("Attention scores:", attn_scores)

    attn_weights = torch.softmax(attn_scores, dim=-1)
    print("Attention weights:", attn_weights)

    all_context_vecs = attn_weights @ inputs
    print("All context vecs:", all_context_vecs)

if __name__ == "__main__":
    main()
