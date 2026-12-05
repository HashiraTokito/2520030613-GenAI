"""
Module II Lab (Week 9): Visualizing Self-Attention in BERT vs GPT-2
  - BERT (encoder-only): bidirectional attention -> full matrix
  - GPT-2 (decoder-only): causal attention -> lower-triangular matrix
Saves two figures: bert_vs_gpt2_attention.png and bert_multihead_grid.png
"""

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel

SENTENCE = "The animal didn't cross the street because it was too tired."
LAYER_IDX = 5   # 0-indexed -> Layer 6 (middle layer)
HEAD_IDX = 3    # 0-indexed -> Head 4


# Note: In newer Hugging Face Transformers versions (v4.45+), SDPA/FlashAttention
# does not return attention weights unless attn_implementation="eager" is specified.
def extract_attention(model_id: str, sentence: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(
        model_id,
        output_attentions=True,
        attn_implementation="eager"
    )
    model.eval()

    inputs = tokenizer(sentence, return_tensors="pt")
    # No gradients needed for inference: saves memory and speeds up the forward pass.
    with torch.no_grad():
        outputs = model(**inputs)

    # outputs.attentions: tuple of num_layers tensors (12 for base models)
    # Each tensor has shape (batch_size=1, num_heads=12, seq_len, seq_len)
    attentions = outputs.attentions
    raw_tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    # Replace GPT-2 BPE space marker 'Ġ' with '·' for readable axis labels
    clean_tokens = [tok.replace("Ġ", "·") for tok in raw_tokens]
    return attentions, clean_tokens


def heatmap(ax, matrix, tokens, cmap, vmin=None, vmax=None, cbar_label="Attention Weight"):
    """Draw an attention matrix with plain matplotlib (no seaborn/pandas needed)."""
    im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(tokens)))
    ax.set_yticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=45, ha="right")
    ax.set_yticklabels(tokens)
    ax.figure.colorbar(im, ax=ax, label=cbar_label)
    return im


def plot_bert_vs_gpt2(bert_attn, bert_tokens, gpt2_attn, gpt2_tokens):
    bert_matrix = bert_attn[LAYER_IDX][0, HEAD_IDX].numpy()
    gpt2_matrix = gpt2_attn[LAYER_IDX][0, HEAD_IDX].numpy()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    heatmap(axes[0], bert_matrix, bert_tokens, "Blues", vmin=0, vmax=1)
    axes[0].set_title(
        f"BERT (Encoder-Only) — Layer {LAYER_IDX + 1}, Head {HEAD_IDX + 1}\n"
        "Bidirectional (Full Matrix)",
        fontsize=12, fontweight="bold"
    )

    heatmap(axes[1], gpt2_matrix, gpt2_tokens, "Oranges", vmin=0, vmax=1)
    axes[1].set_title(
        f"GPT-2 (Decoder-Only) — Layer {LAYER_IDX + 1}, Head {HEAD_IDX + 1}\n"
        "Causal Masked (Lower-Triangular Matrix)",
        fontsize=12, fontweight="bold"
    )

    for ax in axes:
        ax.set_xlabel("Key Tokens (Attended To)")
        ax.set_ylabel("Query Tokens (Attending From)")

    plt.tight_layout()
    plt.savefig("bert_vs_gpt2_attention.png", dpi=300)
    plt.close(fig)


def plot_bert_multihead_grid(bert_attn, bert_tokens):
    """First 4 heads of Layer 1 in BERT."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    for h in range(4):
        ax = axes[h // 2, h % 2]
        heatmap(ax, bert_attn[0][0, h].numpy(), bert_tokens, "YlGnBu")
        ax.set_title(f"BERT Layer 1 — Head {h + 1}", fontweight="bold")

    plt.tight_layout()
    plt.savefig("bert_multihead_grid.png", dpi=300)
    plt.close(fig)


def main():
    # Sentence chosen to highlight pronoun resolution ("it" -> "animal" vs "street")
    bert_attn, bert_tokens = extract_attention("bert-base-uncased", SENTENCE)
    gpt2_attn, gpt2_tokens = extract_attention("gpt2", SENTENCE)

    print(f"BERT layers: {len(bert_attn)}, tensor shape per layer: {tuple(bert_attn[0].shape)}")
    print(f"GPT-2 layers: {len(gpt2_attn)}, tensor shape per layer: {tuple(gpt2_attn[0].shape)}")

    plot_bert_vs_gpt2(bert_attn, bert_tokens, gpt2_attn, gpt2_tokens)
    plot_bert_multihead_grid(bert_attn, bert_tokens)


if __name__ == "__main__":
    main()