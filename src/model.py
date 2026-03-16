import torch
import torch.nn as nn


class Block(nn.Module):

    def __init__(self, n_embd, n_head):
        super().__init__()

        self.ln1 = nn.LayerNorm(n_embd)

        self.attn = nn.MultiheadAttention(
            n_embd,
            n_head,
            batch_first=True
        )

        self.ln2 = nn.LayerNorm(n_embd)

        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd)
        )

    def forward(self, x):

        h = x
        x = self.ln1(x)
        a, _ = self.attn(x, x, x)
        x = h + a

        h = x
        x = self.ln2(x)
        x = self.mlp(x)

        return h + x


class GPT(nn.Module):

    def __init__(self, vocab, block, n_layer, n_head, n_embd):

        super().__init__()

        self.block = block

        self.tok_emb = nn.Embedding(vocab, n_embd)
        self.pos_emb = nn.Embedding(block, n_embd)

        self.blocks = nn.ModuleList(
            [Block(n_embd, n_head) for _ in range(n_layer)]
        )

        self.ln = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab)

    def forward(self, idx):

        B, T = idx.shape

        pos = torch.arange(T, device=idx.device)

        x = self.tok_emb(idx) + self.pos_emb(pos)

        for b in self.blocks:
            x = b(x)

        x = self.ln(x)

        return self.head(x)
