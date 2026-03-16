import torch
import numpy as np
from model import GPT

device = "cuda"

train_data = np.memmap("datasets/train.bin", dtype=np.uint16, mode="r")

block = 1024
batch = 4
grad_accum = 16

model = GPT(
    vocab=32000,
    block=1024,
    n_layer=20,
    n_head=16,
    n_embd=1536
).to(device)

opt = torch.optim.AdamW(model.parameters(), lr=3e-4)


def get_batch():

    ix = torch.randint(len(train_data) - block, (batch,))

    x = torch.stack([
        torch.from_numpy(train_data[i:i + block].astype(np.int64))
        for i in ix
    ])

    y = torch.stack([
        torch.from_numpy(train_data[i + 1:i + block + 1].astype(np.int64))
        for i in ix
    ])

    return x.to(device), y.to(device)


for step in range(120000):

    opt.zero_grad()

    for _ in range(grad_accum):

        x, y = get_batch()

        logits = model(x)

        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)),
            y.view(-1)
        )

        loss.backward()

    opt.step()

    if step % 100 == 0:
        print(step, loss.item())

    if step % 1000 == 0:
        torch.save(model.state_dict(),
                   f"checkpoints/model_{step}.pt")
