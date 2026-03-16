import argparse
import torch
import sentencepiece as spm
from model import GPT


def load_model(checkpoint_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = GPT(
        vocab=32000,
        block=1024,
        n_layer=20,
        n_head=16,
        n_embd=1536,
    ).to(device)

    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    sp = spm.SentencePieceProcessor()
    sp.Load("tokenizer/tokenizer_32k.model")

    return model, sp, device


@torch.no_grad()
def generate_text(model, sp, device, prompt, max_new_tokens=200, temperature=0.8):
    x = torch.tensor([sp.Encode(prompt, out_type=int)], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        x_cond = x[:, -1024:]
        logits = model(x_cond)
        logits = logits[:, -1, :] / temperature
        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        x = torch.cat([x, next_token], dim=1)

    return sp.Decode(x[0].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()

    model, sp, device = load_model(args.checkpoint)
    out = generate_text(model, sp, device, args.prompt, args.max_new_tokens, args.temperature)
    print(out)
