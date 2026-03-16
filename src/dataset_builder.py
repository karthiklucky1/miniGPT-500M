import numpy as np
import sentencepiece as spm

sp = spm.SentencePieceProcessor()
sp.Load("tokenizer/tokenizer_32k.model")

with open("raw_data/corpus.txt", "r", encoding="utf-8") as f:
    text = f.read()

tokens = sp.Encode(text, out_type=int)

split = int(len(tokens) * 0.99)

train = np.array(tokens[:split], dtype=np.uint16)
val = np.array(tokens[split:], dtype=np.uint16)

train.tofile("datasets/train.bin")
val.tofile("datasets/val.bin")

print("dataset built")
