import sentencepiece as spm

spm.SentencePieceTrainer.train(
    input="raw_data/corpus.txt",
    model_prefix="tokenizer/tokenizer_32k",
    vocab_size=32000,
    model_type="bpe",
    character_coverage=0.9995,
    input_sentence_size=2000000,
    shuffle_input_sentence=True
)

print("Tokenizer trained.")
