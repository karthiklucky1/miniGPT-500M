# miniGPT-500M

A standalone 500M-class GPT training pipeline.

## Structure

miniGPT-500M/
├── raw_data/
├── tokenizer/
├── datasets/
├── checkpoints/
├── src/
│   ├── model.py
│   ├── train.py
│   ├── dataset_builder.py
│   ├── tokenizer_train.py
│   └── generate.py
├── requirements.txt
└── README.md

## Quick Start

1. Build corpus:
```bash
cat raw_data/*.txt > raw_data/corpus.txt
```

2. Train tokenizer:
```bash
python src/tokenizer_train.py
```

3. Build dataset:
```bash
python src/dataset_builder.py
```

4. Train model:
```bash
python src/train.py
```
