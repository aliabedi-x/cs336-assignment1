# Stanford CS336 — Language Modeling from Scratch

This repository contains my personal implementations and experiments while independently studying [Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/#schedule).

The goal is to understand language models from first principles by implementing their core components, conducting controlled experiments, and exploring training dynamics and computational efficiency.

## Progress

### Assignment 1 — Basics (In Progress)

**Tokenization**

- Implemented byte-level BPE training from scratch.
- Optimized BPE training using multiprocessing, incremental pair-frequency updates, inverted indexing, and priority queues.
- Implemented encoding, decoding, special token handling, and streaming tokenization.
- Trained tokenizers on TinyStories and OpenWebText.

**Transformer Architecture**

- Implemented Linear and Embedding layers.
- Implemented RMSNorm, SwiGLU, and Rotary Positional Embeddings (RoPE).
- Implemented causal multi-head self-attention.
- Built a complete decoder-only Transformer language model.

**Training and Optimization**

- Implemented cross-entropy loss and AdamW from scratch.
- Implemented gradient clipping, learning rate warmup, and cosine decay.
- Built an end-to-end training and evaluation pipeline.
- Implemented checkpoint saving, loading, and training resumption.

**Text Generation**

- Implemented autoregressive text generation.
- Implemented temperature scaling and nucleus (top-p) sampling.

**Experiments**

- Built experiment logging and learning curve visualization tools.
- Benchmarked training throughput on Apple Silicon (M1 Pro).
- Conducted a single-minibatch overfitting test.
- Completed 12 hyperparameter tuning runs covering learning rate, warmup, AdamW beta2, and weight decay.
- Completed a 2,000-step TinyStories pilot training run.
- Evaluated generated stories and verified checkpoint resumption.

## Current Results

| Metric | Value |
|---|---:|
| Model parameters | 22,696,448 |
| Pilot training tokens | 16,384,000 |
| Validation loss | 1.8022 |
| Validation perplexity | 6.06 |
| Average training throughput | 10,499 tokens/s |
| Hardware | Apple M1 Pro |
| Assignment tests | 46 passed, 2 skipped |

Experiment configurations, metrics, and learning curves are available in the [experiments](experiments/) directory.

## Technologies

- Python
- PyTorch
- NumPy
- Matplotlib
- Hugging Face Datasets
- Python multiprocessing
- Apple Metal Performance Shaders (MPS)
- uv
- pytest

## Project Status

Assignment 1 is in progress. The core implementation, training infrastructure, and initial hyperparameter experiments are complete.

The next milestone is full-budget TinyStories training with 327.68 million tokens, followed by the remaining assignment experiments.

## Acknowledgments

Based on Stanford University's CS336 course and its publicly available assignments.

This is an independent self-study project and is not affiliated with or endorsed by Stanford University.

## License

See the [LICENSE](LICENSE) file for the original repository's license information.
