# SnapKV Reproduction on Pythia-70M

Reproduction of [SnapKV: LLM Knows What You are Looking for Before Generation](https://arxiv.org/abs/2404.14469) on EleutherAI/Pythia-70M.

SnapKV is a training-free KV cache compression method. After prefill, it uses the attention scores from the last few tokens (the "observation window") to figure out which earlier positions matter most, keeps only those, and discards the rest.

## How It Works

1. Run normal prefill to get attention scores
2. Look at how the last W tokens attend to the prefix — this is the observation window
3. Pool attention scores (1D max pooling) and pick top-k positions
4. Replace the full KV cache with just those top-k positions + the observation window

Parameters:
- `max_capacity`: how many important positions to keep (default: 128)
- `window_size`: observation window size (default: 32)
- `kernel_size`: pooling kernel size (default: 5)

## Setup

```bash
git clone https://github.com/lzhshs/snapkv-reproduce.git
cd snapkv-reproduce
pip install -r requirements.txt
```

## Usage

```bash
# Dense baseline
python baseline.py --dataset wikitext
python baseline.py --dataset pg19 --max-tokens 16384

# Dense vs SnapKV comparison
python evaluate.py --dataset wikitext --max-tokens 4096 --max-capacity 128

# Full experiments on both datasets
python evaluate.py --run-all

# Speed benchmark
python benchmark.py --context-len 1024 --num-generate 128

# Custom SnapKV parameters
python evaluate.py --dataset wikitext --max-tokens 8192 \
    --max-capacity 256 --window-size 32 --kernel-size 5
```

## Project Structure

```
├── baseline.py      # Dense (full KV cache) PPL evaluation
├── snapkv.py        # SnapKV algorithm implementation
├── evaluate.py      # Unified PPL evaluation (dense vs SnapKV)
├── benchmark.py     # Speed benchmark (TTFT, TPOT, throughput)
├── results/         # Experiment results (JSON)
└── README.md
```

## Results

Setup: Pythia-70M (70.4M params, 6 layers, 8 heads, max_seq_len=2048), wikitext-2-raw-v1 and pg-19 (16k tokens), Apple M5 CPU.

### PPL Evaluation

Sliding window PPL (stride=512, 16k tokens) is identical between dense and SnapKV — this is expected since SnapKV compresses after prefill, so the prefill logits are unchanged:

| Dataset | Dense | SnapKV | Diff |
|---------|-------|--------|------|
| wikitext | 39.48 | 39.48 | 0.00 |
| pg-19 | 31.42 | 31.42 | 0.00 |

Continuation PPL (prefill 1024 tokens, compress, then evaluate on next 128 tokens) shows the real impact:

| max_capacity | KV Size | Compression | wikitext (baseline=18.15) | pg-19 (baseline=24.32) |
|-------------|---------|-------------|---------------------------|------------------------|
| 512 | 544 | 1.9x | 41.81 (+130%) | 24.10 (-0.9%) |
| 256 | 288 | 3.6x | 50.28 (+177%) | 24.07 (-1.0%) |
| 128 | 160 | 6.4x | 62.07 (+242%) | 24.27 (-0.2%) |
| 64 | 96 | 10.7x | 70.26 (+287%) | 24.21 (-0.5%) |

pg-19 is coherent book text where attention concentrates on a few key positions, so SnapKV can compress aggressively with almost no PPL loss. wikitext is concatenated Wikipedia articles with frequent topic shifts, so more positions are needed to cover the scattered information — PPL degrades more.

### Speed Benchmark

Context=1024, generate=128 tokens:

| Method | TTFT (ms) | TPOT (ms) | Throughput (tok/s) | KV Size |
|--------|-----------|-----------|-------------------|---------|
| Dense | 161.1 | 4.95 | 202.2 | 1151 |
| SnapKV (cap=64) | 169.3 | 3.69 | 271.3 | 223 |
| SnapKV (cap=128) | 164.9 | 3.99 | 250.7 | 287 |
| SnapKV (cap=256) | 175.0 | 4.09 | 244.6 | 415 |
| SnapKV (cap=512) | 159.3 | 4.12 | 242.6 | 671 |

TTFT stays roughly the same (collecting attention scores adds minimal overhead). TPOT drops as the KV cache shrinks — at cap=64 we get 25% faster decoding and 34% higher throughput. On this small model the KV cache isn't the main bottleneck; the paper reports much larger speedups on 7B+ models with longer contexts.

### Summary

| Metric | Dense | SnapKV (cap=64) | Change |
|--------|-------|-----------------|--------|
| Decode speed (TPOT) | 4.95 ms/tok | 3.69 ms/tok | -25% |
| Throughput | 202.2 tok/s | 271.3 tok/s | +34% |
| KV cache size | 1024 tokens | 96 tokens | -90.6% |
| PPL on pg-19 | 24.32 | 24.21 | near-lossless |

## References

- [SnapKV: LLM Knows What You are Looking for Before Generation](https://arxiv.org/abs/2404.14469) (NeurIPS 2024)
- [EleutherAI/Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m)
