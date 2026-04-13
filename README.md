# SnapKV Reproduction on Pythia-70M

Reproduction of [SnapKV: LLM Knows What You are Looking for Before Generation](https://arxiv.org/abs/2404.14469) on EleutherAI/Pythia-70M.

SnapKV is a training-free KV cache compression method that uses attention scores from an observation window to identify and retain only the most important KV positions, significantly reducing memory usage during inference.

## How It Works

```
Input: [t1, t2, ..., t_n]
                                    ┌─────────────┐
  Full sequence                     │   Prefill    │
  ─────────────────────────────►    │ (get attn    │
                                    │  scores)     │
                                    └──────┬───────┘
                                           │
                    ┌──────────────────────┐│
                    │ Observation Window   ││  Last W tokens' attention
                    │ votes for important  ││  scores "vote" for which
                    │ positions            │◄  prefix positions matter
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │  Select top-k + pool │  1D max pooling + top-k
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │  Compressed KV Cache  │  top-k positions + window
                    │  (much smaller!)      │
                    └──────────────────────┘
```

**Key parameters:**
- `max_capacity`: number of important positions to keep (default: 128)
- `window_size`: observation window size (default: 32)
- `kernel_size`: pooling kernel for neighbor selection (default: 5)

## Setup

```bash
git clone <this-repo>
cd snapkv-reproduce
pip install -r requirements.txt
```

## Usage

### Run baseline (dense, no compression)

```bash
python baseline.py --dataset wikitext
python baseline.py --dataset pg19 --max-tokens 16384
```

### Run comparison (dense vs SnapKV)

```bash
# Quick test
python evaluate.py --dataset wikitext --max-tokens 4096 --max-capacity 128

# Full experiments on both datasets
python evaluate.py --run-all
```

### Adjust SnapKV parameters

```bash
python evaluate.py --dataset wikitext --max-tokens 8192 \
    --max-capacity 256 --window-size 32 --kernel-size 5
```

## Project Structure

```
├── baseline.py      # Dense (full KV cache) PPL evaluation
├── snapkv.py        # SnapKV algorithm implementation
├── evaluate.py      # Unified evaluation script
├── results/         # Experiment results (JSON)
└── README.md
```

## Experiment Results

**Model:** EleutherAI/Pythia-70M (70.4M params, 6 layers, 8 heads)
**Datasets:** wikitext-2-raw-v1, pg-19 (16k tokens)
**Hardware:** Apple M5, CPU inference

### Sliding Window PPL (stride=512, 16k tokens)

Since SnapKV compresses KV cache *after* prefill, the sliding window PPL is identical to dense — this is expected and consistent with the paper.

| Dataset | Method | PPL | Time (s) | Throughput (tok/s) |
|---------|--------|-----|----------|-------------------|
| wikitext | Dense | 39.48 | 27.84 | 588.5 |
| wikitext | SnapKV (cap=128) | 39.48 | 37.40 | 438.1 |
| pg19 | Dense | 31.42 | 27.00 | 606.8 |
| pg19 | SnapKV (cap=128) | 31.42 | 33.96 | 482.5 |

### Continuation PPL (context=1024, continuation=128 tokens)

This measures the real impact of KV cache compression: given a 1024-token context, compress the KV cache, then evaluate how well the model predicts the next 128 tokens.

**wikitext-2:**

| Method | Continuation PPL | Context KV Size | Compression Ratio |
|--------|---------|----------------|------------------|
| Dense (baseline) | **18.15** | 1024 | 1.0x |
| SnapKV (cap=64) | 70.26 | 96 | 10.7x |
| SnapKV (cap=128) | 62.07 | 160 | 6.4x |
| SnapKV (cap=256) | 50.28 | 288 | 3.6x |
| SnapKV (cap=512) | 41.81 | 544 | 1.9x |

**pg-19 (single book sample):**

| Method | Continuation PPL | Context KV Size | Compression Ratio |
|--------|---------|----------------|------------------|
| Dense (baseline) | **24.32** | 1024 | 1.0x |
| SnapKV (cap=64) | 24.21 | 96 | 10.7x |
| SnapKV (cap=128) | 24.27 | 160 | 6.4x |
| SnapKV (cap=256) | 24.07 | 288 | 3.6x |
| SnapKV (cap=512) | 24.10 | 544 | 1.9x |

pg-19 shows near-lossless compression even at 10.7x ratio, because book text has high redundancy and SnapKV accurately identifies the key positions.

### KV Cache Size Comparison

| max_capacity | window_size | Total KV Budget | Compression (vs 2048 max) |
|-------------|-------------|-----------------|----------------------|
| 64 | 32 | 96 | 21.3x |
| 128 | 32 | 160 | 12.8x |
| 256 | 32 | 288 | 7.1x |
| 512 | 32 | 544 | 3.8x |

## Key Observations

1. **Sliding window PPL is unchanged**: SnapKV compresses KV cache after prefill, so per-window predictions are identical to dense. This is expected — SnapKV targets the decode phase.
2. **Continuation PPL reveals the quality–compression trade-off**: With aggressive compression (cap=64, 10.7x), PPL rises from 18.15 to 70.26. With moderate compression (cap=512, 1.9x), PPL only rises to 41.81.
3. **Pythia-70M is a challenging test case**: With only 2048 max sequence length and 6 layers, there is less redundancy in the KV cache compared to larger models with longer contexts. On models like LLaMA-7B with 128k context, SnapKV achieves near-lossless compression at much higher ratios.
4. **Overhead on small models**: The attention score collection adds overhead (~30% slower) that outweighs the compression benefit on this small model. On larger models where the KV cache is the bottleneck, SnapKV provides significant speedup.

## References

- [SnapKV: LLM Knows What You are Looking for Before Generation](https://arxiv.org/abs/2404.14469) (NeurIPS 2024)
- [EleutherAI/Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m)
- [NVIDIA/kvpress](https://github.com/NVIDIA/kvpress)
