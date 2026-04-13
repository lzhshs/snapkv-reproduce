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
git clone https://github.com/lzhshs/snapkv-reproduce.git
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

### Run speed benchmark

```bash
python benchmark.py --context-len 1024 --num-generate 128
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
├── evaluate.py      # Unified PPL evaluation (dense vs SnapKV)
├── benchmark.py     # Speed benchmark (TTFT, TPOT, throughput)
├── results/         # Experiment results (JSON)
└── README.md
```

## Experiment Results

> **Experimental setup:**
> Model: EleutherAI/Pythia-70M (70.4M params, 6 layers, 8 heads, max_seq_len=2048) |
> Datasets: wikitext-2-raw-v1, pg-19 (16k tokens) |
> Hardware: Apple M5, CPU inference

### Key Findings

| Metric | Dense Baseline | SnapKV (best) | Change |
|--------|---------------|--------------|--------|
| Decode Speed (TPOT) | 4.95 ms/tok | 3.69 ms/tok (cap=64) | **-25%** |
| Throughput | 202.2 tok/s | 271.3 tok/s (cap=64) | **+34%** |
| KV Cache Size | 1024 tokens | 96 tokens (cap=64) | **-90.6%** |
| PPL on pg-19 | 24.32 | 24.21 (cap=64) | **-0.5% (near-lossless)** |
| PPL on wikitext | 18.15 | 41.81 (cap=512) | +130% |

On pg-19 (coherent long-form text), SnapKV achieves **near-lossless PPL at 10.7x compression** with a **25% decode speedup**. On wikitext (concatenated short articles), PPL degrades more noticeably, reflecting the impact of text coherence on KV cache compressibility.

### 1. PPL Evaluation

**Sliding Window PPL** (stride=512, 16k tokens) — SnapKV compresses KV cache after prefill, so the sliding window PPL is identical to dense. This is expected and consistent with the paper:

| Dataset | Dense PPL | SnapKV PPL | Diff |
|---------|-----------|------------|------|
| wikitext | 39.48 | 39.48 | 0.00 |
| pg-19 | 31.42 | 31.42 | 0.00 |

**Continuation PPL** (context=1024, continuation=128 tokens) — This reveals the true impact of compression: prefill with the first 1024 tokens, compress the KV cache, then evaluate the model's prediction quality on the subsequent 128 tokens:

| max_capacity | KV Size | Compression | wikitext PPL (baseline=18.15) | pg-19 PPL (baseline=24.32) |
|-------------|---------|-------------|------|------|
| 512 | 544 | 1.9x | 41.81 (+130%) | 24.10 (-0.9%) |
| 256 | 288 | 3.6x | 50.28 (+177%) | 24.07 (-1.0%) |
| 128 | 160 | 6.4x | 62.07 (+242%) | 24.27 (-0.2%) |
| 64 | 96 | 10.7x | 70.26 (+287%) | 24.21 (-0.5%) |

**Analysis:** pg-19 consists of coherent book text with concentrated information distribution, allowing SnapKV's attention-based selection to accurately identify key positions — hence near-lossless PPL even at 10.7x compression. In contrast, wikitext is concatenated from multiple Wikipedia articles with frequent context shifts, requiring more KV positions to cover the dispersed information.

### 2. Speed Benchmark

Context=1024 tokens, generate=128 tokens:

| Method | TTFT (ms) | TPOT (ms) | Throughput (tok/s) | KV Size |
|--------|-----------|-----------|-------------------|---------|
| Dense | 161.1 | 4.95 | 202.2 | 1151 |
| SnapKV (cap=64) | 169.3 | **3.69** | **271.3** | 223 |
| SnapKV (cap=128) | 164.9 | 3.99 | 250.7 | 287 |
| SnapKV (cap=256) | 175.0 | 4.09 | 244.6 | 415 |
| SnapKV (cap=512) | 159.3 | 4.12 | 242.6 | 671 |

> - **TTFT** (Time To First Token): Prefill latency. SnapKV introduces ~5% overhead for collecting attention scores.
> - **TPOT** (Time Per Output Token): Per-token decode latency. Smaller KV cache means faster attention computation. Cap=64 achieves 25% speedup.
> - **Throughput**: Tokens generated per second. Cap=64 achieves 34% improvement.

**Analysis:** TTFT remains roughly constant (the attention collection overhead is minor on this small model), while TPOT decreases as the KV cache shrinks — exactly what SnapKV is designed to optimize. On Pythia-70M, the KV cache is not the primary bottleneck, so the speedup is moderate. On larger models (e.g., LLaMA-7B/13B) with longer contexts, the paper reports 3.6x speedup and 8.2x memory savings.

### 3. Summary

The core value of SnapKV lies in **achieving significant KV cache compression with minimal quality loss**. Its effectiveness depends heavily on the information distribution of the text: coherent text (pg-19) compresses nearly losslessly, while fragmented text (wikitext) shows more degradation. This aligns with the paper's "heavy hitter" hypothesis — compression works best when attention is concentrated on a small number of key positions.

## References

- [SnapKV: LLM Knows What You are Looking for Before Generation](https://arxiv.org/abs/2404.14469) (NeurIPS 2024)
- [EleutherAI/Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m)
- [NVIDIA/kvpress](https://github.com/NVIDIA/kvpress)
