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

SnapKV 在 pg-19（连贯长文本）上以 **10.7x 压缩比** 实现了几乎无损的 PPL，同时 decode 阶段获得 **25% 加速**。在 wikitext（拼接短文本）上 PPL 退化较明显，体现了文本连贯性对 KV 压缩效果的影响。

### 1. PPL Evaluation

**Sliding Window PPL** (stride=512, 16k tokens) — SnapKV 压缩发生在 prefill 之后，因此滑动窗口 PPL 与 dense 完全一致，符合论文预期：

| Dataset | Dense PPL | SnapKV PPL | Diff |
|---------|-----------|------------|------|
| wikitext | 39.48 | 39.48 | 0.00 |
| pg-19 | 31.42 | 31.42 | 0.00 |

**Continuation PPL** (context=1024, continuation=128 tokens) — 真正体现压缩影响：用前 1024 个 token 做 prefill 后压缩 KV Cache，再评测模型对后续 128 个 token 的预测质量：

| max_capacity | KV Size | Compression | wikitext PPL (baseline=18.15) | pg-19 PPL (baseline=24.32) |
|-------------|---------|-------------|------|------|
| 512 | 544 | 1.9x | 41.81 (+130%) | 24.10 (-0.9%) |
| 256 | 288 | 3.6x | 50.28 (+177%) | 24.07 (-1.0%) |
| 128 | 160 | 6.4x | 62.07 (+242%) | 24.27 (-0.2%) |
| 64 | 96 | 10.7x | 70.26 (+287%) | 24.21 (-0.5%) |

**分析：** pg-19 是连贯的书籍文本，信息分布集中，SnapKV 的 attention-based 选择策略能精准识别关键位置，因此即使压缩 10.7x 也几乎无损。wikitext 由多篇 Wikipedia 文章拼接而成，上下文跳跃频繁，需要更多的 KV 位置来覆盖分散的信息。

### 2. Speed Benchmark

Context=1024 tokens, generate=128 tokens:

| Method | TTFT (ms) | TPOT (ms) | Throughput (tok/s) | KV Size |
|--------|-----------|-----------|-------------------|---------|
| Dense | 161.1 | 4.95 | 202.2 | 1151 |
| SnapKV (cap=64) | 169.3 | **3.69** | **271.3** | 223 |
| SnapKV (cap=128) | 164.9 | 3.99 | 250.7 | 287 |
| SnapKV (cap=256) | 175.0 | 4.09 | 244.6 | 415 |
| SnapKV (cap=512) | 159.3 | 4.12 | 242.6 | 671 |

> - **TTFT** (Time To First Token): Prefill 耗时。SnapKV 需额外收集 attention scores，引入约 5% 开销。
> - **TPOT** (Time Per Output Token): 每 token 生成耗时。KV Cache 越小，attention 计算越快。cap=64 实现 25% 加速。
> - **Throughput**: 每秒生成 token 数。cap=64 提升 34%。

**分析：** TTFT 基本持平（SnapKV 的 attention 收集开销在小模型上很小），而 TPOT 随 KV Cache 缩小而明显降低——这正是 SnapKV 的设计目标。在 Pythia-70M 这样的小模型上，KV Cache 本身不是瓶颈，加速比有限；在 LLaMA-7B/13B 等大模型 + 长上下文场景下，论文报告了 3.6x 加速和 8.2x 显存节省。

### 3. Summary

SnapKV 的核心价值在于：**以极低的质量损失换取显著的 KV Cache 压缩**。其效果高度依赖文本的信息分布——连贯文本（pg-19）几乎无损，碎片化文本（wikitext）退化较大。这与论文的 "heavy hitter" 假设一致：当 attention 集中在少数关键位置时，压缩效果最好。

## References

- [SnapKV: LLM Knows What You are Looking for Before Generation](https://arxiv.org/abs/2404.14469) (NeurIPS 2024)
- [EleutherAI/Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m)
- [NVIDIA/kvpress](https://github.com/NVIDIA/kvpress)
