"""
加速指标测试：TTFT, TPOT, Throughput

指标解释：
- TTFT (Time To First Token): 从输入到生成第一个 token 的时间，即 prefill 阶段耗时
- TPOT (Time Per Output Token): 生成阶段平均每个 token 的耗时
- Throughput: 每秒生成的 token 数（= 1 / TPOT）
"""

import argparse
import time
import torch
from transformers import AutoTokenizer, GPTNeoXForCausalLM, DynamicCache

from baseline import load_data
from snapkv import SnapKVWrapper


def benchmark_generation(
    model, input_ids, num_generate: int = 128, device: str = "cpu",
    method: str = "dense",
    window_size: int = 32, max_capacity: int = 128, kernel_size: int = 5,
    warmup: int = 1,
) -> dict:
    """
    测量生成任务的 TTFT 和 TPOT。

    流程：
    1. Prefill: 处理完整 input_ids → 得到 KV Cache + 第一个生成 token
       TTFT = prefill 耗时
    2. Decode: 逐个生成 num_generate 个 token
       TPOT = 总 decode 时间 / num_generate
    """
    model.eval()
    model.to(device)

    context = input_ids.to(device)

    # Warmup（避免首次推理的额外开销影响测量）
    for _ in range(warmup):
        with torch.no_grad():
            _ = model(context[:, :64], use_cache=False)

    # === Prefill (TTFT) ===
    torch.mps.synchronize() if device == "mps" else None
    t0 = time.perf_counter()

    with torch.no_grad():
        if method == "snapkv":
            wrapper = SnapKVWrapper(model, window_size, max_capacity, kernel_size)
            outputs, past = wrapper.prefill_and_compress(context)
        else:
            outputs = model(input_ids=context, use_cache=True)
            past = outputs.past_key_values

    # 取 prefill 的最后一个 logit 作为第一个生成 token
    next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    torch.mps.synchronize() if device == "mps" else None
    ttft = time.perf_counter() - t0

    # === Decode (TPOT) ===
    generated_tokens = [next_token]

    # 对 SnapKV，需要传正确的 position_ids
    if method == "snapkv":
        pos_offset = context.shape[1]  # continuation 从原始位置开始
    else:
        pos_offset = None

    torch.mps.synchronize() if device == "mps" else None
    t1 = time.perf_counter()

    for i in range(num_generate - 1):
        with torch.no_grad():
            if pos_offset is not None:
                position_ids = torch.tensor([[pos_offset + i]], device=device)
                out = model(
                    input_ids=next_token,
                    past_key_values=past,
                    position_ids=position_ids,
                    use_cache=True,
                )
            else:
                out = model(
                    input_ids=next_token,
                    past_key_values=past,
                    use_cache=True,
                )
        past = out.past_key_values
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated_tokens.append(next_token)

    torch.mps.synchronize() if device == "mps" else None
    decode_time = time.perf_counter() - t1

    num_decoded = num_generate - 1  # 第一个 token 在 prefill 时就出来了
    tpot = (decode_time / num_decoded * 1000) if num_decoded > 0 else 0  # ms
    throughput = num_decoded / decode_time if decode_time > 0 else 0

    # KV Cache 大小
    if isinstance(past, DynamicCache):
        kv_len = past.layers[0].keys.shape[2]
    else:
        kv_len = past[0][0].shape[2]

    return {
        "method": method,
        "context_len": context.shape[1],
        "num_generated": num_generate,
        "ttft_ms": round(ttft * 1000, 2),
        "tpot_ms": round(tpot, 2),
        "throughput_tok_s": round(throughput, 1),
        "decode_time_s": round(decode_time, 3),
        "kv_cache_len": kv_len,
    }


def main():
    parser = argparse.ArgumentParser(description="Speed benchmark: TTFT & TPOT")
    parser.add_argument("--dataset", choices=["wikitext", "pg19"], default="wikitext")
    parser.add_argument("--context-len", type=int, default=1024,
                        help="Number of context tokens for prefill")
    parser.add_argument("--num-generate", type=int, default=128,
                        help="Number of tokens to generate")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--max-capacity", type=int, default=128)
    parser.add_argument("--window-size", type=int, default=32)
    parser.add_argument("--kernel-size", type=int, default=5)
    args = parser.parse_args()

    print("Loading Pythia-70M...")
    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    model = GPTNeoXForCausalLM.from_pretrained(
        "EleutherAI/pythia-70m", attn_implementation="eager"
    )

    # 加载数据，截取 context
    input_ids = load_data(args.dataset, tokenizer, max_tokens=args.context_len + 256)
    context = input_ids[:, :args.context_len]
    print(f"Context: {context.shape[1]} tokens, Generate: {args.num_generate} tokens\n")

    # === Dense ===
    print("Benchmarking Dense...")
    dense = benchmark_generation(
        model, context, args.num_generate, args.device, method="dense",
    )

    # === SnapKV (multiple capacities) ===
    capacities = [64, 128, 256, 512]
    snap_results = []
    for cap in capacities:
        if cap + args.window_size >= args.context_len:
            continue  # 不需要压缩
        print(f"Benchmarking SnapKV (cap={cap})...")
        r = benchmark_generation(
            model, context, args.num_generate, args.device,
            method="snapkv",
            window_size=args.window_size, max_capacity=cap,
            kernel_size=args.kernel_size,
        )
        r["max_capacity"] = cap
        snap_results.append(r)

    # === 打印结果 ===
    print(f"\n{'='*70}")
    print(f"Speed Benchmark Results (context={args.context_len}, generate={args.num_generate})")
    print(f"{'='*70}")
    print(f"{'Method':<25} {'TTFT(ms)':>10} {'TPOT(ms)':>10} {'Throughput':>12} {'KV Size':>10}")
    print(f"{'-'*67}")
    print(f"{'Dense':<25} {dense['ttft_ms']:>10.1f} {dense['tpot_ms']:>10.2f} "
          f"{dense['throughput_tok_s']:>10.1f}/s {dense['kv_cache_len']:>10}")
    for r in snap_results:
        name = f"SnapKV (cap={r['max_capacity']})"
        print(f"{name:<25} {r['ttft_ms']:>10.1f} {r['tpot_ms']:>10.2f} "
              f"{r['throughput_tok_s']:>10.1f}/s {r['kv_cache_len']:>10}")

    # 保存
    import json, os
    os.makedirs("results", exist_ok=True)
    out = {"dense": dense, "snapkv": snap_results, "args": vars(args)}
    with open("results/benchmark.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to results/benchmark.json")


if __name__ == "__main__":
    main()
