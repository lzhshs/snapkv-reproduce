"""
统一评测脚本：对比 Dense Baseline 和 SnapKV 的 PPL 及推理速度。

用法:
    # 在 wikitext 上对比 dense 和 snapkv
    python evaluate.py --dataset wikitext --max-tokens 8192

    # 在 pg19 上测试
    python evaluate.py --dataset pg19 --max-tokens 8192

    # 调整 SnapKV 的压缩预算
    python evaluate.py --dataset wikitext --max-tokens 8192 --max-capacity 64

    # 跑所有实验并保存结果
    python evaluate.py --run-all
"""

import argparse
import json
import os
import time
import torch
from transformers import AutoTokenizer, GPTNeoXForCausalLM

# 复用 baseline 里的数据加载和 PPL 评测
from baseline import load_data, evaluate_ppl
from snapkv import evaluate_ppl_snapkv, evaluate_decode_ppl


def run_experiment(
    model, tokenizer, dataset_name, max_tokens, stride, device,
    max_capacity, window_size, kernel_size
):
    """运行一组对比实验（dense vs snapkv）"""

    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name} | Max tokens: {max_tokens}")
    print(f"{'='*60}")

    input_ids = load_data(dataset_name, tokenizer, max_tokens=max_tokens)

    # --- Dense Baseline ---
    print("\n--- Dense Baseline ---")
    dense_results = evaluate_ppl(model, input_ids, stride=stride, device=device)
    print(f"  PPL: {dense_results['ppl']:.2f}")
    print(f"  Time: {dense_results['time_seconds']}s")
    print(f"  Throughput: {dense_results['tokens_per_second']} tok/s")

    # --- SnapKV (sliding window PPL) ---
    print(f"\n--- SnapKV (capacity={max_capacity}, window={window_size}) ---")
    snapkv_results = evaluate_ppl_snapkv(
        model, input_ids,
        window_size=window_size,
        max_capacity=max_capacity,
        kernel_size=kernel_size,
        stride=stride,
        device=device,
    )
    print(f"  PPL: {snapkv_results['ppl']:.2f}")
    print(f"  Time: {snapkv_results['time_seconds']}s")
    print(f"  Throughput: {snapkv_results['tokens_per_second']} tok/s")
    print(f"  KV budget: {snapkv_results['kv_budget']} tokens per layer")

    # --- Decode PPL (真正体现 SnapKV 压缩效果) ---
    actual_len = input_ids.shape[1]
    context_len = min(1024, actual_len - 200)
    decode_tokens = min(actual_len - context_len, 128)  # decode 最多 128 个 token
    decode_results = None
    if context_len > window_size + max_capacity and decode_tokens > 10:
        decode_input = input_ids[:, :context_len + decode_tokens]
        print(f"\n--- Decode PPL (context={context_len}, decode={decode_tokens}) ---")
        decode_results = evaluate_decode_ppl(
            model, decode_input,
            window_size=window_size,
            max_capacity=max_capacity,
            kernel_size=kernel_size,
            context_len=context_len,
            device=device,
        )

    return {
        "dataset": dataset_name,
        "max_tokens": max_tokens,
        "dense": dense_results,
        "snapkv": snapkv_results,
        "decode_ppl": decode_results,
        "snapkv_config": {
            "max_capacity": max_capacity,
            "window_size": window_size,
            "kernel_size": kernel_size,
        },
    }


def print_comparison(result):
    """打印对比表格"""
    dense = result["dense"]
    snap = result["snapkv"]

    print(f"\n{'='*60}")
    print(f"Summary: {result['dataset']} ({result['max_tokens']} tokens)")
    print(f"{'='*60}")

    print(f"\n[Sliding Window PPL]")
    print(f"{'Metric':<20} {'Dense':>12} {'SnapKV':>12} {'Diff':>12}")
    print(f"{'-'*56}")
    print(f"{'PPL':<20} {dense['ppl']:>12.2f} {snap['ppl']:>12.2f} "
          f"{snap['ppl']-dense['ppl']:>+12.2f}")
    print(f"{'Time (s)':<20} {dense['time_seconds']:>12.2f} {snap['time_seconds']:>12.2f} "
          f"{snap['time_seconds']-dense['time_seconds']:>+12.2f}")
    print(f"{'Throughput (tok/s)':<20} {dense['tokens_per_second']:>12.1f} "
          f"{snap['tokens_per_second']:>12.1f}")
    print(f"{'KV Cache (tok)':<20} {'full':>12} {snap['kv_budget']:>12}")

    if result.get("decode_ppl"):
        dp = result["decode_ppl"]
        print(f"\n[Continuation PPL — KV Cache 压缩的真实影响]")
        print(f"{'Metric':<20} {'Dense':>12} {'SnapKV':>12} {'Diff':>12}")
        print(f"{'-'*56}")
        print(f"{'PPL':<20} {dp['dense']['ppl']:>12.2f} {dp['snapkv']['ppl']:>12.2f} "
              f"{dp['snapkv']['ppl']-dp['dense']['ppl']:>+12.2f}")
        print(f"{'Time (s)':<20} {dp['dense']['time_seconds']:>12.2f} "
              f"{dp['snapkv']['time_seconds']:>12.2f}")
        print(f"{'Context KV (tok)':<20} {dp['dense']['context_kv_len']:>12} "
              f"{dp['snapkv']['context_kv_len']:>12}")


def main():
    parser = argparse.ArgumentParser(description="SnapKV vs Dense evaluation")
    parser.add_argument("--dataset", choices=["wikitext", "pg19"], default="wikitext")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--max-capacity", type=int, default=128,
                        help="SnapKV: number of important positions to keep")
    parser.add_argument("--window-size", type=int, default=32,
                        help="SnapKV: observation window size")
    parser.add_argument("--kernel-size", type=int, default=5,
                        help="SnapKV: pooling kernel size")
    parser.add_argument("--run-all", action="store_true",
                        help="Run experiments on both datasets with multiple configs")
    args = parser.parse_args()

    print("Loading Pythia-70M...")
    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    model = GPTNeoXForCausalLM.from_pretrained(
        "EleutherAI/pythia-70m", attn_implementation="eager"
    )
    print(f"Model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params")

    os.makedirs("results", exist_ok=True)

    if args.run_all:
        # 跑完整实验矩阵
        all_results = []
        configs = [
            ("wikitext", 16384),  # wikitext 取 16k tokens
            ("pg19", 16384),      # pg19 取 16k tokens
        ]
        capacities = [64, 128, 256, 512]

        for dataset, max_tokens in configs:
            for cap in capacities:
                result = run_experiment(
                    model, tokenizer, dataset, max_tokens, args.stride, args.device,
                    max_capacity=cap, window_size=args.window_size, kernel_size=args.kernel_size,
                )
                print_comparison(result)
                all_results.append(result)

        # 保存结果
        out_path = "results/all_results.json"
        with open(out_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nAll results saved to {out_path}")

    else:
        # 单次实验
        result = run_experiment(
            model, tokenizer, args.dataset, args.max_tokens, args.stride, args.device,
            max_capacity=args.max_capacity, window_size=args.window_size,
            kernel_size=args.kernel_size,
        )
        print_comparison(result)

        out_path = f"results/{args.dataset}_result.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nResult saved to {out_path}")


if __name__ == "__main__":
    main()
