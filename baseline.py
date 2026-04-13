"""
Baseline: Dense (full KV cache) perplexity evaluation on Pythia-70M.

这个脚本做的事情很简单：
1. 加载 Pythia-70M 模型和 tokenizer
2. 加载数据集 (wikitext-2 或 pg-19)
3. 用滑动窗口法计算 Perplexity (PPL)

PPL 越低，模型预测能力越强。这是我们的基准线，后面 SnapKV 压缩后的 PPL 要和这个对比。
"""

import argparse
import time
import torch
from transformers import AutoTokenizer, GPTNeoXForCausalLM
from datasets import load_dataset
from tqdm import tqdm


def load_data(dataset_name: str, tokenizer, max_tokens: int = 0) -> torch.Tensor:
    """
    加载数据集并拼接成一个长 token 序列。

    为什么要拼接？因为 PPL 评测需要一段连续的长文本，
    而数据集里是一条条短文本，我们把它们用 \\n\\n 连起来。
    """
    if dataset_name == "wikitext":
        dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(dataset["text"])
    elif dataset_name == "pg19":
        # pg-19 是超长文本，取第一条即可（作业要求：可取单一 sample）
        # 使用 streaming 模式避免下载整个数据集
        dataset = load_dataset("emozilla/pg19", split="test", streaming=True)
        text = next(iter(dataset))["text"]
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # 把文本转成 token ids
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids  # shape: [1, seq_len]

    if max_tokens > 0:
        input_ids = input_ids[:, :max_tokens]

    print(f"Dataset '{dataset_name}' loaded: {input_ids.shape[1]} tokens")
    return input_ids


def evaluate_ppl(model, input_ids, stride: int = 512, device: str = "cpu") -> dict:
    """
    滑动窗口法计算 Perplexity。

    原理：
    - 模型一次最多处理 max_length=2048 个 token
    - 我们用一个窗口在整个序列上滑动，每次移动 stride 步
    - 每个窗口内，前面的 token 提供上下文，只计算新出现的 token 的 loss
    - 最后把所有 loss 平均，再取 exp 就是 PPL

    举例（max_length=2048, stride=512）：
    窗口1: [0, 2048)      → 计算 token [0, 2048) 的 loss
    窗口2: [512, 2560)    → 只计算 token [2048, 2560) 的 loss（前面的是上下文）
    窗口3: [1024, 3072)   → 只计算 token [2560, 3072) 的 loss
    ...
    """
    model.eval()
    model.to(device)
    max_length = model.config.max_position_embeddings  # Pythia-70M: 2048
    seq_len = input_ids.shape[1]

    total_nll = 0.0   # 累积的负对数似然
    total_tokens = 0   # 累积的 token 数
    prev_end = 0

    start_time = time.time()

    for begin in tqdm(range(0, seq_len, stride), desc="Evaluating PPL"):
        end = min(begin + max_length, seq_len)
        trg_len = end - prev_end  # 这个窗口里新增的 token 数

        ids = input_ids[:, begin:end].to(device)

        # target_ids: 把"上下文"部分标记为 -100，PyTorch 会忽略它们的 loss
        target_ids = ids.clone()
        target_ids[:, :-trg_len] = -100

        with torch.no_grad():
            outputs = model(input_ids=ids, labels=target_ids)
            # outputs.loss 是这个窗口内有效 token 的平均 cross-entropy loss
            neg_log_likelihood = outputs.loss

        # loss * 有效 token 数 = 这些 token 的总 NLL
        num_valid = (target_ids != -100).sum().item()
        total_nll += neg_log_likelihood.float().item() * num_valid
        total_tokens += num_valid

        prev_end = end
        if end == seq_len:
            break

    elapsed = time.time() - start_time
    ppl = torch.exp(torch.tensor(total_nll / total_tokens)).item()

    return {
        "ppl": ppl,
        "total_tokens": total_tokens,
        "time_seconds": round(elapsed, 2),
        "tokens_per_second": round(total_tokens / elapsed, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Baseline dense PPL evaluation")
    parser.add_argument("--dataset", choices=["wikitext", "pg19"], default="wikitext")
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=0,
                        help="Max tokens to evaluate (0 = all)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    args = parser.parse_args()

    print("=" * 60)
    print("Baseline Dense Evaluation")
    print("=" * 60)

    # 1. 加载模型
    print("\nLoading Pythia-70M...")
    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    model = GPTNeoXForCausalLM.from_pretrained("EleutherAI/pythia-70m")
    print(f"Model loaded: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")

    # 2. 加载数据
    print(f"\nLoading dataset: {args.dataset}")
    input_ids = load_data(args.dataset, tokenizer, max_tokens=args.max_tokens)

    # 3. 评测 PPL
    print(f"\nEvaluating (stride={args.stride}, device={args.device})...")
    results = evaluate_ppl(model, input_ids, stride=args.stride, device=args.device)

    # 4. 输出结果
    print("\n" + "=" * 60)
    print("Results (Dense Baseline)")
    print("=" * 60)
    print(f"  Dataset:          {args.dataset}")
    print(f"  PPL:              {results['ppl']:.2f}")
    print(f"  Total tokens:     {results['total_tokens']}")
    print(f"  Time:             {results['time_seconds']}s")
    print(f"  Throughput:       {results['tokens_per_second']} tokens/s")


if __name__ == "__main__":
    main()
