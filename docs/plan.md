# SnapKV Reproduction Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Reproduce SnapKV KV-cache compression on Pythia-70M, evaluate PPL and speed on wikitext-2 and pg-19.

**Architecture:** Hand-implement SnapKV attention hook that compresses KV cache after prefill. Compare against dense baseline. Unified evaluate.py runs both and outputs results.

**Tech Stack:** Python 3.10, PyTorch, HuggingFace Transformers, datasets

---

### Task 1: Project setup — requirements.txt + git init

**Files:** Create `requirements.txt`

- [ ] Step 1: Create requirements.txt
- [ ] Step 2: git init + initial commit
- [ ] Step 3: Install dependencies

### Task 2: Baseline dense PPL evaluation (baseline.py)

**Files:** Create `baseline.py`

- [ ] Step 1: Load Pythia-70M + tokenizer
- [ ] Step 2: Implement sliding-window PPL evaluation
- [ ] Step 3: Support wikitext-2 and pg-19 datasets
- [ ] Step 4: Run baseline to verify correctness
- [ ] Step 5: Commit

### Task 3: SnapKV core algorithm (snapkv.py)

**Files:** Create `snapkv.py`

- [ ] Step 1: Implement SnapKV attention wrapper
  - Observation window: last `window_size` tokens
  - Pool attention scores with 1D max pooling (kernel_size=5)
  - Select top-k important KV positions per head per layer
  - Concat selected + observation window
- [ ] Step 2: Implement model patching function (monkey-patch GPTNeoXAttention)
- [ ] Step 3: Verify SnapKV produces valid output
- [ ] Step 4: Commit

### Task 4: Unified evaluation script (evaluate.py)

**Files:** Create `evaluate.py`

- [ ] Step 1: CLI interface: choose method (dense/snapkv), dataset, budget
- [ ] Step 2: Measure PPL + inference time + KV cache size
- [ ] Step 3: Run full experiments and save results
- [ ] Step 4: Commit

### Task 5: README + final results

**Files:** Create `README.md`

- [ ] Step 1: Write usage instructions
- [ ] Step 2: Add experiment results table
- [ ] Step 3: Final commit
