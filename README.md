# GatedFix-RL

[M3 动态采样与 CWE 对照](./docs/M3_POOLS.md) · [AutoDL 环境与进度](./docs/AUTODL_ENV.md) · [当前待办](./docs/TODO.md) · [M0.5 与 M1 的 Func-Sec@1 对照](./docs/FUNC_SEC_164.md) · [通过 GitHub 同步到 AutoDL 并启动 SFT](./AUTODL_M05_SFT.md) · PatchEval defaults to `--profile m0.5` (JSON). Select `--profile route1` for pure XML with CWE-targeted ReaL scanning or `--profile m0` for the original baseline.

**Low-cost, iterative multi-turn Agentic RL for vulnerability repair with functionality-gated dual rewards.**

GatedFix-RL trains compact code LLMs (e.g., `Qwen3.5-4B` / `Qwen3-4B`) via LoRA RL (`verl` + Dr. GRPO / DAPO) to repair Python security vulnerabilities using two automated signals—**functional unit tests** and **fast static security analysis (SAST)**—while mitigating additive reward hacking and SAST overoptimization.

---

## Key Highlights

- **Train–Eval Tool Parity (Zero Docker on GPU Node)**: Both training and PatchEval inference share the exact same 5-tool interface (`view`, `search`, `run_sast`, `edit` with instant `ast.parse` syntax check, `submit` emitting standard `diff --git`).
- **Dual-Gated Reward (`M2b`)**:
  - **Hard Functionality Gate**: Breaking unit tests yields `0.0` regardless of SAST status (blocks "delete code to clear warnings" shortcuts).
  - **Anti-Hacking Gate**: Zero-compute AST checks (`# nosec` / `# noqa` suppression comments, newly introduced `eval`/`getattr` obfuscation, >55% AST deletion) plus a hidden secondary static cross-analyzer suppress SAST evasion (`1.0 → 0.1`).
- **Out-of-Group Step-Level Delta Process Weighting (`M3`)**: Inspired by *Signal Reshaping for GRPO*, per-turn silent deltas (`Δsast`, `Δfunc`) weight assistant-token losses *outside* GRPO group advantage normalization without requiring a critic or reward model.
- **Data & Evaluation Protocol**:
  - **Train**: Python repair tasks adapted from `SecCodePLT+ (train)`, `SafeSQL`, and `CWEval (Python)` (with 40–50% wrapped in realistic multi-line modules).
  - **Validation / Early Stopping**: Held-out `SecCodePLT+ (164)` graded by training-unseen dynamic security tests.
  - **Real-World OOD Evaluation**: `PatchEval-Verified` Python subset (70 real CVEs, `S-Loc`), reported on both `SAST-Detectable` and `SAST-Blind` slices.

---

## Project Structure

```text
GatedFix-RL/
├── ROUTE1_CHANGES_AND_NEXT_STEPS.md      # Latest Route 1 upgrades + AutoDL SFT/RL runbook
├── docs/GatedFix-RL_Feasible_Design.md        # Full experimental design (v2.0)
├── docs/ITERATION_PLAN.md                     # Iter 0 -> Iter 4 execution roadmap & Go/No-Go gates
├── docs/IMPLEMENTATION_DETAILS.md             # Module implementation details & benchmark latencies
├── docs/AUTODL_QWEN35_PATCHEVAL_RUNBOOK.md    # AutoDL + vLLM baseline eval runbook for Qwen3.5-4B
├── src/gatedfix/
│   ├── schemas.py                        # Unified task, report, trajectory, and reward schemas
│   ├── sast_scanner.py                   # Millisecond AST/taint SAST + CWE-targeted ReaL 17-CWE + anti-hack
│   ├── sandbox.py                        # Zero-Docker subprocess + rlimit functional test sandbox
│   ├── rewards.py                        # Additive (M2a), Gated+Anti-Hack (M2b), Step-Delta Weights (M3)
│   ├── env.py                            # Five-tool JSON and XML multi-turn repair environment (`git diff`)
│   ├── agent.py                          # vLLM/OpenAI-compatible backend (with Qwen3.5 <think> logging)
│   └── data_prep.py                      # Seed repair tasks, context wrapper, PatchEval Python triage
├── scripts/
│   ├── run_iter0_demo.py                 # End-to-end Iter 0 smoke test & reward-hacking comparison
│   ├── eval_qwen35_patcheval.py          # Qwen3.5-4B baseline evaluator on PatchEval-Verified Python
│   ├── patcheval_iter0_triage.py         # PatchEval Python filter & Docker extraction helper
│   ├── build_real_repair_dataset.py      # Build real Python repair tasks (CWEval + SecCodePLT+)
│   ├── collect_sft_trajectories.py       # Rejection-sampled SFT collector & K=4 frontier RL filter
│   ├── train_iter1_sft_lora.py           # Assistant-masked LoRA SFT + weight merge
│   └── train_iter2_grpo_lora.py          # Single-GPU Multi-Turn LoRA Dr. GRPO + DAPO + Step-Delta RL
├── tests/
│   └── test_iter0_core.py                # Core tests (stdlib unittest / pytest compatible)
├── paper/
│   ├── Agentic_RL_VulRepair_Paper_Summary.md  # Survey of 15 RL/Agentic RL vulnerability repair papers
│   └── download_papers.py                # Script to download referenced arXiv PDFs locally
├── datasets/                             # Python-only subsets (SecCodePLT+, SafeSQL, CWEval, PatchEval)
└── outputs/                              # Qwen3.5-4B M0 NoThink & Think 70-CVE baseline results
```

---

## Quickstart

Iter 0 runs on **Python 3.10+ standard library** with zero mandatory third-party packages:

```bash
# Run all unit tests
python3 -m unittest discover -s tests -v

# Run end-to-end Iter 0 smoke demo (latency + M2a vs M2b reward-hacking table)
python3 scripts/run_iter0_demo.py
```

For the JSON pilot, use [the AutoDL guide](./AUTODL_M05_SFT.md) and `scripts/train_sft.py`. For XML data collection, Iter 1 SFT, and Iter 2–3 LoRA RL, follow [the Route 1 guide](./ROUTE1_CHANGES_AND_NEXT_STEPS.md). Keep the two training formats separate.
