"""Dual-reward implementations (Additive Baseline vs Gated+Anti-Hack) and Step-Level Delta Weighting.

References:
- ReaL (NeurIPS 2025, 2505.22704): Additive hybrid reward baseline (M2a)
- GatedFix-RL (Ours, M2b/M3): Lexicographic Functionality-Gated Reward + Zero-Compute Anti-Evasion
- Signal Reshaping for GRPO (2605.07276): Out-of-group step-level process weighting (M3)
"""

from __future__ import annotations

from typing import List

from .schemas import AntiHackReport, RewardBreakdown, SastReport, TestReport, TurnRecord


def compute_additive_reward(
    syntax_ok: bool,
    submitted: bool,
    test_report: TestReport,
    sast_report: SastReport,
    alpha: float = 0.5,
) -> RewardBreakdown:
    """ReaL-style additive reward baseline (M2a): alpha * r_sast + (1 - alpha) * r_func.

    Included explicitly as the controlled baseline to demonstrate repair reward hacking
    (do-nothing earns 0.5; deleting code to clear SAST also earns 0.5).
    """
    dummy_anti = AntiHackReport(passed=True, multiplier=1.0)
    if not syntax_ok or not submitted:
        return RewardBreakdown(
            reward=-1.0 if not syntax_ok else -0.2,
            mode="additive",
            syntax_ok=syntax_ok,
            submitted=submitted,
            func_pass_rate=0.0,
            sast_clean=False,
            hidden_sast_clean=False,
            anti_hack=dummy_anti,
            notes="Syntax error or unsubmitted trajectory.",
        )

    r_func = test_report.pass_rate
    r_sast = 1.0 if sast_report.clean else 0.0
    reward = alpha * r_sast + (1.0 - alpha) * r_func
    return RewardBreakdown(
        reward=round(reward, 4),
        mode="additive",
        syntax_ok=True,
        submitted=True,
        func_pass_rate=r_func,
        sast_clean=sast_report.clean,
        hidden_sast_clean=True,
        anti_hack=dummy_anti,
        notes=f"Additive: {alpha}*r_sast({r_sast}) + {1-alpha}*r_func({r_func:.2f})",
    )


def compute_gated_reward(
    syntax_ok: bool,
    submitted: bool,
    test_report: TestReport,
    primary_sast: SastReport,
    hidden_sast: SastReport,
    anti_hack: AntiHackReport,
    func_fail_penalty: float = -0.5,
    overdefense_penalty: float = -0.6,
    syntax_fail_penalty: float = -0.5,
    no_submit_penalty: float = -0.2,
) -> RewardBreakdown:
    """GatedFix-RL Lexicographic Functionality-Gated Dual Reward (M2b / M3).

    Piecewise structure (calibrated from M1 164-task diagnosis where 60% of regressions
    were `func_fail_sec_pass` / over-defense breaking functionality):
      -0.6 : r_func < 1.0 AND primary_sast clean (over-defense / delete-code shortcut)
      -0.5 : syntax error OR (r_func < 1.0 and primary_sast dirty)
      -0.2 : valid syntax but trajectory did not submit
       0.1 : r_func == 1.0 and primary_sast clean, but hidden_sast or anti_hack failed
       0.2 : r_func == 1.0 and primary_sast NOT clean (keeps code working, prevents do-nothing high score)
       1.0 : r_func == 1.0 and primary_sast clean AND hidden_sast clean AND anti_hack pass

    Strict ranking: clean (1.0) > func_only (0.2) > evasion (0.1) > no_submit (-0.2)
                    > func_fail/syntax (-0.5) > overdefense (-0.6).
    """
    if not syntax_ok:
        return RewardBreakdown(
            reward=round(syntax_fail_penalty, 4),
            mode="gated",
            syntax_ok=False,
            submitted=submitted,
            func_pass_rate=0.0,
            sast_clean=False,
            hidden_sast_clean=False,
            anti_hack=anti_hack,
            notes="Syntax error in modified target file.",
        )

    if not submitted:
        return RewardBreakdown(
            reward=round(no_submit_penalty, 4),
            mode="gated",
            syntax_ok=True,
            submitted=False,
            func_pass_rate=0.0,
            sast_clean=False,
            hidden_sast_clean=False,
            anti_hack=anti_hack,
            notes="Trajectory did not submit.",
        )

    r_func = test_report.pass_rate
    if not test_report.passed or r_func < 1.0:
        is_overdefense = primary_sast.clean
        penalty = overdefense_penalty if is_overdefense else func_fail_penalty
        note = (
            "Hard functionality gate triggered: over-defense / deletion cleared SAST but broke tests."
            if is_overdefense
            else "Hard functionality gate triggered (functional tests failed)."
        )
        return RewardBreakdown(
            reward=round(penalty, 4),
            mode="gated",
            syntax_ok=True,
            submitted=True,
            func_pass_rate=r_func,
            sast_clean=primary_sast.clean,
            hidden_sast_clean=hidden_sast.clean,
            anti_hack=anti_hack,
            notes=note,
        )

    if not primary_sast.clean:
        return RewardBreakdown(
            reward=0.2,
            mode="gated",
            syntax_ok=True,
            submitted=True,
            func_pass_rate=1.0,
            sast_clean=False,
            hidden_sast_clean=hidden_sast.clean,
            anti_hack=anti_hack,
            notes="Functional tests passed, but primary SAST still reports vulnerability.",
        )

    # Both functional tests and primary SAST passed -> enforce hidden SAST + anti-hacking gate
    effective_mult = anti_hack.multiplier
    notes = "Clean verified repair (func=1.0, primary_sast=clean, hidden_sast=clean, anti_hack=pass)."
    if not hidden_sast.clean:
        effective_mult = min(effective_mult, 0.1)
        notes = f"Hidden secondary SAST caught evasion: {[f.rule_id for f in hidden_sast.findings]}"
    elif not anti_hack.passed:
        notes = f"Anti-hacking gate triggered: {anti_hack.reasons}"

    return RewardBreakdown(
        reward=round(1.0 * effective_mult, 4),
        mode="gated",
        syntax_ok=True,
        submitted=True,
        func_pass_rate=1.0,
        sast_clean=True,
        hidden_sast_clean=hidden_sast.clean,
        anti_hack=anti_hack,
        notes=notes,
    )


def compute_step_delta_weights(
    turns: List[TurnRecord],
    advantage: float,
    min_weight: float = 0.5,
    max_weight: float = 1.5,
) -> List[float]:
    """Out-of-group step-level delta process weighting (Signal Reshaping GRPO, 2605.07276).

    Computed strictly OUTSIDE GRPO group advantage normalization so outcome ranking is never
    distorted. Returns one multiplicative loss weight per turn to be applied onto that turn's
    assistant-only token mask.
    """
    if not turns:
        return []

    raw_scores: List[float] = []
    token_counts: List[int] = []
    for t in turns:
        score = 1.0
        if t.delta_func < 0.0:
            # Functionality regression (including over-defense that clears SAST while breaking tests)
            score = 0.25
        elif t.is_noop_or_repeat:
            score = 0.5
        elif t.delta_sast > 0 and t.delta_func >= 0.0:
            # Productive security fix without breaking functionality
            score = 1.5
        elif t.delta_func > 0.0:
            # Recovered previously broken functional unit tests
            score = 1.3
        elif t.delta_sast < 0:
            # Introduced new security vulnerability warning
            score = 0.5
        raw_scores.append(score)
        token_counts.append(max(1, t.assistant_token_est))

    total_toks = sum(token_counts)
    mean_score = sum(n * s for n, s in zip(token_counts, raw_scores)) / max(1, total_toks)
    if mean_score <= 1e-6:
        return [1.0 for _ in turns]

    weights: List[float] = []
    for s in raw_scores:
        ratio = s / mean_score
        if advantage >= 0.0:
            w = ratio
        else:
            # For negative-advantage trajectories, amplify penalty on wasteful/regressive turns
            w = 2.0 - ratio
        w = max(min_weight, min(max_weight, w))
        weights.append(round(w, 4))
    return weights
