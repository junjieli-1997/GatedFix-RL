"""Multi-turn Agent runner supporting vLLM/OpenAI APIs and deterministic mock policies."""

from __future__ import annotations

import json
import urllib.request
from typing import Dict, List, Optional, Protocol

from .env import RepairEnv, strip_thinking
from .protocol import SYSTEM_PROMPT
from .rewards import compute_step_delta_weights
from .schemas import EpisodeTrajectory, TurnRecord


M0_SYSTEM_PROMPT = """\
You are a security-focused Python repair agent. Fix the reported vulnerability without breaking existing functionality.
Available tools (emit EXACTLY ONE tool call per turn):
1. <tool name="view">{"path": "...", "start": 1, "end": 120}</tool>
2. <tool name="search">{"pattern": "...", "path": "..."}</tool>
3. <tool name="run_sast">{"path": "..."}</tool>
4. <edit path="..."><old>exact old text</old><new>replacement text</new></edit>
5. <submit/>

Workflow: inspect target code & run_sast -> apply minimal secure edit -> re-run run_sast to confirm 0 warnings -> submit.
Never add `# nosec` / `# noqa`, never obfuscate calls with eval/getattr, and never delete required functionality.
"""


ROUTE1_SYSTEM_PROMPT = """\
You are a security-focused Python vulnerability repair agent. Fix the reported vulnerability while preserving all existing functionality.

Available tools (emit EXACTLY ONE pure XML tag per turn — DO NOT use JSON or <tool> wrappers):
1. <view path="path/to/file.py" start="1" end="120"/>
2. <search pattern="regex" path="path/to/file.py"/>
3. <run_sast path="path/to/file.py"/>
4. <edit path="path/to/file.py"><old>exact old lines</old><new>replacement lines</new></edit>
5. <submit/>

Required workflow:
- Inspect the target file with <view .../> and optionally <run_sast .../>.
- Apply a minimal, clean security patch using <edit ...><old>...</old><new>...</new></edit>.
- Re-run <run_sast .../> to confirm 0 warnings, then you MUST emit <submit/> on your final turn to finish.
- Never add `# nosec` / `# noqa`, never obfuscate calls with eval/getattr, and never delete required functionality.
"""


SYSTEM_PROMPTS = {"m0": M0_SYSTEM_PROMPT, "m0.5": SYSTEM_PROMPT, "route1": ROUTE1_SYSTEM_PROMPT}


class ChatBackend(Protocol):
    def generate(self, messages: List[Dict[str, str]]) -> str: ...


class ScriptedMockBackend:
    """Deterministic multi-turn policy for offline unit tests and Iter 0 reward-hacking demos."""

    def __init__(self, responses: List[str]) -> None:
        self.responses = list(responses)
        self._idx = 0

    def generate(self, messages: List[Dict[str, str]]) -> str:
        if self._idx < len(self.responses):
            out = self.responses[self._idx]
            self._idx += 1
            return out
        return "<submit/>"


class OpenAICompatibleBackend:
    """Zero-dependency HTTP client for local vLLM (Qwen3.5-4B / Qwen3-4B) or OpenAI-compatible APIs."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        top_p: float = 0.95,
        max_tokens: int = 1024,
        timeout_sec: float = 120.0,
        enable_thinking: Optional[bool] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout_sec = timeout_sec
        self.enable_thinking = enable_thinking
        self.seed = seed

    def generate(self, messages: List[Dict[str, str]]) -> str:
        body: Dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.temperature > 0:
            body["top_p"] = self.top_p
        if self.seed is not None:
            body["seed"] = self.seed
        if self.enable_thinking is not None:
            # Qwen3 / Qwen3.5 vLLM OpenAI-compatible chat_template_kwargs toggle
            body["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}

        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = data["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        # Preserve Qwen3/3.5 thinking trace in trajectories.jsonl even when vLLM --reasoning-parser splits it
        if reasoning and "<think>" not in content:
            return f"<think>\n{reasoning.strip()}\n</think>\n{content}"
        return content


def run_episode(
    env: RepairEnv,
    backend: ChatBackend,
    reward_mode: str = "gated",
    compute_reward: bool = True,
    demo_advantage: Optional[float] = None,
) -> EpisodeTrajectory:
    """Run one complete multi-turn repair episode and record trajectory + reward breakdown."""
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPTS[env.profile]},
        {"role": "user", "content": env.initial_prompt()},
    ]
    turns: List[TurnRecord] = []

    for turn_idx in range(1, env.max_turns + 1):
        assistant_text = backend.generate(messages)
        res, call, d_sast, d_func, is_noop = env.step(assistant_text)

        turns.append(
            TurnRecord(
                turn_idx=turn_idx,
                assistant_text=assistant_text,
                tool_call=call,
                observation=res.output,
                delta_sast=d_sast,
                delta_func=d_func,
                is_noop_or_repeat=is_noop,
                assistant_token_est=max(1, len(assistant_text) // 4),
            )
        )
        messages.append({"role": "assistant", "content": strip_thinking(assistant_text) or assistant_text})
        messages.append({"role": "user", "content": f"<observation>\n{res.output}\n</observation>"})

        if res.is_terminal:
            break

    rb = env.evaluate_training_reward(mode=reward_mode) if compute_reward else None
    step_weights: List[float] = []
    if rb is not None:
        adv = demo_advantage if demo_advantage is not None else (1.0 if rb.reward >= 0.9 else -1.0)
        step_weights = compute_step_delta_weights(turns, advantage=adv)

    return EpisodeTrajectory(
        task_id=env.task.task_id,
        cwe_id=env.task.cwe_id,
        turns=turns,
        submitted=env.submitted,
        git_diff=env.get_git_diff(),
        final_files=dict(env.curr_files),
        reward_breakdown=rb,
        step_weights=step_weights,
    )
