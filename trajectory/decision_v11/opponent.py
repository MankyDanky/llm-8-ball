"""Metered wrapper for the frozen step-49 deployment and its own trajectory."""

from __future__ import annotations

import time

from league_v4.opponents import FrozenDeploymentOpponent, Reply
from physics_v3.prompt import SYSTEM_PROMPT


def _usage_number(usage: object, *names: str) -> int | None:
    for name in names:
        value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        if type(value) is int and value >= 0:
            return value
    return None


class MeteredFrozenOpponent(FrozenDeploymentOpponent):
    """Call the frozen model with unchanged v4 input and record actual usage."""

    def __init__(self, deployment_id: str, api_key: str):
        super().__init__(deployment_id, api_key)
        self.calls = 0
        self.elapsed_seconds = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self.usage_seen = 0

    def __call__(self, task: dict, observation: str) -> Reply:
        del task
        self.calls += 1
        start = time.perf_counter()
        try:
            completion = self.client.deployments.create_chat_completion(
                self.deployment_id,
                model=self.model_slug,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": observation},
                ],
                x_trajectory_id=self.tid,
                disable_thinking=True,
                temperature=0.0,
                top_p=1.0,
                max_tokens=4096,
            )
        finally:
            self.elapsed_seconds += time.perf_counter() - start
        usage = getattr(completion, "usage", None)
        if usage is not None:
            prompt = _usage_number(usage, "prompt_tokens", "input_tokens")
            output = _usage_number(usage, "completion_tokens", "output_tokens")
            if prompt is not None and output is not None:
                self.input_tokens += prompt
                self.output_tokens += output
                self.usage_seen += 1
        choice = completion.choices[0]
        return Reply(choice.message.content or "", choice.finish_reason)

    def metrics(self) -> dict:
        return {
            "calls": self.calls,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "usage_reported_calls": self.usage_seen,
            "prompt_tokens_when_reported": self.input_tokens,
            "completion_tokens_when_reported": self.output_tokens,
        }
