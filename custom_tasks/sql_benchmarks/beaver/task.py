"""BEAVER task: builds the official four-message prompt itself.

The official prompt is [system (per question), user (one-shot example of the question's split), assistant
("SQL: <ans>...</ans>"), user (question)]. ``fewshot_context`` returns exactly that list rendered with
the model's chat template, independent of ``--num_fewshot`` and ``--fewshot_as_multiturn``.

Some chat templates (K2-Horizon and its fine-tunes) reject an assistant turn without a reasoning
field. If rendering fails, the one-shot assistant turn is re-rendered with ``reasoning_content=""``,
which such templates show as an empty think block, the same prompt our standalone BEAVER runs used.
The decision is taken once per task, so the harness logs its own template warning only once.
"""

from __future__ import annotations

import logging

import jinja2

from lm_eval.api.task import ConfigurableTask


eval_logger = logging.getLogger(__name__)
THINKING_FIELDS = (
    "think",
    "think_fast",
    "think_faster",
    "reasoning",
    "reasoning_content",
)


def with_empty_reasoning(messages: list[dict]) -> list[dict]:
    """Copy of ``messages`` where assistant turns without a thinking field get ``reasoning_content=""``."""
    out = []
    for m in messages:
        m = dict(m)
        if m["role"] == "assistant" and not any(k in m for k in THINKING_FIELDS):
            m["reasoning_content"] = ""
        out.append(m)
    return out


class BeaverTask(ConfigurableTask):
    def __init__(self, config: dict | None = None) -> None:
        config = {k: v for k, v in (config or {}).items() if k != "class"}
        super().__init__(config=config)
        self._empty_reasoning: bool | None = None
        self._warned_system = False
        self._shots: dict[str, dict] | None = None

    def _oneshot(self, split: str) -> dict:
        if self._shots is None:
            self._shots = {row["split"]: row for row in self.dataset["oneshot"]}
        return self._shots[split]

    def _messages(self, doc: dict, system_instruction: str | None) -> list[dict]:
        shot = self._oneshot(doc["split"])
        system = doc["system"]
        if system_instruction:
            if not self._warned_system:
                eval_logger.warning(
                    "BEAVER: --system_instruction is prepended to the official system prompt; "
                    "scores are not comparable with the reference numbers."
                )
                self._warned_system = True
            system = f"{system_instruction}{self.config.fewshot_delimiter}{system}"
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": shot["user"]},
            {"role": "assistant", "content": shot["assistant"]},
            {"role": "user", "content": doc["user"]},
        ]

    def _render(self, chat_template, messages: list[dict]) -> str:
        if self._empty_reasoning:
            return chat_template(
                with_empty_reasoning(messages), add_generation_prompt=True
            )
        try:
            text = chat_template(messages, add_generation_prompt=True)
            self._empty_reasoning = False
            return text
        except jinja2.exceptions.TemplateError:
            if self._empty_reasoning is False:
                raise
            self._empty_reasoning = True
            eval_logger.info(
                f"[{self.config.task}] chat template needs a reasoning field on assistant turns; "
                "rendering the one-shot answer with an empty reasoning block."
            )
            return chat_template(
                with_empty_reasoning(messages), add_generation_prompt=True
            )

    def fewshot_context(
        self,
        doc: dict,
        num_fewshot: int,
        system_instruction: str | None = None,
        apply_chat_template: bool = False,
        fewshot_as_multiturn: bool = False,
        chat_template=None,
        gen_prefix: str | None = None,
    ) -> str:
        messages = self._messages(doc, system_instruction)
        if apply_chat_template and chat_template:
            return self._render(chat_template, messages)
        # No chat template: plain-text fallback (not the reference setting).
        return "\n\n".join(m["content"] for m in messages) + "\n\n"
