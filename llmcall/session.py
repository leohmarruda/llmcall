"""
llmcall.session — Optional Session helper.
Manages history append and cumulative cost tracking.
Caller still owns when to reset.
"""
from __future__ import annotations
from copy import deepcopy
from typing import Union

from .models import CallConstraints, InputPart, Message, LLMResponse, LLMError
from .call import call as _call, acall as _acall


class Session:
    def __init__(
        self,
        model: str,
        system: str | None = None,
        constraints: CallConstraints | None = None,
    ) -> None:
        self._model = model
        self._system = system
        self._constraints = constraints
        self._history: list[Message] = []
        self._total_cost: float = 0.0

    # ── Public interface ───────────────────────────────────────────────────

    def send(
        self,
        input: str | list[InputPart],
        dry_run: bool = False,
    ) -> Union[LLMResponse, LLMError]:
        result = _call(
            model=self._model,
            input=input,
            system=self._system,
            history=self._history,
            constraints=self._constraints,
            dry_run=dry_run,
        )
        self._update_state(input, result)
        return result

    async def asend(
        self,
        input: str | list[InputPart],
        dry_run: bool = False,
    ) -> Union[LLMResponse, LLMError]:
        result = await _acall(
            model=self._model,
            input=input,
            system=self._system,
            history=self._history,
            constraints=self._constraints,
            dry_run=dry_run,
        )
        self._update_state(input, result)
        return result

    def reset(self) -> None:
        """Clear history. Model, system, and constraints are preserved."""
        self._history = []
        self._total_cost = 0.0

    @property
    def history(self) -> list[Message]:
        """Read-only copy — mutations do not affect session state."""
        return deepcopy(self._history)

    def total_cost(self) -> float:
        """Sum of estimated_cost_usd across all successful (non-error) calls."""
        return self._total_cost

    # ── Internal ───────────────────────────────────────────────────────────

    def _update_state(
        self,
        input: str | list[InputPart],
        result: Union[LLMResponse, LLMError],
    ) -> None:
        if isinstance(result, LLMError):
            return  # errors do not modify history or cost

        # Append the user turn
        user_content: str | list[InputPart] = input
        self._history.append(Message(role="user", content=user_content))

        # Append the assistant turn (text only — model can't produce InputParts)
        self._history.append(Message(role="assistant", content=result.content))

        if not result.is_dry_run:
            self._total_cost += result.estimated_cost_usd
