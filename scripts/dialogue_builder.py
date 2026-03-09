"""
dialogue_builder.py — Build HF-messages training examples from cleaned turns.

Each training example is a list of message dicts:
  [{"role": "system", "content": "..."}, {"role": "user", ...}, {"role": "assistant", ...}]

When context_window > 0, each example includes up to N previous user+assistant
pairs before the current pair, enabling multi-turn conversational fine-tuning.
"""
from __future__ import annotations

from typing import List, Dict, Any

from .parse_docx import Turn
from .text_cleaner import TextCleaner

DEFAULT_SYSTEM_PROMPT = (
    "You are a professional mentor helping students practise professional "
    "conversations. Guide with structure, listen actively, and give specific "
    "actionable feedback."
)

Message = Dict[str, str]
Example = List[Message]


class DialogueBuilder:
    """
    Convert a list of Turn objects into training examples.

    Parameters
    ----------
    cleaner : TextCleaner
        Pre-configured cleaner instance.
    system_prompt : str | None
        System message prepended to every example. Uses DEFAULT_SYSTEM_PROMPT
        when None.
    context_window : int
        Number of previous user+assistant pairs to prepend as context.
        0 = single-turn examples (one user + one assistant per example).
    min_length : int
        Minimum character count for a turn to be included (after cleaning).
        Turns shorter than this are skipped.
    verbose : bool
        Print warnings about skipped turns or alternation violations.
    """

    def __init__(
        self,
        cleaner: TextCleaner,
        system_prompt: str | None = None,
        context_window: int = 0,
        min_length: int = 5,
        verbose: bool = False,
    ):
        self.cleaner = cleaner
        self.system_prompt = system_prompt if system_prompt is not None else DEFAULT_SYSTEM_PROMPT
        self.context_window = context_window
        self.min_length = min_length
        self.verbose = verbose

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def build(self, turns: List[Turn]) -> List[Example]:
        """
        Build training examples from *turns*.

        Returns a list of examples, each a list of message dicts with keys
        "role" and "content".
        """
        cleaned = self._clean_turns(turns)
        pairs = self._pair_turns(cleaned)
        return self._build_examples(pairs)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _clean_turns(self, turns: List[Turn]) -> List[Turn]:
        """Apply TextCleaner to every turn; drop turns below min_length."""
        result = []
        for t in turns:
            cleaned_text = self.cleaner.clean(t.text)
            if len(cleaned_text) < self.min_length:
                if self.verbose:
                    print(
                        f"  [skip] '{t.speaker}' turn too short after cleaning "
                        f"({len(cleaned_text)} chars): {repr(cleaned_text)}"
                    )
                continue
            result.append(Turn(speaker=t.speaker, role=t.role, text=cleaned_text))
        return result

    def _pair_turns(self, turns: List[Turn]) -> List[tuple[Turn, Turn]]:
        """
        Group turns into (user, assistant) pairs by scanning sequentially.
        Consecutive same-role turns are merged into one.
        """
        # First merge consecutive same-role turns
        merged: List[Turn] = []
        for t in turns:
            if merged and merged[-1].role == t.role:
                # Merge with previous
                prev = merged[-1]
                merged[-1] = Turn(
                    speaker=prev.speaker,
                    role=prev.role,
                    text=prev.text + " " + t.text,
                )
                if self.verbose:
                    print(
                        f"  [merge] consecutive '{t.role}' turns from "
                        f"'{prev.speaker}' and '{t.speaker}'"
                    )
            else:
                merged.append(t)

        # Now extract (user, assistant) pairs
        pairs = []
        i = 0
        while i < len(merged) - 1:
            if merged[i].role == "user" and merged[i + 1].role == "assistant":
                pairs.append((merged[i], merged[i + 1]))
                i += 2
            else:
                if self.verbose:
                    print(
                        f"  [skip] unexpected role order at index {i}: "
                        f"'{merged[i].role}' followed by '{merged[i+1].role}'"
                    )
                i += 1
        return pairs

    def _build_examples(self, pairs: List[tuple[Turn, Turn]]) -> List[Example]:
        """Build one Example per pair, optionally prepending context pairs."""
        examples = []
        for idx, (user_turn, asst_turn) in enumerate(pairs):
            messages: Example = []

            # System message
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})

            # Context pairs (previous exchanges)
            if self.context_window > 0:
                start = max(0, idx - self.context_window)
                for ctx_user, ctx_asst in pairs[start:idx]:
                    messages.append({"role": "user", "content": ctx_user.text})
                    messages.append({"role": "assistant", "content": ctx_asst.text})

            # Current pair
            messages.append({"role": "user", "content": user_turn.text})
            messages.append({"role": "assistant", "content": asst_turn.text})

            examples.append(messages)
        return examples
