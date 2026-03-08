"""
sft_formatter.py — Write and validate HF-messages format JSONL files.

Output format (one JSON object per line):
  {"messages": [{"role": "system", "content": "..."}, {"role": "user", ...}, ...]}

This format is directly loadable with:
  load_dataset('json', data_files='train.jsonl', split='train')
and compatible with trl SFTTrainer out of the box.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Dict, Any

Example = List[Dict[str, str]]


class SFTFormatter:
    """Write training examples to a JSONL file and validate existing files."""

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def write(
        self,
        examples: List[Example],
        output_path: str | Path,
        append: bool = False,
    ) -> dict:
        """
        Write *examples* to *output_path* as JSONL.

        Parameters
        ----------
        examples : list[Example]
            Each element is a list of message dicts (role + content).
        output_path : str | Path
            Destination file. Created if it does not exist.
        append : bool
            If True, add lines to an existing file instead of overwriting.

        Returns
        -------
        dict with keys:
            written   – number of examples written
            skipped   – number of invalid examples skipped
            total     – total lines now in the file
        """
        output_path = Path(output_path)
        mode = "a" if append else "w"

        written = 0
        skipped = 0

        with output_path.open(mode, encoding="utf-8") as f:
            for ex in examples:
                if not self._is_valid(ex):
                    skipped += 1
                    continue
                line = json.dumps({"messages": ex}, ensure_ascii=False)
                f.write(line + "\n")
                written += 1

        total = self._count_lines(output_path)
        return {"written": written, "skipped": skipped, "total": total}

    def validate(self, path: str | Path) -> dict:
        """
        Validate every line of a JSONL file.

        Returns
        -------
        dict with keys:
            total   – total lines read
            valid   – lines that parsed correctly and have the right structure
            invalid – lines with errors (list of {line, error})
        """
        path = Path(path)
        if not path.exists():
            return {"total": 0, "valid": 0, "invalid": []}

        total = 0
        valid = 0
        invalid = []

        with path.open("r", encoding="utf-8") as f:
            for lineno, raw in enumerate(f, start=1):
                raw = raw.strip()
                if not raw:
                    continue
                total += 1
                try:
                    obj = json.loads(raw)
                    msgs = obj.get("messages", [])
                    roles = {m["role"] for m in msgs}
                    if "user" not in roles or "assistant" not in roles:
                        raise ValueError("Missing 'user' or 'assistant' role")
                    valid += 1
                except Exception as e:
                    invalid.append({"line": lineno, "error": str(e)})

        return {"total": total, "valid": valid, "invalid": invalid}

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _is_valid(self, example: Example) -> bool:
        """Return True if *example* has at least one user and one assistant turn."""
        roles = {m.get("role") for m in example}
        return "user" in roles and "assistant" in roles

    def _count_lines(self, path: Path) -> int:
        if not path.exists():
            return 0
        with path.open("r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())
