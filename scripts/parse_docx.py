"""
parse_docx.py — Generalised meeting transcript parser.

Reads a .docx file and extracts speaker turns. Speaker headers are detected
by matching a known speaker name followed by a timestamp on the same line.
No speaker names are hardcoded; all are passed at runtime.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

import docx

# Matches lines like:  "Yanwen Wang  0:03"  or  "Irene Veng  1:23:45"
_HEADER_RE = re.compile(
    r"^(?P<name>.+?)\s{1,10}(?P<ts>\d{1,2}:\d{2}(?::\d{2})?)\s*$"
)

# Lines that are pure metadata, not spoken content
_METADATA_PATTERNS = re.compile(
    r"started transcription|transcription started|recording started|"
    r"meeting started|joined the meeting|left the meeting",
    re.IGNORECASE,
)


@dataclass
class Turn:
    speaker: str
    role: str          # "user" | "assistant"
    text: str          # cleaned, joined content lines


class TranscriptParser:
    """
    Parse a .docx meeting transcript into a list of Turn objects.

    Parameters
    ----------
    student_name : str
        Exact name of the student/user speaker as it appears in the document.
    mentor_names : list[str]
        Exact names of one or more mentor/assistant speakers.
    """

    def __init__(self, student_name: str, mentor_names: List[str]):
        self.student_name = student_name.strip()
        self.mentor_names = [n.strip() for n in mentor_names]
        self._all_speakers = {self.student_name} | set(self.mentor_names)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def parse(self, path: str | Path) -> List[Turn]:
        """
        Parse the .docx file at *path* and return a list of Turn objects.
        Raises FileNotFoundError if the file does not exist.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Transcript not found: {path}")

        doc = docx.Document(str(path))
        paragraphs = [p.text for p in doc.paragraphs]
        return self._extract_turns(paragraphs)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _extract_turns(self, paragraphs: List[str]) -> List[Turn]:
        turns: List[Turn] = []
        current_speaker: str | None = None
        current_role: str | None = None
        content_lines: List[str] = []

        # Flatten paragraphs into individual lines.
        # Some transcripts embed the speaker header and content in the same
        # paragraph, separated by a newline character (e.g. "Irene Veng   0:03\nHello.").
        # Split each paragraph on newlines so we can process line-by-line.
        lines: List[str] = []
        for raw in paragraphs:
            for sub in raw.split("\n"):
                sub = sub.strip()
                if sub:
                    lines.append(sub)

        for line in lines:
            # Check if this line is a speaker header
            speaker, _ = self._match_header(line)
            if speaker is not None:
                # Flush previous turn
                if current_speaker is not None:
                    turn = self._make_turn(current_speaker, current_role, content_lines)
                    if turn is not None:
                        turns.append(turn)
                current_speaker = speaker
                current_role = self._assign_role(speaker)
                content_lines = []
            else:
                # Content line — skip metadata
                if current_speaker is not None and not _METADATA_PATTERNS.search(line):
                    content_lines.append(line)

        # Flush last turn
        if current_speaker is not None:
            turn = self._make_turn(current_speaker, current_role, content_lines)
            if turn is not None:
                turns.append(turn)

        return turns

    def _match_header(self, line: str):
        """Return (speaker_name, timestamp) if *line* is a speaker header, else (None, None)."""
        m = _HEADER_RE.match(line)
        if not m:
            return None, None
        candidate = m.group("name").strip()
        # Only accept if the candidate matches a known speaker
        for speaker in self._all_speakers:
            if candidate == speaker:
                return speaker, m.group("ts")
        return None, None

    def _assign_role(self, speaker: str) -> str:
        if speaker == self.student_name:
            return "user"
        return "assistant"

    def _make_turn(self, speaker: str, role: str, lines: List[str]) -> Turn | None:
        text = " ".join(lines).strip()
        if not text:
            return None
        return Turn(speaker=speaker, role=role, text=text)
