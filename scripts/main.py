"""
main.py — CLI entry point for the transcript → SFT JSONL pipeline.

Usage
-----
# Basic (overwrites train.jsonl)
python main.py -i meeting.docx -s "Yanwen Wang" -m "Irene Veng"

# Append new transcript to existing dataset
python main.py -i meeting_feb.docx -s "Yanwen Wang" -m "Irene Veng" --append

# Multiple mentors, custom output, show samples
python main.py -i transcript.docx -s "Yanwen Wang" -m "Irene Veng,Michael Chen" \\
    -o my_data.jsonl --verbose --show_samples

# Batch (shell)
for f in transcripts/*.docx; do
    python main.py -i "$f" -s "Yanwen Wang" -m "Irene Veng" -o train.jsonl --append
done
"""
import argparse
import json
import sys
from pathlib import Path

# Allow running as  python scripts/main.py  from the project root
# or as  python main.py  from inside scripts/
_HERE = Path(__file__).parent          # .../scripts/
_ROOT = _HERE.parent                   # project root
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.parse_docx import TranscriptParser
from scripts.text_cleaner import TextCleaner
from scripts.dialogue_builder import DialogueBuilder
from scripts.sft_formatter import SFTFormatter


def _parse_args():
    p = argparse.ArgumentParser(
        description="Convert a meeting transcript (.docx) into a Hugging Face SFT JSONL dataset."
    )
    p.add_argument("--input_file", "-i", required=True, help="Path to .docx transcript")
    p.add_argument("--student_name", "-s", required=True, help="Exact student speaker name")
    p.add_argument(
        "--mentor_names",
        "-m",
        required=True,
        help="Comma-separated mentor speaker name(s)",
    )
    p.add_argument(
        "--output_file",
        "-o",
        default="train.jsonl",
        help="Output JSONL path (default: train.jsonl)",
    )
    p.add_argument(
        "--append",
        action="store_true",
        default=False,
        help="Append to existing output file instead of overwriting",
    )
    p.add_argument(
        "--system_prompt",
        default=None,
        help="Custom system prompt. Omit to use the built-in mentor prompt.",
    )
    p.add_argument(
        "--remove_fillers",
        default="true",
        choices=["true", "false"],
        help="Remove filler words (um, uh, like, …). Default: true",
    )
    p.add_argument(
        "--context_window",
        type=int,
        default=0,
        help="Number of previous turn-pairs to include as context. Default: 0",
    )
    p.add_argument(
        "--min_length",
        type=int,
        default=5,
        help="Minimum character count per turn after cleaning. Default: 5",
    )
    p.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        default=False,
        help="Print detailed processing information",
    )
    p.add_argument(
        "--show_samples",
        action="store_true",
        default=False,
        help="Print the first 3 generated examples",
    )
    return p.parse_args()


def main():
    args = _parse_args()

    input_path = Path(args.input_file)
    output_path = Path(args.output_file)
    mentor_names = [n.strip() for n in args.mentor_names.split(",") if n.strip()]
    remove_fillers = args.remove_fillers.lower() == "true"

    print(f"\n{'='*60}")
    print("  Transcript → SFT JSONL Converter")
    print(f"{'='*60}")
    print(f"  Input  : {input_path}")
    print(f"  Output : {output_path}  ({'append' if args.append else 'overwrite'})")
    print(f"  Student: {args.student_name}")
    print(f"  Mentor : {', '.join(mentor_names)}")
    print(f"  Fillers: {'remove' if remove_fillers else 'keep'}")
    if args.context_window:
        print(f"  Context: {args.context_window} previous pair(s)")
    print()

    # ── 1. Parse ──────────────────────────────────────────────────────
    print("[1/4] Parsing transcript…")
    parser = TranscriptParser(
        student_name=args.student_name,
        mentor_names=mentor_names,
    )
    try:
        turns = parser.parse(input_path)
    except FileNotFoundError as e:
        print(f"  ✗ {e}")
        sys.exit(1)

    print(f"  ✓ {len(turns)} turns extracted")
    if args.verbose:
        role_counts = {}
        for t in turns:
            role_counts[t.role] = role_counts.get(t.role, 0) + 1
        for role, count in role_counts.items():
            print(f"     {role}: {count} turns")

    # ── 2. Clean ──────────────────────────────────────────────────────
    print("[2/4] Cleaning text…")
    cleaner = TextCleaner(remove_fillers=remove_fillers)

    # ── 3. Build dialogue examples ────────────────────────────────────
    print("[3/4] Building training examples…")
    builder = DialogueBuilder(
        cleaner=cleaner,
        system_prompt=args.system_prompt,
        context_window=args.context_window,
        min_length=args.min_length,
        verbose=args.verbose,
    )
    examples = builder.build(turns)
    print(f"  ✓ {len(examples)} training examples built")

    if len(examples) == 0:
        print(
            "\n  ⚠ No examples generated.\n"
            "  Check that speaker names match exactly (case-sensitive).\n"
            "  Run with --verbose for details."
        )
        sys.exit(0)

    # ── 4. Write JSONL ────────────────────────────────────────────────
    print("[4/4] Writing JSONL…")
    formatter = SFTFormatter()
    stats = formatter.write(examples, output_path, append=args.append)
    print(f"  ✓ {stats['written']} examples written")
    if stats["skipped"]:
        print(f"  ⚠ {stats['skipped']} examples skipped (missing user/assistant)")
    print(f"  ✓ Total lines in {output_path.name}: {stats['total']}")

    # ── Samples ───────────────────────────────────────────────────────
    if args.show_samples and examples:
        print(f"\n{'─'*60}")
        print("  Sample examples:")
        print(f"{'─'*60}")
        for i, ex in enumerate(examples[:3]):
            print(f"\n  [Example {i + 1}]")
            print(f"  {json.dumps({'messages': ex}, ensure_ascii=False, indent=2)}")

    print(f"\n{'='*60}")
    print("  Done.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
