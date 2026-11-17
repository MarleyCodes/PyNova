"""Conservative read-only token-shingle near-overlap screen for Dr. Kernel splits.

Secondary heuristic to v49's alpha-renamed exact AST screen. This finds some
renamings and locally edited/rearranged code, but does NOT prove program
equivalence, capture model checkpoint exposure, or certify uncontaminated data.
No source execution, split changes, curation, candidate imports, model calls,
SFT, rewards, or label promotion.

Implementation indexes only less-common held-out token 7-grams; compares
train->validation/test and validation->test by exact hashed shingle Jaccard.
High-frequency boilerplate and very short snippets are excluded from retrieval
and counted. Results are candidates for manual review, not exclusions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import keyword
from pathlib import Path
import tokenize

from training.v49_alpha_ast_overlap import (
    MAX_BYTES, PINNED_RECOVERED_SHA256, SPLITS, sha,
)

SCHEMA = "v50_readonly_cross_split_token_shingle_screen_v1"
K = 7
MIN_SHINGLES = 12
MIN_SHARED_RARE = 5
JACCARD_THRESHOLD = 0.75
MAX_HELDOUT_POSTING = 64
MAX_REPORT = 100


def tokens(source: str):
    """Syntactic token sequence: ignore layout/comments, preserve API attributes.

    Coalesce local variable names for rename tolerance. Preserve Python keywords,
    common library namespace names and attribute names. Keep exact numeric
    literals and punctuation; string content is generalized. Not an oracle.
    """
    result = []
    last = None
    discard = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE,
               tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER,
               tokenize.ENCODING}
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type in discard:
            continue
        if tok.type == tokenize.NAME:
            if last == ".":
                value = "attr:" + tok.string
            elif keyword.iskeyword(tok.string):
                value = "kw:" + tok.string
            elif tok.string in {"torch", "triton", "tl", "nn", "F", "math"}:
                value = "lib:" + tok.string
            else:
                value = "identifier"
        elif tok.type == tokenize.STRING:
            value = "string_literal"
        elif tok.type == tokenize.NUMBER:
            value = "num:" + tok.string
        else:
            value = tok.string
        result.append(value)
        last = tok.string
    return result


def shingles(source: str):
    stream = tokens(source)
    if len(stream) < K:
        return set()
    # Stable, low-memory digests of token sequences (not collision-proof).
    return {
        hashlib.blake2b("\x1f".join(stream[i:i+K]).encode("utf-8"),
                        digest_size=12).digest()
        for i in range(len(stream)-K+1)
    }


def references(path: Path, expected_sha256=PINNED_RECOVERED_SHA256):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError("Missing, symlinked or oversized recovered references")
    data = path.read_bytes()
    if sha(data) != expected_sha256:
        raise ValueError("Recovered corpus SHA-256 differs from pinned original")
    rows = []
    seen = set()
    for n, line in enumerate(data.splitlines(), 1):
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"Nonobject recovered reference at line {n}")
        uid = row.get("upstream_id")
        split = row.get("split")
        source = row.get("python_reference_text")
        source_sha = row.get("source_reference_sha256")
        if (not isinstance(uid, str) or not uid or uid in seen
                or split not in SPLITS or not isinstance(source, str)
                or not isinstance(source_sha, str)
                or sha(source.encode("utf-8")) != source_sha):
            raise ValueError(f"Reference identity mismatch at line {n}")
        seen.add(uid)
        rows.append((uid, split, source, source_sha))
    return rows, sha(data)


def scan(path: Path, *, expected_sha256=PINNED_RECOVERED_SHA256,
         min_similarity=JACCARD_THRESHOLD, max_report=MAX_REPORT):
    if (not isinstance(min_similarity, (int, float))
            or isinstance(min_similarity, bool)
            or not 0 < min_similarity <= 1):
        raise ValueError("min_similarity must be a fraction in (0,1]")
    if type(max_report) is not int or max_report < 0:
        raise ValueError("max_report must be nonnegative")
    rows, source_sha = references(path, expected_sha256)
    # Only held-out records need persistent shingle sets; train is streamed.
    heldout = {}
    parse_errors = []
    short = []
    counts = Counter(split for _, split, _, _ in rows)
    for uid, split, source, source_ref in rows:
        if split == "train":
            continue
        try:
            grams = shingles(source)
        except (tokenize.TokenError, IndentationError, SyntaxError,
                UnicodeError, RecursionError, ValueError) as err:
            parse_errors.append({"task_id": uid, "split": split,
                                 "error_type": type(err).__name__})
            continue
        if len(grams) < MIN_SHINGLES:
            short.append({"task_id": uid, "split": split, "n_shingles": len(grams)})
        else:
            heldout[uid] = {"split": split, "source_sha256": source_ref,
                            "grams": grams}

    posting = defaultdict(list)
    for uid, item in heldout.items():
        for gram in item["grams"]:
            posting[gram].append(uid)
    high_freq = {g for g, ids in posting.items() if len(ids) > MAX_HELDOUT_POSTING}
    for gram in high_freq:
        del posting[gram]

    hits = []
    compared = set()
    candidates_tested = 0
    train_short = 0
    for uid, split, source, source_ref in rows:
        if split == "test":
            continue
        try:
            grams = shingles(source)
        except (tokenize.TokenError, IndentationError, SyntaxError,
                UnicodeError, RecursionError, ValueError) as err:
            parse_errors.append({"task_id": uid, "split": split,
                                 "error_type": type(err).__name__})
            continue
        if len(grams) < MIN_SHINGLES:
            if split == "train":
                train_short += 1
            continue
        possible = Counter()
        for gram in grams:
            for other in posting.get(gram, ()):
                if (split == "train" and heldout[other]["split"] in ("validation", "test")
                        or split == "validation" and heldout[other]["split"] == "test"):
                    possible[other] += 1
        for other, rare_overlap in possible.items():
            if rare_overlap < MIN_SHARED_RARE:
                continue
            key = (uid, other)
            if key in compared:
                continue
            compared.add(key)
            candidates_tested += 1
            second = heldout[other]
            common = len(grams & second["grams"])
            combined = len(grams) + len(second["grams"]) - common
            similarity = common / combined if combined else 0
            if similarity >= min_similarity:
                hits.append({
                    "first_id": uid, "first_split": split,
                    "first_source_sha256": source_ref,
                    "second_id": other, "second_split": second["split"],
                    "second_source_sha256": second["source_sha256"],
                    "token_shingle_jaccard": round(similarity, 6),
                    "shared_token_shingles": common,
                    "first_token_shingles": len(grams),
                    "second_token_shingles": len(second["grams"]),
                    "shared_rare_shingles": rare_overlap,
                })
    hits.sort(key=lambda z: (-z["token_shingle_jaccard"],
                             z["first_id"], z["second_id"]))
    return {
        "schema_version": SCHEMA,
        "source_sha256": source_sha,
        "records": len(rows),
        "split_counts": dict(sorted(counts.items())),
        "n_heldout_indexed": len(heldout),
        "n_heldout_short": len(short),
        "n_train_short": train_short,
        "n_tokenization_errors": len(parse_errors),
        "tokenization_errors": sorted(parse_errors, key=lambda x: (x["split"], x["task_id"])),
        "short_heldout_examples": sorted(short, key=lambda x: x["task_id"])[:25],
        "n_boilerplate_shingles_ignored": len(high_freq),
        "candidates_retrieved_and_compared": candidates_tested,
        "similar_pairs_count": len(hits),
        "similar_pairs": hits[:max_report],
        "similar_pairs_truncated": len(hits) > max_report,
        "parameters": {
            "k": K, "min_shingles": MIN_SHINGLES,
            "min_shared_rare": MIN_SHARED_RARE,
            "max_heldout_posting": MAX_HELDOUT_POSTING,
            "token_shingle_jaccard_threshold": min_similarity,
        },
        "generated_code_executed": False,
        "holdouts_modified": False,
        "training_eligible": False,
        "limitations": [
            "Heuristic lexical similarity only; manual review required for all candidate pairs",
            "A nonmatch cannot establish semantic dissimilarity or clean generalization",
            "High-frequency shingles excluded; short or tokenization-error cases not screened fully",
            "Names, comments, indentation, strings normalized; false positives and false negatives possible",
            "Token order, numeric literals and operation syntax remain substantial discriminators",
            "No model pretraining/cudaLLM exposure assessment; checkpoint contamination remains unknown",
            "No automated curation, split reassignment or training label promotion",
        ],
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True,
                   help="NEW JSON review report path; never overwrite")
    p.add_argument("--min-similarity", type=float, default=JACCARD_THRESHOLD)
    p.add_argument("--max-report", type=int, default=MAX_REPORT)
    args = p.parse_args(argv)
    if args.output.is_symlink() or args.output.exists() or not args.output.parent.is_dir():
        p.error("Output must be a NEW file within an existing directory")
    report = scan(args.references, min_similarity=args.min_similarity,
                  max_report=args.max_report)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    print(json.dumps({
        k: v for k, v in report.items()
        if k not in ("similar_pairs", "tokenization_errors", "short_heldout_examples",
                     "limitations")
    }, indent=2, sort_keys=True))
    print(f"Full report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
