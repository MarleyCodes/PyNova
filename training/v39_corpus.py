"""v0.39: audit and re-split ALL locally curated DR.Kernel/Sakana records.

CPU-only. All external code is inert text and is NEVER imported or executed.
Conservative group-based splitting prevents identical reference-task hashes,
exactly repeated prompts/answers and detected high-similarity prompts from
crossing train/validation/test. This is NOT a proof of semantic non-overlap.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from autokernel.data_curation import SOURCES
from training.v34_sft_train import code_only, normalize

VERSION = "v39_full_corpus_group_split_v1"
MAX_JSONL_BYTES = 2_000_000_000
MAX_POSTING_VISITS = 12_000_000
POSTING_VISITS_PER_PROMPT = 1500
PROGRESS_INTERVAL = 1000
SPLITS = ("train", "validation", "test")
TOKEN = re.compile(r"[a-z][a-z0-9_]*|\d+", re.I)
SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def _read(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing regular file or symlink: " + str(path))
    return path.read_bytes()


def _json_object(path):
    data = json.loads(_read(path))
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object: " + str(path))
    return data


def _text(value):
    return " ".join(value.replace("\r\n", "\n").lower().split()) if isinstance(value, str) else ""


def _prompt_features(normalized):
    words = TOKEN.findall(normalized)
    if len(words) < 24:
        return len(words), frozenset()
    shingles = frozenset(" ".join(words[i:i + 5]) for i in range(len(words) - 4))
    return len(words), shingles


def _progress(callback, label, done, total):
    if callback is not None and (done == total or done % PROGRESS_INTERVAL == 0):
        callback(f"{label}: {done:,}/{total:,} rows")


def _cli_progress(message):
    print(message, file=sys.stderr, flush=True)


def _near_groups(rows, uf, threshold, stats, progress):
    # Cache one feature set per normalized prompt. Coalesce identical features
    # within a source before indexing so repeated prompts cannot flood postings.
    prompt_cache = {}
    features = {}
    for i, row in enumerate(rows):
        prompt = _text(row["messages"][0]["content"])
        if prompt not in prompt_cache:
            prompt_cache[prompt] = _prompt_features(prompt)
        words, shingles = prompt_cache[prompt]
        if len(shingles) >= 12:
            key = (row["source"], words, shingles)
            if key in features:
                if uf.union(i, features[key]):
                    stats["near_duplicate_group_joins"] += 1
            else:
                features[key] = i
        _progress(progress, "Cache prompt features", i + 1, len(rows))

    # Use four 16-bit SimHash bands to screen candidates. Check real Jaccard
    # only once per pair, even when the pair shares several bands.
    width = max((len(key[2]).bit_length() for key in features), default=1)
    # Pack 64 independent vote counters into an integer. Each lane is wide
    # enough to sum one vote per shingle without carrying into the next lane.
    byte_votes = [
        sum(((byte >> bit) & 1) << (bit * width) for bit in range(8))
        for byte in range(256)
    ]
    hash_cache = {}
    posting_budget = min(MAX_POSTING_VISITS, POSTING_VISITS_PER_PROMPT * len(features))
    max_difference_ratio = (1 - threshold) / (1 + threshold)
    mask = (1 << width) - 1
    postings = defaultdict(list)
    indexed = {}
    visits = 0
    comparisons = 0
    for done, ((source, words, shingles), i) in enumerate(features.items(), 1):
        size = len(shingles)
        votes = 0
        fingerprint = 0
        for shingle in shingles:
            if shingle not in hash_cache:
                hashed = hashlib.blake2b(shingle.encode("utf8"), digest_size=8).digest()
                packed_votes = sum(byte_votes[byte] << (offset * 8 * width)
                                   for offset, byte in enumerate(hashed))
                slot = int.from_bytes(hashed[:2], "little") % 8192
                hash_cache[shingle] = packed_votes, slot
            packed_votes, slot = hash_cache[shingle]
            votes += packed_votes
            fingerprint |= 1 << slot
        signature = sum(1 << bit for bit in range(64)
                        if ((votes >> (bit * width)) & mask) > size // 2)
        keys = [(source, band, (signature >> (16 * band)) & 65535)
                for band in range(4)]
        candidates = set()
        for key in keys:
            bucket = postings[key]
            visits += len(bucket)
            if visits > posting_budget:
                raise ValueError("Near-duplicate posting budget exceeded; "
                                 "no leakage-controlled split was produced")
            candidates.update(bucket)
        for j in candidates:
            if uf.find(i) == uf.find(j):
                continue
            other_words, other, other_fingerprint = indexed[j]
            other_size = len(other)
            if (min(words, other_words) / max(words, other_words) < .75
                    or min(size, other_size) / max(size, other_size) < threshold):
                continue
            # Each differing bit requires at least one differing shingle.
            # Hash collisions only lower this bound on symmetric difference.
            if ((fingerprint ^ other_fingerprint).bit_count()
                    > (size + other_size) * max_difference_ratio + 1):
                continue
            comparisons += 1
            overlap = len(shingles & other)
            if overlap / (size + other_size - overlap) >= threshold and uf.union(i, j):
                stats["near_duplicate_group_joins"] += 1
        indexed[i] = (words, shingles, fingerprint)
        for key in keys:
            postings[key].append(i)
        _progress(progress, "Check near duplicates", done, len(features))

    stats["near_candidate_posting_visits"] = visits
    stats["near_candidate_pairs_checked"] = comparisons


def _family(prompt):
    text = _text(prompt)
    groups = (
        ("attention", r"\b(attention|transformer|flash.attn)\b"),
        ("convolution", r"\b(conv[123]d|convolution)\b"),
        ("matmul", r"\b(matmul|matrix multiply|gemm|torch\.mm|torch\.bmm)\b"),
        ("normalization", r"\b(softmax|layer.norm|batch.norm|rms.norm|normalize)\b"),
        ("reduction", r"\b(reduce|reduction|sum\(|mean\(|max\(|min\()\b"),
        ("fusion", r"\b(fus(ed|ion)|residual|bias.gelu)\b"),
        ("elementwise", r"\b(relu|sigmoid|tanh|silu|gelu|elementwise)\b"),
    )
    for family, pattern in groups:
        if re.search(pattern, text):
            return family
    return "other_or_unclassified"


class UnionFind:
    def __init__(self, count):
        self.parent = list(range(count))
        self.rank = [0]*count

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a, b):
        a,b = self.find(a), self.find(b)
        if a == b:
            return False
        if self.rank[a] < self.rank[b]:
            a,b = b,a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1
        return True


def _iterate(path):
    if path.stat().st_size > MAX_JSONL_BYTES:
        raise ValueError("Input exceeds 2 GB read cap; audit in shards")
    with path.open("rb") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            if len(raw) > 8_388_608:
                raise ValueError(f"Oversize JSONL line at {path}:{line_number}")
            try:
                row = json.loads(raw)
            except (UnicodeDecodeError, ValueError) as exc:
                raise ValueError(f"Malformed row at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Non-object row at {path}:{line_number}")
            yield row


def _audit_input(source):
    source = Path(source)
    manifest = _json_object(source/"manifest.json")
    if manifest.get("version") != "autokernel_curated_sft_v1":
        raise ValueError("Unsupported input manifest version")
    if manifest.get("performance_reward_eligible") is not False:
        raise ValueError("External dataset is not an independently verified GPU reward source")
    rows = []
    groups = {}
    for partition in SPLITS:
        part = manifest.get("splits",{}).get(partition)
        path = source/(partition+".jsonl")
        if not isinstance(part,dict) or digest(_read(path)) != part.get("sha256"):
            raise ValueError("Original manifest SHA mismatch: "+partition)
        group_count = set()
        local_count = 0
        for row in _iterate(path):
            local_count += 1
            group = row.get("task_group_id")
            if not isinstance(group, str) or not SHA256.fullmatch(group):
                raise ValueError("Invalid task group hash in "+partition)
            group_count.add(group)
            if row.get("source") not in SOURCES:
                raise ValueError("Unknown upstream record source")
            if (not isinstance(row.get("messages"), list)
                    or len(row["messages"]) < 2
                    or row["messages"][0].get("role") != "user"
                    or row["messages"][-1].get("role") != "assistant"
                    or not isinstance(row["messages"][0].get("content"), str)
                    or not isinstance(row["messages"][-1].get("content"), str)):
                raise ValueError("Malformed source conversation")
            rows.append(row)
        if local_count != part.get("examples") or len(group_count) != part.get("task_groups"):
            raise ValueError("Original manifest record/group counts disagree: "+partition)
        groups[partition] = group_count
    if any(groups[a]&groups[b] for i,a in enumerate(SPLITS) for b in SPLITS[i+1:]):
        raise ValueError("Original split already leaks exact reference task groups")
    return manifest,rows


def analyze(source, *, seed=20261111, near_threshold=0.90, progress=None):
    if not .80 <= near_threshold <= 1.0:
        raise ValueError("Near-duplicate Jaccard threshold must be 0.80-1")
    if progress is not None:
        progress("Verify source manifest and split hashes")
    manifest, rows = _audit_input(source)
    stats=Counter()
    family_counts=defaultdict(Counter)
    for done, row in enumerate(rows, 1):
        src=row["source"]
        stats["raw_records"] += 1
        stats["source:"+src] += 1
        code=row["messages"][-1]["content"]
        user=row["messages"][0]["content"]
        family=_family(user)
        family_counts[src][family] += 1
        if src == "drkernel":
            result, status=normalize(row,min_gain=1.0)
            stats["drkernel_sft:"+status] += 1
            if code_only(code) is not None:
                stats["drkernel_parseable_triton"] += 1
            if isinstance(row.get("original_python_code"),str):
                stats["drkernel_reference_text_explicitly_retained"] += 1
        else:
            stats["sakana_cuda_cpp_records"] += 1
        if row.get("metadata",{}).get("local_correctness_verified") is True:
            stats["locally_verified_records"] += 1

        _progress(progress, "Audit source records", done, len(rows))

    uf = UnionFind(len(rows))
    seen={}
    for i,row in enumerate(rows):
        prompt = row["messages"][0]["content"]
        answer = row["messages"][-1]["content"]
        keys = [("reference_group",row["task_group_id"]),
                ("prompt",digest(_text(prompt).encode("utf8")))]
        answer = _text(answer)
        if len(answer) >= 120:
            keys.append(("answer", digest(answer.encode("utf8"))))
        for key in keys:
            if key in seen:
                if uf.union(i,seen[key]):
                    stats["exact_group_joins"]+=1
            else:
                seen[key]=i

    _near_groups(rows, uf, near_threshold, stats, progress)

    components=defaultdict(list)
    for i in range(len(rows)):
        components[uf.find(i)].append(i)
    result={part:[] for part in SPLITS}
    for group_rows in components.values():
        # Stable identity independent of input row ordering and group traversal.
        keys=sorted(rows[i]["task_group_id"] for i in group_rows)
        key=digest("|".join(keys).encode("utf8"))
        fraction=int(digest(f"{seed}:{key}".encode("utf8"))[:16],16)/2**64
        partition="train" if fraction<.85 else ("validation" if fraction<.95 else "test")
        result[partition].extend(rows[i] for i in group_rows)

    summary={
        "version":VERSION,
        "seed":seed,
        "source_manifest_sha256":digest(_read(Path(source)/"manifest.json")),
        "source_revisions":manifest.get("source_revisions",{}),
        "source_license_claims":manifest.get("source_license_claims",{}),
        "source_counts":manifest.get("source_counts",{}),
        "original_retained":manifest.get("retained_after_dedup_and_cap"),
        "verified_source_record_count":len(rows),
        "unique_original_reference_task_groups":len(
            {r["task_group_id"] for r in rows}),
        "conservative_connected_task_groups":len(components),
        "split_strategy":"group_union_reference_hash_exact_prompt_answer_plus_approx_near_cached_v2",
        "approximate_near_duplicate_detection":True,
        "near_prompt_jaccard_threshold":near_threshold,
        "near_candidate_strategy":"same_source_four_16_bit_simhash_bands",
        "near_candidate_posting_budget_per_unique_feature":POSTING_VISITS_PER_PROMPT,
        "split_ratios_target":{"train":0.85,"validation":0.10,"test":0.05},
        "quality_counts":dict(sorted(stats.items())),
        "family_counts":{k:dict(sorted(v.items())) for k,v in family_counts.items()},
        "reference_implementation_availability":{
            "reference_hash_from_original_python_code":"present_in_task_group_id",
            "original_python_code_text":"NOT_RETAINED_IN_V34_CURATED_JSONL",
            "reference_code_executable_in_v39":"NO",
            "user_prompts_may_describe_reference":"NOT_VERIFIED",
        },
        "correctness_verification":"NONE_LOCAL",
        "gpu_performance_verification":"NONE_LOCAL",
        "source_reported_speedups":"UNVERIFIED",
        "training_ready_without_license_source_review":False,
        "limitations":[
            "Task-group and approximate text similarity are not semantic equivalence proofs.",
            "Original v0.34 curated records omit original_python_code reference bodies.",
            "Benchmark or upstream training leakage beyond downloaded rows cannot be excluded.",
            "Reported speedups and correctness have not been independently checked on RTX 5080.",
            "Source license and attribution claims require operator verification.",
        ],
    }
    return summary,result


def prepare(source, output, *, seed=20261111, near_threshold=0.90, progress=None):
    output=Path(output)
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Output must be a new directory with an existing parent")
    audit,partitions=analyze(source, seed=seed, near_threshold=near_threshold, progress=progress)
    if sum(len(v) for v in partitions.values())!=audit["verified_source_record_count"]:
        raise AssertionError("Lost or duplicated rows")
    # Exact group and prompt overlap are impossible under connected partitioning.
    for key_getter in (
            lambda r:r["task_group_id"],
            lambda r:digest(_text(r["messages"][0]["content"]).encode("utf8"))):
        groups={p:{key_getter(row) for row in partitions[p]} for p in SPLITS}
        if any(groups[a]&groups[b] for i,a in enumerate(SPLITS)
               for b in SPLITS[i+1:]):
            raise AssertionError("Exact task or prompt leakage after resplitting")
    if progress is not None:
        progress("Write grouped train, validation and test splits")
    output.mkdir(exist_ok=False)
    split_stats={}
    for partition in SPLITS:
        records=partitions[partition]
        file=output/(partition+".jsonl")
        with file.open("x",encoding="utf8") as handle:
            for row in records:
                handle.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
        split_stats[partition]={
            "examples":len(records),
            "task_groups":len({r["task_group_id"] for r in records}),
            "sources":dict(Counter(r["source"] for r in records)),
            "drkernel_sft_eligible":sum(
                normalize(r,min_gain=1.0)[0] is not None
                for r in records if r["source"]=="drkernel"),
            "sha256":digest(file.read_bytes()),
        }
    audit["splits"]=split_stats
    audit["prepared_utc"]=datetime.now(timezone.utc).isoformat()
    (output/"manifest.json").write_text(
        json.dumps(audit,indent=2,sort_keys=True,allow_nan=False)+"\n",
        encoding="utf8")
    return audit


def verify(output):
    output=Path(output)
    manifest=_json_object(output/"manifest.json")
    if manifest.get("version")!=VERSION:
        raise ValueError("Wrong prepared dataset version")
    seen={}
    counts=0
    for part in SPLITS:
        metadata=manifest["splits"][part]
        source=output/(part+".jsonl")
        if digest(_read(source))!=metadata["sha256"]:
            raise ValueError("Dataset hash changed after split: "+part)
        rows=list(_iterate(source))
        if len(rows)!=metadata["examples"]:
            raise ValueError("Dataset count changed")
        for row in rows:
            key=row["task_group_id"]
            if key in seen and seen[key]!=part:
                raise ValueError("Cross-partition task group leakage")
            seen[key]=part
        counts+=len(rows)
    if counts!=manifest["verified_source_record_count"]:
        raise ValueError("Record loss after split")
    return manifest


def discover():
    """Locate the ignored downloaded corpus across Git worktrees.

    Git worktrees share tracked source but NOT ignored training/datasets/.
    The original v0.34 download can therefore live in an older sibling
    worktree rather than the new v0.39 worktree. Never silently fall back
    to a smoke-test dataset.
    """
    roots = {Path.cwd()}
    try:
        worktrees = subprocess.run(
            ["git", "worktree", "list", "--porcelain", "-z"],
            capture_output=True, check=True, timeout=5,
        )
        roots.update(Path(entry[9:].decode("utf8")) for entry in worktrees.stdout.split(b"\0")
                     if entry.startswith(b"worktree "))
    except (OSError, subprocess.SubprocessError, UnicodeError):
        pass
    candidates = [manifest for root in roots for manifest in
                  (root / "training/datasets").glob("v34---full-*/manifest.json")]
    sibling_projects=Path.home()/"projects"
    if sibling_projects.is_dir():
        candidates.extend(
            sibling_projects.glob(
                "autokernel*/training/datasets/v34---full-*/manifest.json"))
    candidates=[x for x in candidates if x.is_file() and
                not x.is_symlink() and not x.parent.is_symlink()]
    if not candidates:
        raise ValueError("Full v0.34 curated dataset missing in current "
                         "worktree and ~/projects/autokernel*/training/datasets/. "
                         "Use --source /absolute/path/to/v34---full-* "
                         "or run bash scripts/v34_curate_data.sh --full.")
    newest=max(candidates,key=lambda p:(p.stat().st_mtime, str(p)))
    _cli_progress(f"Selected original local full corpus: {newest.parent.resolve()}")
    return newest.parent.resolve()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("audit","prepare","verify"))
    p.add_argument("--source",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--seed",type=int,default=20261111)
    p.add_argument("--near-threshold",type=float,default=0.90)
    a=p.parse_args(argv)
    if a.command=="verify":
        if a.output is None: p.error("--output required")
        report=verify(a.output)
    else:
        source=a.source or discover()
        if a.command=="audit":
            report,_=analyze(source,seed=a.seed,near_threshold=a.near_threshold, progress=_cli_progress)
        else:
            if a.output is None: p.error("--output required")
            report=prepare(source,a.output,seed=a.seed,
                           near_threshold=a.near_threshold, progress=_cli_progress)
    print(json.dumps(report,indent=2,sort_keys=True))
    if a.command!="verify":
        print("NOTE: Upstream reference Python bodies were not retained "
              "in v0.34 JSONL; no GPU correctness tests are derivable "
              "from this corpus alone.",file=sys.stderr,flush=True)


if __name__=="__main__":
    main()
