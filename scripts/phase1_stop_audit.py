"""CPU-only stop audit; fetch only Hub configs and selected vLLM source files.

Run from the repository root with .venv/bin/python scripts/phase1_stop_audit.py.
Sections can be run separately; only this audit's JSON output is updated.
The tokenizer is opened directly from the existing cache, without Hub access.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import textwrap
from types import SimpleNamespace
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/analysis/phase1/stop_audit.json"
CACHE = Path.home() / ".cache/huggingface/hub/models--swiss-ai--Apertus-v1.1-0.5B"
VLLM_TAG = "v0.31.0"
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "repetition_penalty",
                 "presence_penalty", "frequency_penalty", "min_p", "max_new_tokens",
                 "stop_strings", "stop_token_ids")
SOURCE_RANGES = {
    "vllm/entrypoints/llm.py": [(413, 418), (420, 443), (472, 483)],
    "vllm/config/model.py": [(330, 341), (1769, 1859)],
    "vllm/transformers_utils/config.py": [(1245, 1271)],
    "vllm/v1/engine/input_processor.py": [(50, 66), (412, 447)],
    "vllm/renderers/base.py": [(386, 393)],
    "vllm/sampling_params.py": [(226, 280), (709, 737)],
    "vllm/v1/core/sched/utils.py": [(98, 119)],
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_local(path: Path) -> dict:
    raw = path.read_bytes()
    return {"path": str(path), "sha256": sha(raw), "bytes": len(raw),
            "content": json.loads(raw)}


def fetch(url: str) -> dict:
    # No HF library: this cannot discover or download model weights.
    req = urllib.request.Request(url, headers={"User-Agent": "phase1-stop-audit/1"})
    with urllib.request.urlopen(req, timeout=45) as response:
        raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError(f"unexpectedly large metadata/source response: {url}")
        return {"url": url, "resolved_url": response.url, "status": response.status,
                "repo_commit": response.headers.get("x-repo-commit"),
                "etag": response.headers.get("etag"), "sha256": sha(raw),
                "bytes": len(raw), "text": raw.decode("utf-8"),
                "fetched_at_utc": datetime.now(timezone.utc).isoformat()}


def snapshot() -> Path:
    revision = (CACHE / "refs/main").read_text().strip()
    path = CACHE / "snapshots" / revision
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        if not (path / name).is_file():
            raise FileNotFoundError(path / name)
    return path


def eos_ids(value) -> list[int]:
    if isinstance(value, int):
        return [value]
    if isinstance(value, list) and all(isinstance(x, int) for x in value):
        return sorted(set(value))
    raise ValueError(f"missing/invalid EOS: {value!r}")


def audit_configs() -> dict:
    local = read_local(snapshot() / "config.json")
    hubs = {}
    for size in ("0.5B", "1.5B"):
        model = f"swiss-ai/Apertus-v1.1-{size}"
        files = {}
        revision = "main"
        for name in ("config.json", "generation_config.json"):
            item = fetch(f"https://huggingface.co/{model}/resolve/{revision}/{name}")
            item["content"] = json.loads(item.pop("text"))
            if not item["repo_commit"]:
                raise ValueError(f"Hub did not identify revision: {item['url']}")
            # Both config files must describe the same immutable snapshot.
            revision = item["repo_commit"]
            item["immutable_url"] = f"https://huggingface.co/{model}/resolve/{revision}/{name}"
            files[name] = item
        config = files["config.json"]["content"]
        gen = files["generation_config.json"]["content"]
        files["summary"] = {"config_eos_ids": eos_ids(config["eos_token_id"]),
                            "generation_eos_ids": eos_ids(gen["eos_token_id"]),
                            "bos_token_id": config.get("bos_token_id"),
                            "pad_token_id": config.get("pad_token_id"),
                            "sampling_fields_present": {k: gen[k] for k in SAMPLING_KEYS if k in gen}}
        hubs[model] = files
    tok = read_local(snapshot() / "tokenizer_config.json")
    special = {int(k): v["content"] for k, v in tok["content"]["added_tokens_decoder"].items()
               if v.get("special")}
    return {"cached_config": local, "hub": hubs,
            "cached_equals_hub_0_5b": local["sha256"] == hubs["swiss-ai/Apertus-v1.1-0.5B"]["config.json"]["sha256"],
            "tokenizer": {"path": str(snapshot()), "config_sha256": tok["sha256"],
                          "eos_token": tok["content"].get("eos_token"),
                          "bos_token": tok["content"].get("bos_token"),
                          "pad_token": tok["content"].get("pad_token"),
                          "special_token_count": len(special),
                          "first_special_tokens": {str(k): v for k, v in special.items() if k < 61}}}


def audit_vllm() -> dict:
    # Resolve the annotated tag once so source evidence cannot mix moving refs.
    tag = fetch(f"https://api.github.com/repos/vllm-project/vllm/git/ref/tags/{VLLM_TAG}")
    ref = json.loads(tag.pop("text"))["object"]
    while ref["type"] == "tag":
        obj = fetch(ref["url"])
        ref = json.loads(obj["text"])["object"]
    if ref["type"] != "commit":
        raise ValueError(ref)
    commit = ref["sha"]
    files = {}
    for path, ranges in SOURCE_RANGES.items():
        item = fetch(f"https://raw.githubusercontent.com/vllm-project/vllm/{commit}/{path}")
        lines = item.pop("text").splitlines()
        item["line_count"] = len(lines)
        item["excerpts"] = [{"start_line": a, "end_line": b,
                             "github_url": f"https://github.com/vllm-project/vllm/blob/{commit}/{path}#L{a}-L{b}",
                             "lines": lines[a - 1:b]} for a, b in ranges]
        files[path] = item
    return {"tag": VLLM_TAG, "commit": commit, "tag_lookup": tag, "files": files,
            "findings": {
                "generation_config_default": "auto; load from checkpoint path, fallback to model config",
                "offline_default_sampling_params": "used only when generate(sampling_params=None)",
                "explicit_sampling_params": "cloned; temperature/top_p/top_k/repetition_penalty are not overwritten",
                "eos_merge": "tokenizer EOS plus generation_config eos_token_id(s); extra ids union with stop_token_ids unless ignore_eos",
                "stop_strings": "not supplied by this sampler; detokenize=False disallows nonempty stop strings",
                "sampling_effective": {"temperature": 1.0, "top_p": 1.0, "top_k": -1,
                                       "repetition_penalty": 1.0, "max_tokens": 512,
                                       "ignore_eos": False, "stop": [], "stop_token_ids": [],
                                       "primary_eos_token_id": 2, "effective_stop_ids": [2]},
            }}


SENTENCE_END = re.compile(r'''[.!?।॥。！？…][\s"'’”»\)\]\}]*$''')
OTHER_MARKERS = re.compile(r"<\|(?:eot_id|end_of_text|endoftext|im_end|end|eom_id)\|>|\[/?(?:EOS|EOT|SEP)\]", re.I)


def audit_samples() -> dict:
    import os
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from tokenizers import Tokenizer

    snap = snapshot()
    tokenizer = Tokenizer.from_file(str(snap / "tokenizer.json"))
    cfg = json.loads((snap / "tokenizer_config.json").read_text())
    specials = sorted({v["content"] for v in cfg["added_tokens_decoder"].values()
                       if v.get("special") and v["content"]}, key=len, reverse=True)
    pattern = re.compile("|".join(map(re.escape, specials)))
    files, totals, by_model_lang = [], Counter(), {}
    for path in sorted((ROOT / "runs/volume/runs").rglob("samples_*.jsonl")):
        rel = str(path.relative_to(ROOT))
        smoke = "/smoke/" in rel
        model = next((part for part in path.parts if part.startswith("apertus-")), "unknown")
        lang = path.stem.removeprefix("samples_")
        counts, lengths, ending_chars, marker_counts, examples = Counter(), [], Counter(), Counter(), []
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for line_no, raw in enumerate(handle, 1):
                digest.update(raw)
                row = json.loads(raw)
                text = row["continuation"]
                n = len(tokenizer.encode(text, add_special_tokens=False).ids)
                lengths.append(n)
                short = n <= 480  # at least 32 below the main-run 512 cap
                boundary = bool(SENTENCE_END.search(text.rstrip()))
                counts["documents"] += 1
                counts["empty"] += not bool(text.strip())
                counts["short_le_480"] += short
                counts["short_le_480_no_sentence_boundary"] += short and not boundary
                counts["very_short_le_128_no_sentence_boundary"] += n <= 128 and not boundary
                ending_chars[text.rstrip()[-1:] or "<empty>"] += 1
                if short and not boundary and len(examples) < 3:
                    examples.append({"line": line_no, "retokenized_length": n, "ending": text[-100:]})
                for field in ("prefix", "continuation"):
                    hits = Counter(pattern.findall(row[field]))
                    other = Counter(OTHER_MARKERS.findall(row[field]))
                    counts[f"{field}_known_special_string_docs"] += bool(hits)
                    counts[f"{field}_other_stoplike_string_docs"] += bool(other)
                    marker_counts.update({f"{field}:{k}": v for k, v in (hits + other).items()})
        if not lengths:
            raise ValueError(f"empty samples file: {path}")
        entry = {"path": rel, "sha256": digest.hexdigest(), "model": model, "language": lang,
                 "excluded_smoke": smoke, "counts": dict(counts),
                 "retokenized_length": {"min": min(lengths), "max": max(lengths),
                                        "sum": sum(lengths), "mean": sum(lengths) / len(lengths)},
                 "ending_character_counts": dict(ending_chars.most_common()),
                 "marker_occurrences": dict(marker_counts), "short_fragment_examples": examples}
        files.append(entry)
        if not smoke:
            totals.update(counts)
            totals["files"] += 1
            by_model_lang.setdefault(f"{model}/{lang}", Counter()).update(counts)
    return {"method": {"tokenizer_path": str(snap / "tokenizer.json"),
                       "tokenizer_sha256": sha((snap / "tokenizer.json").read_bytes()),
                       "known_special_strings_searched": len(specials),
                       "other_stoplike_pattern": OTHER_MARKERS.pattern,
                       "sentence_boundary_pattern": SENTENCE_END.pattern,
                       "short_max_retokenized_tokens": 480,
                       "very_short_max_retokenized_tokens": 128,
                       "interpretation": "screening only; sentence fragments do not identify a stop id; decoded samples omit special tokens and finish reasons"},
            "totals_excluding_smoke": dict(totals),
            "by_model_language_excluding_smoke": {k: dict(v) for k, v in sorted(by_model_lang.items())},
            "files": files}


def audit_local_context() -> dict:
    paths = ("collapse/sample.py", "collapse/config.py", "collapse/chain.py")
    sources = {}
    for path in paths:
        raw = (ROOT / path).read_bytes()
        sources[path] = {"sha256": sha(raw), "matching_lines": [
            {"line": i, "text": line} for i, line in enumerate(raw.decode().splitlines(), 1)
            if any(x in line for x in ("SamplingParams(", "max_tokens=", "temperature:", "top_p:",
                                      "eos =", "if eos not in o", "o = o +", "skip_special_tokens=True",
                                      "save_pretrained(", "vllm=="))]}
    logs, hits = [], []
    for path in sorted((ROOT / "runs/logs").glob("*.log")):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for i, raw in enumerate(handle, 1):
                digest.update(raw)
                if re.search(rb"generation[ _-]?config", raw, re.I):
                    hits.append({"path": str(path.relative_to(ROOT)), "line": i,
                                 "text": raw.decode(errors="replace").strip()[:500]})
        logs.append({"path": str(path.relative_to(ROOT)), "sha256": digest.hexdigest()})
    checkpoint_configs = [str(p.relative_to(ROOT)) for p in (ROOT / "runs/volume").rglob("generation_config.json")]
    return {"sources": sources, "log_files": logs, "generation_config_log_hits": hits,
            "saved_checkpoint_generation_configs": checkpoint_configs,
            "historical_checkpoint_limitation": "checkpoint configs/weights not fetched; current Hub and cached configs plus save_pretrained code establish expected settings, not byte-level historical checkpoint provenance"}


def validate_and_conclude(result: dict) -> None:
    if not all(k in result for k in ("configs", "vllm", "samples", "local")):
        return
    configs = result["configs"]
    tokenizer = configs["tokenizer"]
    primary = [int(k) for k, v in tokenizer["first_special_tokens"].items()
               if v == tokenizer["eos_token"]]
    assert len(primary) == 1
    producer_stop = eos_ids(configs["cached_config"]["content"]["eos_token_id"])[:1]
    stop_sets = {}
    for model, files in configs["hub"].items():
        assert files["config.json"]["repo_commit"] == files["generation_config.json"]["repo_commit"]
        model_ids = eos_ids(files["config.json"]["content"]["eos_token_id"])
        generation_ids = eos_ids(files["generation_config.json"]["content"]["eos_token_id"])
        effective = sorted(set(primary + generation_ids))
        stop_sets[model] = {"config_eos_ids": model_ids, "vllm_effective_ids": effective,
                            "producer_assumed_ids": model_ids[:1], "same": effective == model_ids[:1]}
    assert configs["cached_equals_hub_0_5b"]
    # Exercise exactly the fetched method, without importing vLLM or any model.
    excerpt = next(e for e in result["vllm"]["files"]["vllm/sampling_params.py"]["excerpts"]
                   if e["start_line"] == 709)
    namespace = {}
    exec("from __future__ import annotations\n" + textwrap.dedent("\n".join(excerpt["lines"])), namespace)
    method = namespace["update_from_generation_config"]
    probes = []
    for extra, ignored in ((False, False), (True, False), (True, True)):
        cfg = {"eos_token_id": [2, 4] if extra else 2,
               "temperature": 0.2, "top_p": 0.4, "top_k": 50, "repetition_penalty": 1.3}
        params = SimpleNamespace(ignore_eos=ignored, _eos_token_id=None,
                                 _all_stop_token_ids={11}, stop_token_ids=[11],
                                 temperature=0.9, top_p=0.95, top_k=-1, repetition_penalty=1.0)
        method(params, cfg, 2)
        actual = {k: getattr(params, k) for k in ("temperature", "top_p", "top_k", "repetition_penalty")}
        assert actual == {"temperature": 0.9, "top_p": 0.95, "top_k": -1, "repetition_penalty": 1.0}
        assert set(params.stop_token_ids) == ({4, 11} if extra and not ignored else {11})
        assert params._eos_token_id == (None if ignored else 2)
        probes.append({"generation_config": cfg, "ignore_eos": ignored,
                       "primary_eos": params._eos_token_id, "extra_stop_ids": sorted(params.stop_token_ids),
                       "sampling_values_preserved": actual, "passed": True})
    samples = result["samples"]
    expected = Counter()
    for entry in samples["files"]:
        if not entry["excluded_smoke"]:
            expected.update(entry["counts"])
            expected["files"] += 1
        assert entry["retokenized_length"]["mean"] == entry["retokenized_length"]["sum"] / entry["counts"]["documents"]
    assert dict(expected) == samples["totals_excluding_smoke"]
    agrees = all(s["same"] for s in stop_sets.values()) and producer_stop == primary
    result["validation"] = {"stop_sets": stop_sets, "source_method_probes": probes,
                            "file_totals_and_means_recomputed": True,
                            "cached_producer_stop_ids": producer_stop}
    result["verdict"] = {"same_stop_sets": agrees,
                         "one_line": ("SAME: vLLM and produce() both stop on {2}; no additional EOS or sampling-default override affects existing numbers."
                                      if agrees else "DIFFERENT: inspect validation.stop_sets before interpreting capping/stopping estimates."),
                         "numbers_requiring_correction_due_to_stop_set": [] if agrees else ["capping and stopping-hazard estimates"],
                         "remaining_limitations": ["main-run checkpoint configs and raw sampled ids/finish reasons are not locally saved",
                                                   "skip_special_tokens=True makes the text-only special-token screen incomplete",
                                                   "cap-induced EOS labels and decode/re-encode length uncertainty remain separate issues"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=("all", "configs", "vllm", "samples", "local"), default="all")
    args = parser.parse_args()
    result = json.loads(OUT.read_text()) if OUT.exists() else {"schema_version": 1}
    functions = {"configs": audit_configs, "vllm": audit_vllm, "samples": audit_samples,
                 "local": audit_local_context}
    for section, function in functions.items():
        if args.section in ("all", section):
            print(f"auditing {section}", flush=True)
            result[section] = function()
    validate_and_conclude(result)
    result["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
