#!/usr/bin/env python3
"""
Preprocess code benchmarks into verl parquet format for POPD-TOPD OPD training.

Expects HuggingFace datasets downloaded locally under datasets/code_task/:

  LiveCodeBench:  https://huggingface.co/datasets/livecodebench/code_generation_lite
    -> datasets/code_task/livecodebench/code_generation_lite

  HumanEval:      https://huggingface.co/datasets/openai/openai_humaneval
    -> datasets/code_task/openai/openai_humaneval
    Fields: task_id, prompt, canonical_solution, test, entry_point (test split, 164 rows)

  Eurus-2 RL:     https://huggingface.co/datasets/PRIME-RL/Eurus-2-RL-Data
    -> datasets/code_task/PRIME-RL/Eurus-2-RL-Data
    Code subset: ability=="code" (~25k train / 1k validation), stdin/stdout tests

Download examples::

  huggingface-cli download livecodebench/code_generation_lite --repo-type dataset \\
      --local-dir datasets/code_task/livecodebench/code_generation_lite
  huggingface-cli download openai/openai_humaneval --repo-type dataset \\
      --local-dir datasets/code_task/openai/openai_humaneval
  huggingface-cli download PRIME-RL/Eurus-2-RL-Data --repo-type dataset \\
      --local-dir datasets/code_task/PRIME-RL/Eurus-2-RL-Data

Outputs (under --output-dir, default ``datasets``):
  datasets/eurus2-code-train.parquet
  datasets/code/{LCB_v6,HumanEval,Eurus2_code}/test.parquet

Usage:
  cd POPD-TOPD
  python scripts/preprocess_code_datasets.py --data-root datasets/code_task
  TASKS=eurus2,lcb_v6,humaneval bash scripts/run_preprocess_code_datasets.sh
"""

from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import pickle
import zlib

from datasets import Dataset, load_dataset

# Put instructions in an explicit system message so model chat templates (e.g. DeepSeek-R1-Distill)
# do not inject the default math system prompt ("put your final answer within \\boxed{}").
CODE_SYSTEM = (
    "You are a coding expert. You will be given a coding problem, and you need to write a "
    "correct Python program that matches the specification and passes all tests. The time "
    "limit is 1 second. You may start by outlining your thought process. In the end, please "
    "provide the complete code in a ```python ... ``` code block."
)

LCB_TEST_START = "2025-02-01T00:00:00"
LCB_V6_UNTIL = "2025-05-01T00:00:00"

DEFAULT_DATA_ROOT = "datasets/code_task"
DEFAULT_LCB_PATH = "livecodebench/code_generation_lite"
DEFAULT_LCB_HUB_ID = "livecodebench/code_generation_lite"
# LCB v6 eval needs problems after 2025-02-01; release_v5 only goes to ~2025-01.
# SDPO uses HF revision refs/pr/6: https://huggingface.co/datasets/livecodebench/code_generation_lite/discussions/5
DEFAULT_LCB_TEST_REVISION = "refs/pr/6"
DEFAULT_HUMANEVAL_PATH = "openai/openai_humaneval"
DEFAULT_HUMANEVAL_HUB_ID = "openai/openai_humaneval"
DEFAULT_EURUS2_PATH = "PRIME-RL/Eurus-2-RL-Data"
DEFAULT_EURUS2_HUB_ID = "PRIME-RL/Eurus-2-RL-Data"


def _resolve_path(data_root: str, rel_path: str) -> str:
    path = rel_path if os.path.isabs(rel_path) else os.path.join(data_root, rel_path)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Dataset directory not found: {path}")
    return path


def _load_local_dataset(path: str, split: str, config: str | None = None, **extra_kwargs) -> Dataset:
    label = path
    if config:
        label += f" (config={config})"
    if extra_kwargs:
        label += f" ({', '.join(f'{k}={v}' for k, v in extra_kwargs.items())})"
    print(f"Loading local dataset from {label}, split={split}...", flush=True)
    if config:
        ds = load_dataset(path, config, split=split, trust_remote_code=True, **extra_kwargs)
    else:
        ds = load_dataset(path, split=split, trust_remote_code=True, **extra_kwargs)
    print(f"  -> {len(ds)} rows", flush=True)
    return ds


def _load_lcb_dataset(
    lcb_path: str,
    revision: str | None = None,
    hub_fallback: bool = True,
) -> Dataset:
    """Load livecodebench/code_generation_lite from local snapshot or HF hub."""
    kwargs: dict = {}
    if revision:
        kwargs["revision"] = revision

    try:
        return _load_local_dataset(lcb_path, split="test", **kwargs)
    except Exception as local_err:
        if not hub_fallback:
            raise
        print(f"Local LCB load failed ({local_err}), trying HF hub {DEFAULT_LCB_HUB_ID}...", flush=True)
        return _load_local_dataset(DEFAULT_LCB_HUB_ID, split="test", **kwargs)


def _load_local_lcb_jsonl(lcb_path: str, start: str, until: str) -> Dataset | None:
    """Load LCB ``code_generation_lite`` directly from local JSONL shards.

    The HF revision used for LCB v6 (``refs/pr/6``) contains only the JSONL
    problem files (e.g. ``test6.jsonl``) and no dataset loading script, so
    ``datasets.load_dataset(path)`` cannot load that snapshot directly.
    Rows outside ``[start, until)`` are skipped while streaming so that large
    earlier shards are not materialized in memory.
    """
    files = sorted(glob.glob(os.path.join(lcb_path, "test*.jsonl")))
    if not files:
        return None
    rows = []
    total = 0
    for fp in files:
        print(f"Scanning local LCB JSONL {fp}...", flush=True)
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                total += 1
                ex = json.loads(line)
                if start <= ex["contest_date"] < until:
                    rows.append(ex)
    print(f"  -> {len(rows)} / {total} rows in [{start}, {until}) from {len(files)} JSONL file(s)", flush=True)
    return Dataset.from_list(rows) if rows else None


def _load_lcb_v6_source(lcb_path: str, test_revision: str) -> Dataset:
    """Load LCB snapshot that contains 2025-02+ problems for the v6 eval window."""
    try:
        local_jsonl_ds = _load_local_lcb_jsonl(lcb_path, LCB_TEST_START, LCB_V6_UNTIL)
        if local_jsonl_ds is not None:
            print(f"LCB v6 local JSONL candidate {lcb_path}: {len(local_jsonl_ds)} rows in eval window", flush=True)
            return local_jsonl_ds
    except Exception as exc:
        print(f"LCB v6 local JSONL candidate {lcb_path} failed: {exc}", flush=True)

    candidates = [
        (lcb_path, {"revision": test_revision}, False),
        (DEFAULT_LCB_HUB_ID, {"revision": test_revision}, False),
    ]
    last_err: Exception | None = None
    for source, kwargs, hub_fallback in candidates:
        label = f"{source} {kwargs}"
        try:
            ds = _load_lcb_dataset(source, hub_fallback=hub_fallback, **kwargs)
            ds = ds.filter(lambda ex: LCB_TEST_START <= ex["contest_date"] < LCB_V6_UNTIL)
            print(f"LCB v6 candidate {label}: {len(ds)} rows in eval window", flush=True)
            if len(ds) > 0:
                return ds
        except Exception as exc:
            last_err = exc
            print(f"LCB v6 candidate {label} failed: {exc}", flush=True)

    msg = (
        "No LiveCodeBench problems found for LCB v6 window "
        f"({LCB_TEST_START} <= contest_date < {LCB_V6_UNTIL}). "
        f"release_v5 only covers problems up to ~2025-01. "
        f"Re-download with revision {test_revision!r}, e.g.:\n"
        f"  huggingface-cli download {DEFAULT_LCB_HUB_ID} --repo-type dataset "
        f"--revision {test_revision} --local-dir <data_root>/livecodebench/code_generation_lite"
    )
    if last_err is not None:
        msg += f"\nLast load error: {last_err}"
    raise ValueError(msg)


def _load_humaneval_dataset(humaneval_path: str) -> Dataset:
    """Load openai/openai_humaneval (official test split only)."""
    parquet_files = sorted(glob.glob(os.path.join(humaneval_path, "*.parquet")))
    if parquet_files:
        print(f"Loading local HumanEval parquet files: {parquet_files}", flush=True)
        return load_dataset("parquet", data_files=parquet_files, split="train")
    try:
        return _load_local_dataset(humaneval_path, split="test")
    except Exception as local_err:
        print(f"Local HumanEval load failed ({local_err}), trying HF hub {DEFAULT_HUMANEVAL_HUB_ID}...", flush=True)
        return _load_local_dataset(DEFAULT_HUMANEVAL_HUB_ID, split="test")


def _parse_lcb_signature(starter_code: str) -> str:
    return "def " + starter_code.split("def ")[1].split("Input\n")[0].strip()


def _compress_test_cases(test_cases: dict) -> str:
    payload = json.dumps(test_cases)
    return base64.b64encode(zlib.compress(pickle.dumps(payload))).decode("utf-8")


def _load_lcb_private_tests(example: dict, fn_name: str | None) -> list:
    public_tests = json.loads(example["public_test_cases"])
    try:
        private_tests = json.loads(example["private_test_cases"])
    except Exception:
        private_tests = json.loads(
            pickle.loads(zlib.decompress(base64.b64decode(example["private_test_cases"].encode("utf-8"))))
        )
    return public_tests + private_tests


def _build_lcb_prompt(example: dict) -> str:
    problem = example["question_content"]
    if example["starter_code"].strip():
        problem += (
            f"\n\nYour solution should have the following signature: "
            f"```python\n{_parse_lcb_signature(example['starter_code'])}\n```"
        )
    return problem


def _build_lcb_ground_truth(example: dict) -> str:
    metadata = json.loads(example["metadata"]) if example["metadata"].strip() else {}
    fn_name = metadata.get("func_name")
    full_tests = _load_lcb_private_tests(example, fn_name)
    testtype = full_tests[0].get("testtype") if full_tests else None
    if not testtype:
        testtype = "functional" if fn_name else "stdin"
    test_cases = {
        "inputs": [t["input"] for t in full_tests],
        "outputs": [t["output"] for t in full_tests],
        "fn_name": fn_name or "",
        "testtype": testtype,
        "time_limit": 6,
    }
    return _compress_test_cases(test_cases)


def _humaneval_prompt(prefix: str) -> str:
    problem = (
        "Your task is to complete the following function. You are not allowed to modify the "
        "given code and should do the completion only. Here is the given code to complete: "
        f"```python\n{prefix}\n```"
    )
    return problem


def _humaneval_ground_truth(example: dict) -> str:
    tests = {
        "inputs": [example["test"] + "\n" + f"check({example['entry_point']})"],
        "outputs": [""],
        "testtype": "code",
        "fn_name": "",
        "time_limit": 5,
    }
    return json.dumps(tests, ensure_ascii=False)


def example_map_fn(example, idx, prompt: str, ground_truth: str, data_source: str, ability: str, split: str):
    # Store ground_truth as a top-level string column. Large LCB test cases nested inside
    # reward_model trigger pyarrow "chunked nested array" errors when verl reloads parquet.
    return {
        "data_source": data_source,
        "prompt": [
            {"role": "system", "content": CODE_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "ability": ability,
        # Keep GT both top-level (sandbox) and inside reward_model so mixed math/code
        # val concat cannot drop the only copy of test cases.
        "ground_truth": ground_truth,
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": {"split": split, "index": idx},
    }


def _save_verl_parquet(dataset: Dataset, path: str) -> None:
    n = len(dataset)
    if n == 0:
        raise ValueError(f"Refusing to write empty dataset to {path}")
    # Single row group avoids datasets/pyarrow nested conversion issues on reload.
    dataset.to_parquet(path, batch_size=n)


def build_lcb_v6_test_dataset(lcb_ds: Dataset):
    ds = lcb_ds

    def map_fn(example, idx):
        return example_map_fn(
            example,
            idx,
            prompt=_build_lcb_prompt(example),
            ground_truth=_build_lcb_ground_truth(example),
            data_source="LCB_v6",
            ability="code",
            split="test",
        )

    return ds.map(map_fn, with_indices=True, remove_columns=ds.column_names, num_proc=8)


def build_humaneval_test_dataset(humaneval_path: str):
    ds = _load_humaneval_dataset(humaneval_path)

    def map_fn(example, idx):
        return example_map_fn(
            example,
            idx,
            prompt=_humaneval_prompt(example["prompt"]),
            ground_truth=_humaneval_ground_truth(example),
            data_source="HumanEval",
            ability="code",
            split="test",
        )

    return ds.map(map_fn, with_indices=True, remove_columns=ds.column_names)


def _assert_eurus2_schema(ds: Dataset, source_label: str) -> None:
    cols = set(ds.column_names)
    missing = EURUS2_REQUIRED_COLUMNS - cols
    if missing:
        raise ValueError(
            f"{source_label} is NOT the official PRIME-RL/Eurus-2-RL-Data schema.\n"
            f"  Found columns: {sorted(cols)}\n"
            f"  Missing required: {sorted(missing)}\n"
            f"  Expected columns include: {sorted(EURUS2_REQUIRED_COLUMNS | {'extra_info'})}\n"
            f"Your local train.parquet is likely a different/wrong file (same name/size "
            f"does not guarantee correct content).\n"
            f"Fix by re-downloading and overwriting the directory:\n"
            f"  rm -rf datasets/code_task/PRIME-RL/Eurus-2-RL-Data\n"
            f"  huggingface-cli download {DEFAULT_EURUS2_HUB_ID} --repo-type dataset \\\n"
            f"    --local-dir datasets/code_task/PRIME-RL/Eurus-2-RL-Data\n"
            f"Or skip local files and load from hub:\n"
            f"  EURUS2_PATH= bash scripts/run_preprocess_code_datasets.sh  # after passing empty path\n"
            f"  python scripts/preprocess_code_datasets.py --tasks eurus2 --eurus2-path ''"
        )


def _load_eurus2_dataset(eurus_path: str | None, hub_id: str, split: str) -> Dataset:
    """Load PRIME-RL/Eurus-2-RL-Data from local snapshot or HuggingFace hub.

    Official layout is a single ``train.parquet`` / ``validation.parquet`` at repo root
    (not a nested HF dataset folder with dataset_infos.json).
    """
    split_name = "validation" if split in {"validation", "test", "val"} else "train"
    if eurus_path and os.path.isdir(eurus_path):
        parquet_path = os.path.join(eurus_path, f"{split_name}.parquet")
        if os.path.isfile(parquet_path):
            size_mb = os.path.getsize(parquet_path) / (1024 * 1024)
            print(f"Loading local parquet {parquet_path} ({size_mb:.1f} MB)...", flush=True)
            # LFS pointer files are tiny; refuse them early.
            if size_mb < 1.0:
                raise ValueError(
                    f"{parquet_path} looks like an incomplete HuggingFace LFS pointer "
                    f"({size_mb:.2f} MB). Re-download with: "
                    f"huggingface-cli download {hub_id} --repo-type dataset "
                    f"--local-dir {eurus_path}"
                )
            ds = load_dataset("parquet", data_files=parquet_path, split="train")
            print(f"  -> {len(ds)} rows, columns={ds.column_names}", flush=True)
            _assert_eurus2_schema(ds, parquet_path)
            return ds
        print(
            f"Local {split_name}.parquet not found under {eurus_path}; "
            f"falling back to load_dataset({eurus_path!r})",
            flush=True,
        )
        try:
            ds = _load_local_dataset(eurus_path, split=split_name)
            _assert_eurus2_schema(ds, eurus_path)
            return ds
        except Exception as exc:
            print(f"Local dir load failed ({exc}); trying HF hub {hub_id}...", flush=True)

    print(f"Loading {hub_id} from HuggingFace hub, split={split_name}...", flush=True)
    ds = load_dataset(hub_id, split=split_name)
    print(f"  -> {len(ds)} rows, columns={ds.column_names}", flush=True)
    _assert_eurus2_schema(ds, f"{hub_id}:{split_name}")
    return ds


def _eurus2_user_prompt(example: dict) -> str:
    messages = example.get("prompt") or []
    user_parts = []
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "user":
            user_parts.append(str(msg.get("content") or ""))
    if not user_parts:
        raise ValueError(f"Eurus-2 example missing user prompt: keys={list(example.keys())}")
    return "\n\n".join(user_parts).strip()


def _eurus2_ground_truth(example: dict) -> str:
    reward_model = example.get("reward_model") or {}
    ground_truth = reward_model.get("ground_truth")
    if ground_truth is None:
        raise ValueError(f"Eurus-2 example missing reward_model.ground_truth: index={example.get('extra_info')}")
    if isinstance(ground_truth, dict):
        return json.dumps(ground_truth, ensure_ascii=False)
    ground_truth = str(ground_truth)
    # Validate stdin/stdout test schema early so bad rows fail at preprocess time.
    parsed = json.loads(ground_truth)
    if not isinstance(parsed, dict) or "inputs" not in parsed or "outputs" not in parsed:
        raise ValueError(f"Unexpected Eurus-2 ground_truth schema: {list(parsed) if isinstance(parsed, dict) else type(parsed)}")
    if len(parsed["inputs"]) != len(parsed["outputs"]):
        raise ValueError(
            f"Eurus-2 ground_truth inputs/outputs length mismatch: "
            f"{len(parsed['inputs'])} vs {len(parsed['outputs'])}"
        )
    return ground_truth


def _is_eurus2_code_row(ability, data_source) -> bool:
    """Match official card: ability=='code', plus source-based fallback."""
    if str(ability or "").strip().lower() == "code":
        return True
    return str(data_source or "").strip().lower() in EURUS2_CODE_SOURCES


def build_eurus2_code_dataset(eurus_ds: Dataset, split: str):
    """Filter code subset and rewrite to POPD-TOPD verl schema (+ CODE_SYSTEM)."""
    # Prefer column-wise filter: more reliable than example.get(...) across datasets versions.
    ds = eurus_ds.filter(
        _is_eurus2_code_row,
        input_columns=["ability", "data_source"],
    )
    print(f"Eurus-2 code ({split}): {len(ds)} / {len(eurus_ds)}", flush=True)
    if len(ds) == 0:
        from collections import Counter

        n_show = min(len(eurus_ds), 2000)
        sample = eurus_ds.select(range(n_show))
        ability_counts = Counter(sample["ability"])
        source_counts = Counter(sample["data_source"])
        raise ValueError(
            f"No Eurus-2 code rows in split={split}. "
            f"Sampled {n_show}/{len(eurus_ds)} ability={dict(ability_counts)} "
            f"top_sources={source_counts.most_common(10)}. "
            f"Expected ability='code' or data_source in {sorted(EURUS2_CODE_SOURCES)}. "
            f"If ability is all 'math', re-download train.parquet "
            f"(~1.7GB) from {DEFAULT_EURUS2_HUB_ID}."
        )

    def map_fn(example, idx):
        original_source = str(example.get("data_source") or "taco")
        row = example_map_fn(
            example,
            idx,
            prompt=_eurus2_user_prompt(example),
            ground_truth=_eurus2_ground_truth(example),
            data_source="Eurus2_code",
            ability="code",
            split=split,
        )
        # Keep original source for debugging; metrics aggregate by data_source=Eurus2_code.
        row["extra_info"] = {
            **(row.get("extra_info") or {}),
            "original_data_source": original_source,
        }
        return row

    return ds.map(map_fn, with_indices=True, remove_columns=ds.column_names, num_proc=8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT, help="Root dir for locally downloaded HF datasets")
    parser.add_argument("--lcb-path", default=DEFAULT_LCB_PATH, help="Relative or absolute path to LiveCodeBench local snapshot")
    parser.add_argument(
        "--lcb-test-revision",
        default=DEFAULT_LCB_TEST_REVISION,
        help="HF revision for LCB v6 test split (default: refs/pr/6, includes 2025-02+ problems)",
    )
    parser.add_argument("--humaneval-path", default=DEFAULT_HUMANEVAL_PATH, help="Relative or absolute path to HumanEval")
    parser.add_argument(
        "--eurus2-path",
        default=DEFAULT_EURUS2_PATH,
        help=(
            "Local dir containing official train.parquet/validation.parquet "
            f"(default: {DEFAULT_EURUS2_PATH}). Pass empty string to force HF hub download."
        ),
    )
    parser.add_argument("--output-dir", default="datasets", help="Output root (datasets/<name>.parquet and datasets/code/<benchmark>/test.parquet)")
    parser.add_argument(
        "--tasks",
        default="eurus2,lcb_v6,humaneval",
        help="Comma-separated: eurus2,lcb_v6,humaneval",
    )
    args = parser.parse_args()

    tasks = {t.strip() for t in args.tasks.split(",") if t.strip()}
    os.makedirs(args.output_dir, exist_ok=True)

    need_eurus2 = "eurus2" in tasks
    need_lcb_v6 = "lcb_v6" in tasks
    need_humaneval = "humaneval" in tasks

    lcb_v6_ds = None
    lcb_path = _resolve_path(args.data_root, args.lcb_path) if need_lcb_v6 else None

    eurus2_path = None
    if need_eurus2:
        if args.eurus2_path:
            candidate = (
                args.eurus2_path
                if os.path.isabs(args.eurus2_path)
                else os.path.join(args.data_root, args.eurus2_path)
            )
            eurus2_path = candidate if os.path.isdir(candidate) else None
            if eurus2_path is None:
                print(
                    f"Eurus-2 local path not found ({candidate}); will load from HF hub "
                    f"{DEFAULT_EURUS2_HUB_ID}",
                    flush=True,
                )
        else:
            print(f"Eurus-2: --eurus2-path empty, loading from HF hub {DEFAULT_EURUS2_HUB_ID}", flush=True)

    if need_lcb_v6:
        lcb_v6_ds = _load_lcb_v6_source(lcb_path, test_revision=args.lcb_test_revision)
        print(f"LiveCodeBench v6 test source: {len(lcb_v6_ds)} problems in eval window", flush=True)

    humaneval_path = _resolve_path(args.data_root, args.humaneval_path) if need_humaneval else None

    if need_eurus2:
        eurus_train_raw = _load_eurus2_dataset(eurus2_path, DEFAULT_EURUS2_HUB_ID, split="train")
        eurus_train_ds = build_eurus2_code_dataset(eurus_train_raw, split="train")
        eurus_train_path = os.path.join(args.output_dir, "eurus2-code-train.parquet")
        _save_verl_parquet(eurus_train_ds, eurus_train_path)
        print(f"Wrote {len(eurus_train_ds)} train examples to {eurus_train_path}")

        eurus_val_raw = _load_eurus2_dataset(eurus2_path, DEFAULT_EURUS2_HUB_ID, split="validation")
        eurus_val_ds = build_eurus2_code_dataset(eurus_val_raw, split="test")
        eurus_val_dir = os.path.join(args.output_dir, "code", "Eurus2_code")
        os.makedirs(eurus_val_dir, exist_ok=True)
        eurus_val_path = os.path.join(eurus_val_dir, "test.parquet")
        _save_verl_parquet(eurus_val_ds, eurus_val_path)
        print(f"Wrote {len(eurus_val_ds)} test examples to {eurus_val_path}")

    test_builders = {
        "lcb_v6": ("LCB_v6", lambda: build_lcb_v6_test_dataset(lcb_v6_ds)),
        "humaneval": ("HumanEval", lambda: build_humaneval_test_dataset(humaneval_path)),
    }
    for task in ("lcb_v6", "humaneval"):
        if task not in tasks:
            continue
        name, builder = test_builders[task]
        test_ds = builder()
        test_dir = os.path.join(args.output_dir, "code", name)
        os.makedirs(test_dir, exist_ok=True)
        test_path = os.path.join(test_dir, "test.parquet")
        _save_verl_parquet(test_ds, test_path)
        print(f"Wrote {len(test_ds)} test examples to {test_path}")


if __name__ == "__main__":
    main()
