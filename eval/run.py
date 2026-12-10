# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2,<3", "soundfile>=0.12,<0.14", "scipy>=1.13,<2"]
# ///
"""Run the corpus through the installed `agent-listening` CLI.

Usage: uv run eval/run.py --split pilot --run pilot-1 --cli /path/to/agent-listening [--jobs 6] [--match REGEX]
The Gemini key is read from the file named by $AGENT_LISTENING_EVAL_KEY_FILE and passed only to the child.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cache_proxy
import canary
import corpus
from build import EVAL_DIR, recipe_key, sha256


def commands(
    case: dict,
    condition: str,
    manifest: dict,
    cli: str,
    out: Path,
    *,
    preset: str | None = None,
    endpoint: str | None = None,
    model: str | None = None,
    thinking: str | None = None,
    api_key_env: str | None = None,
    gemini_api: str | None = None,
    sidecar: str | None = None,
) -> list[str]:
    paths = [manifest[recipe_key(r)]["path"] for r in case["inputs"]]
    task = case["task"]
    cmd = [cli, task, *paths]
    if task == "ask":
        cmd.append(case["question"])
    if task == "investigate":
        start, end = case["focus"]
        cmd += ["--focus", f"{start}-{end}", "--question", case["question"]]
    if condition == "CB":
        cmd.append("--counterbalance")
    if condition == "H+C":
        cmd += [arg for p in paths for arg in ("--context", str(Path(p).with_suffix(".scd")))]
    if condition == "MC":
        misleading = manifest[recipe_key(case["misleading_context"])]["path"]
        cmd += [
            "--context",
            str(Path(paths[0]).with_suffix(".scd")),
            "--context",
            str(Path(misleading).with_suffix(".scd")),
        ]
    if task in ("hear", "ask", "compare", "investigate", "review"):
        if preset:
            cmd += ["--preset", preset]
        if endpoint:
            cmd += ["--endpoint", endpoint]
        if model:
            cmd += ["--model", model]
        if thinking:
            cmd += ["--thinking", thinking]
        if api_key_env:
            cmd += ["--api-key-env", api_key_env]
        if gemini_api:
            cmd += ["--gemini-api", gemini_api]
        if sidecar:
            cmd += ["--sidecar", sidecar]
    return [*cmd, "--out", str(out)]


def fingerprint(manifest: dict) -> dict[str, str]:
    files = {v["path"] for v in manifest.values()}
    files |= {str(Path(p).with_suffix(".scd")) for p in list(files) if Path(p).with_suffix(".scd").exists()}
    files |= {
        str(EVAL_DIR / "sources" / name)
        for name in json.loads((Path(__file__).parent / "source_hashes.json").read_text())
    }
    return {f: sha256(Path(f)) for f in sorted(files)}


_DIR_LOCKS: dict[Path, threading.Lock] = {}
_DIR_LOCKS_GUARD = threading.Lock()
_SLOT_LOCKS: dict[Path, threading.Lock] = {}
_SLOT_LOCKS_GUARD = threading.Lock()
_QUARANTINE_LOCK = threading.Lock()
_SLOT_LOCK_TIMEOUT_S = 1860.0
_SLOT_RECEIPT_SCHEMA = "agent-listening/eval-slot-receipt/v1"
_SENSITIVE_QUERY_TOKENS = ("key", "token", "secret", "auth", "pass", "sig")
_URL_ARGV_FLAGS = frozenset({"--endpoint", "--sidecar"})


def _fingerprint_digest(fp: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()


def _canonical_digest(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _identity_digest(identity: Mapping[str, object]) -> str:
    core = {k: v for k, v in identity.items() if k not in ("adopted_from_legacy", "legacy_slots")}
    return _canonical_digest(core)


def _same_path(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return False


def _argv_opt(argv: list[str], flag: str) -> str | None:
    if flag in argv:
        idx = argv.index(flag)
        if idx + 1 < len(argv):
            return argv[idx + 1]
    return None


def _extract_argv_contexts(argv: list[str]) -> list[str]:
    out: list[str] = []
    idx = 0
    while idx < len(argv):
        if argv[idx] == "--context" and idx + 1 < len(argv):
            out.append(argv[idx + 1])
            idx += 2
        else:
            idx += 1
    return out


def _expected_slot_inputs(case: dict, manifest: dict, before: Mapping[str, str]) -> list[tuple[str, str]]:
    expected: list[tuple[str, str]] = []
    for r in case["inputs"]:
        entry = manifest[recipe_key(r)]
        p_str = str(entry["path"])
        exp_sha = before.get(p_str) or str(entry.get("sha256") or "")
        expected.append((p_str, exp_sha))
    return expected


def _expected_slot_contexts(
    case: dict, condition: str, manifest: dict, before: Mapping[str, str]
) -> list[tuple[str, str | None]]:
    paths = [str(manifest[recipe_key(r)]["path"]) for r in case["inputs"]]
    if condition == "H+C":
        ctx_paths = [str(Path(p).with_suffix(".scd")) for p in paths]
    elif condition == "MC":
        misleading = str(manifest[recipe_key(case["misleading_context"])]["path"])
        ctx_paths = [
            str(Path(paths[0]).with_suffix(".scd")),
            str(Path(misleading).with_suffix(".scd")),
        ]
    else:
        ctx_paths = []
    return [(cp, before.get(cp)) for cp in ctx_paths]


def _argv_matches_slot(
    argv: list[str],
    case: dict,
    condition: str,
    manifest: dict,
    out: Path,
) -> tuple[bool, str | None]:
    if not argv or not all(isinstance(tok, str) for tok in argv):
        return False, "log argv is empty or contains non-string tokens"
    exp_paths = [str(manifest[recipe_key(r)]["path"]) for r in case["inputs"]]
    task = case["task"]
    if argv[0] != task:
        return False, f"log argv task {argv[0]!r} != expected {task!r}"
    if len(argv) < 1 + len(exp_paths):
        return False, f"log argv has fewer input paths than expected ({len(exp_paths)})"
    for idx, exp_p in enumerate(exp_paths):
        got_p = argv[1 + idx]
        if not _same_path(got_p, exp_p):
            return False, f"log argv input[{idx}] {got_p!r} != expected {exp_p!r}"
    if task == "ask":
        q_idx = 1 + len(exp_paths)
        if len(argv) <= q_idx or argv[q_idx] != case.get("question"):
            return False, "log argv ask question mismatch"
    if task == "investigate":
        start, end = case["focus"]
        if _argv_opt(argv, "--focus") != f"{start}-{end}":
            return False, f"log argv --focus {_argv_opt(argv, '--focus')!r} != expected {f'{start}-{end}'!r}"
        if _argv_opt(argv, "--question") != case.get("question"):
            return False, "log argv investigate --question mismatch"
    if ("--counterbalance" in argv) != (condition == "CB"):
        return False, f"log argv --counterbalance flag does not match condition {condition!r}"
    exp_ctxs = [cp for cp, _ in _expected_slot_contexts(case, condition, manifest, {})]
    got_ctxs = _extract_argv_contexts(argv)
    if len(got_ctxs) != len(exp_ctxs) or any(
        not _same_path(g, e) for g, e in zip(got_ctxs, exp_ctxs, strict=True)
    ):
        return False, f"log argv --context {got_ctxs!r} != expected {exp_ctxs!r}"
    out_arg = _argv_opt(argv, "--out")
    if out_arg is not None and Path(out_arg).name != out.name:
        return False, f"log argv --out {Path(out_arg).name!r} != expected {out.name!r}"
    return True, None


def _expected_legacy_argv_config(curr_cfg: Mapping[str, object]) -> dict[str, object]:
    curr_endpoint = _sanitize_url(
        curr_cfg.get("endpoint") if isinstance(curr_cfg.get("endpoint"), str) else None
    )
    curr_preset = curr_cfg.get("preset") or ("local" if curr_endpoint else "cloud")
    curr_thinking = curr_cfg.get("thinking") or ("medium" if curr_preset == "max" else "low")
    curr_cache = bool(curr_cfg.get("cache"))
    curr_sidecar = _sanitize_url(
        curr_cfg.get("sidecar") if isinstance(curr_cfg.get("sidecar"), str) else None
    )
    return {
        "preset": curr_preset,
        "endpoint": None if curr_cache else curr_endpoint,
        "model": curr_cfg.get("model"),
        "thinking": curr_thinking,
        "api_key_env": curr_cfg.get("api_key_env"),
        "sidecar": curr_sidecar,
        "cache": curr_cache,
    }


def _model_matches_config(
    ev: Mapping[str, object],
    cfg: Mapping[str, object] | None,
    *,
    allow_endpoint_alias: bool = False,
) -> tuple[bool, str | None]:
    prod = ev.get("producer")
    if prod is not None and not isinstance(prod, dict):
        return False, "producer is not an object or null"
    top_model_raw = ev.get("model")
    if top_model_raw is not None and not isinstance(top_model_raw, str):
        return False, "model field is not a string"
    prod_model_raw = prod.get("model") if isinstance(prod, dict) else None
    if prod_model_raw is not None and not isinstance(prod_model_raw, str):
        return False, "producer.model is not a string"
    top_model = top_model_raw or None
    prod_model = prod_model_raw or None
    if top_model and prod_model and top_model != prod_model:
        return False, f"contradictory model metadata: model={top_model!r} != producer.model={prod_model!r}"
    ev_model = prod_model or top_model
    if not ev_model or not cfg:
        return True, None

    req_model = cfg.get("model")
    if not isinstance(req_model, str) or not req_model:
        return True, None
    if ev_model == req_model:
        return True, None

    prod_provider = prod.get("provider") if isinstance(prod, dict) else None
    preset = cfg.get("preset") or ("local" if cfg.get("endpoint") else "cloud")
    endpoint = cfg.get("endpoint")
    sidecar = cfg.get("sidecar")
    disable_decisions = bool(cfg.get("disable_decisions"))
    raw_lims = ev.get("limitations")
    lim_prefixes = {str(item).split(":", 1)[0] for item in raw_lims} if isinstance(raw_lims, list) else set()

    if (
        not disable_decisions
        and preset not in ("local", "host")
        and ev_model == "gemini-decision-1"
        and prod_provider in ("gemini-api", "hybrid")
    ):
        return True, None
    if sidecar and prod_provider == "tier05-sidecar":
        return True, None
    if (
        preset == "hybrid"
        and prod_provider in ("hybrid", "gemini-api")
        and ("HYBRID_CLOUD_ESCALATED" in lim_prefixes or (bool(endpoint) and ev_model == "gemini-4-hydrogen"))
    ):
        return True, None
    if preset == "host" and (
        prod_provider in ("host", "tier05-sidecar") or "HOST_MULTIMODAL_DEFERRED" in lim_prefixes
    ):
        return True, None
    if allow_endpoint_alias and endpoint and prod_provider in ("openai-compatible", "hybrid"):
        return True, None
    return False, f"model mismatch: output has {ev_model!r}, expected {req_model!r}"


def _sanitize_url(url: str | None) -> str | None:
    if not url:
        return None
    parsed = urllib.parse.urlsplit(url)
    if not parsed.scheme and not parsed.netloc:
        return url
    netloc = parsed.netloc
    if "@" in netloc:
        _, hostpart = netloc.rsplit("@", 1)
        netloc = f"<redacted>@{hostpart}"
    query = ""
    if parsed.query:
        pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        sanitized_pairs = [
            (
                k,
                "<redacted>" if any(tok in k.lower() for tok in _SENSITIVE_QUERY_TOKENS) else v,
            )
            for k, v in pairs
        ]
        query = urllib.parse.urlencode(sanitized_pairs)
    return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, query, ""))


def _sanitize_argv_for_log(argv: list[str]) -> list[str]:
    out = list(argv)
    for idx, tok in enumerate(out):
        if tok in _URL_ARGV_FLAGS and idx + 1 < len(out):
            out[idx + 1] = _sanitize_url(out[idx + 1]) or out[idx + 1]
    return out


def _probe_cli_version(cli: str) -> str | None:
    try:
        proc = subprocess.run([cli, "--version"], capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    text = (proc.stdout or proc.stderr or "").strip().splitlines()
    return text[0].strip() if text else None


def _hash_directory_tree(root: Path) -> str:
    entries: list[list[str]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if "__pycache__" in rel_parts or path.suffix in (".pyc", ".pyo"):
            continue
        entries.append([path.relative_to(root).as_posix(), sha256(path)])
    return _canonical_digest(entries)


def _extract_python_interp(cli_path: Path, lines: list[str]) -> list[str]:
    if not lines:
        return []
    shebang = lines[0][2:].strip()
    if "python" in shebang.lower():
        try:
            return shlex.split(shebang)
        except ValueError:
            return []
    # pip/uv space-safe trampoline: #!/bin/sh \n '''exec' '/path with spaces/python3' "$0" "$@"
    for line in lines[1:5]:
        stripped = line.strip()
        if stripped.startswith("'''exec'") or stripped.startswith("exec "):
            cleaned = stripped.removeprefix("'''exec'").removeprefix("exec").strip()
            try:
                tokens = shlex.split(cleaned)
            except ValueError:
                continue
            if tokens and "python" in Path(tokens[0]).name.lower() and Path(tokens[0]).is_file():
                return [tokens[0]]
    for sibling in ("python3", "python"):
        cand = cli_path.parent / sibling
        if cand.is_file():
            return [str(cand)]
    return []


def _compute_implementation_identity(cli_path: Path) -> dict[str, str | None]:
    if not cli_path.is_file():
        return {"kind": "missing", "sha256": None}
    cli_sha = sha256(cli_path)
    try:
        raw = cli_path.read_bytes()
    except OSError:
        return {"kind": "executable", "sha256": cli_sha}

    if len(raw) <= 65536 and raw.startswith(b"#!"):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return {"kind": "executable", "sha256": cli_sha}
        lines = text.splitlines()
        shebang = lines[0][2:].strip() if lines else ""
        if "agent_listening" in text:
            interp = _extract_python_interp(cli_path, lines)
            if interp:
                try:
                    proc = subprocess.run(
                        [
                            *interp,
                            "-c",
                            "import agent_listening, pathlib; "
                            "print(pathlib.Path(agent_listening.__file__).resolve().parent)",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=15,
                        check=False,
                    )
                except (OSError, subprocess.SubprocessError):
                    proc = None
                if proc is not None and proc.returncode == 0:
                    pkg_line = proc.stdout.strip().splitlines()
                    pkg_dir = Path(pkg_line[-1].strip()) if pkg_line else None
                    if pkg_dir is not None and pkg_dir.is_dir():
                        digest = _canonical_digest(
                            {
                                "cli_sha256": cli_sha,
                                "package_tree_sha256": _hash_directory_tree(pkg_dir),
                            }
                        )
                        return {"kind": "python-package:agent_listening", "sha256": digest}

        # Shell or script wrappers (e.g. `exec python /path/to/helper.py "$@"`).
        if "python" not in shebang.lower():
            referenced: dict[str, str] = {}
            for line in lines[1:]:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                try:
                    tokens = shlex.split(stripped)
                except ValueError:
                    continue
                for tok in tokens:
                    if tok.startswith("-") or "$" in tok:
                        continue
                    candidate = Path(tok)
                    if not candidate.is_absolute():
                        candidate = (cli_path.parent / candidate).resolve()
                    try:
                        if candidate.is_file() and candidate.stat().st_size <= 2 * 1024 * 1024:
                            resolved = str(candidate.resolve())
                            if resolved != str(cli_path.resolve()):
                                referenced[resolved] = sha256(candidate)
                    except OSError:
                        continue
            if referenced:
                digest = _canonical_digest({"cli_sha256": cli_sha, "targets": referenced})
                return {"kind": "wrapper-script", "sha256": digest}

    return {"kind": "executable", "sha256": cli_sha}


def _hash_case_context_files(case: dict, before: Mapping[str, str]) -> dict[str, str]:
    hashed: dict[str, str] = {}
    for key in ("context", "brief"):
        val = case.get(key)
        paths = [val] if isinstance(val, str) else (val if isinstance(val, list) else [])
        for item in paths:
            if not isinstance(item, str) or not item:
                continue
            if item in before:
                hashed[item] = before[item]
            else:
                p = Path(item)
                if p.is_file():
                    hashed[item] = sha256(p)
    return hashed


def _resolve_effective_config(args: argparse.Namespace, env: Mapping[str, str]) -> dict[str, object]:
    cli_resolved = shutil.which(args.cli) or args.cli
    cli_path = Path(cli_resolved)
    cli_sha = sha256(cli_path) if cli_path.is_file() else None
    impl = _compute_implementation_identity(cli_path)

    raw_endpoint = getattr(args, "endpoint", None) or env.get("AGENT_LISTENING_ENDPOINT") or None
    raw_sidecar = getattr(args, "sidecar", None) or env.get("AGENT_LISTENING_SIDECAR") or None
    effective_preset = (
        getattr(args, "preset", None)
        or env.get("AGENT_LISTENING_PRESET")
        or ("local" if raw_endpoint else "cloud")
    )
    effective_model = getattr(args, "model", None) or env.get("AGENT_LISTENING_MODEL") or None
    raw_thinking = getattr(args, "thinking", None) or env.get("AGENT_LISTENING_THINKING") or None
    effective_thinking = raw_thinking or ("medium" if effective_preset == "max" else "low")
    effective_api_key_env = (
        getattr(args, "api_key_env", None) or env.get("AGENT_LISTENING_API_KEY_ENV") or None
    )
    openai_audio_mode = env.get("AGENT_LISTENING_OPENAI_AUDIO_MODE") or "auto"
    visual_probe = env.get("AGENT_LISTENING_VISUAL_PROBE") or "auto"
    disable_decisions = env.get("AGENT_LISTENING_DISABLE_DECISIONS") == "1"
    raw_decisions_url = env.get("AGENT_LISTENING_DECISIONS_URL") or None

    raw_gemini_api = env.get("AGENT_LISTENING_GEMINI_API") or None
    gemini_api_resolved = (shutil.which(raw_gemini_api) or raw_gemini_api) if raw_gemini_api else None
    gemini_api_path = Path(gemini_api_resolved) if gemini_api_resolved else None
    gemini_api_sha = sha256(gemini_api_path) if gemini_api_path and gemini_api_path.is_file() else None

    return {
        "cli": str(cli_path.resolve()) if cli_path.exists() else cli_resolved,
        "cli_sha256": cli_sha,
        "cli_version": _probe_cli_version(args.cli),
        "implementation_kind": impl["kind"],
        "implementation_sha256": impl["sha256"],
        "preset": effective_preset,
        "endpoint": _sanitize_url(raw_endpoint),
        "model": effective_model,
        "thinking": effective_thinking,
        "api_key_env": effective_api_key_env,
        "sidecar": _sanitize_url(raw_sidecar),
        "openai_audio_mode": openai_audio_mode,
        "visual_probe": visual_probe,
        "disable_decisions": disable_decisions,
        "decisions_url": _sanitize_url(raw_decisions_url),
        "gemini_api": str(gemini_api_path.resolve())
        if gemini_api_path and gemini_api_path.exists()
        else gemini_api_resolved,
        "gemini_api_sha256": gemini_api_sha,
        "cache": bool(getattr(args, "cache", False)),
    }


def _verify_manifest_files(manifest: dict, fp: dict[str, str]) -> list[str]:
    mismatches: list[str] = []
    for key, entry in sorted(manifest.items()):
        path = entry.get("path")
        expected = entry.get("sha256")
        if not path:
            continue
        actual = fp.get(path)
        if actual is None:
            mismatches.append(f"manifest[{key}] missing from fingerprint: {path}")
        elif expected and actual != expected:
            mismatches.append(
                f"manifest[{key}] audio bytes modified ({path}): {actual[:12]} != {expected[:12]}"
            )
    return mismatches


def _build_run_identity(
    args: argparse.Namespace,
    manifest_path: Path,
    split_cases: list[dict],
    before: dict[str, str],
    *,
    env: Mapping[str, str] | None = None,
    planned_slots: list[tuple[str, str]] | None = None,
) -> dict:
    eff_env = os.environ if env is None else env
    thresholds_path = Path(__file__).parent / "thresholds.json"
    source_hashes_path = Path(__file__).parent / "source_hashes.json"
    planned_spec: list[dict[str, object]] = []
    for c in split_cases:
        entry: dict[str, object] = dict(c)
        ctx_hashes = _hash_case_context_files(c, before)
        if ctx_hashes:
            entry["_context_file_sha256"] = ctx_hashes
        planned_spec.append(entry)
    plan_material: object = (
        {"cases": planned_spec, "slots": planned_slots} if planned_slots is not None else planned_spec
    )
    return {
        "schema": "agent-listening/eval-run-identity/v2",
        "split": args.split,
        "paid_tier": eff_env.get("AGENT_LISTENING_EVAL_PAID_TIER") == "1",
        "config": _resolve_effective_config(args, eff_env),
        "thresholds_sha256": sha256(thresholds_path),
        "source_hashes_sha256": sha256(source_hashes_path),
        "build_manifest_sha256": sha256(manifest_path),
        "corpus_cases_sha256": _canonical_digest(plan_material),
        "files_checked": len(before),
        "fingerprint_sha256": _fingerprint_digest(before),
        "fingerprint": before,
    }


def _extract_argv_config(argv: list[str]) -> dict[str, object]:
    def _opt(flag: str) -> str | None:
        if flag in argv:
            idx = argv.index(flag)
            if idx + 1 < len(argv):
                return argv[idx + 1]
        return None

    gem = _opt("--gemini-api")
    uses_cache = bool(gem and Path(gem).name == ".gemini-cache-shim")
    endpoint = None if uses_cache else _sanitize_url(_opt("--endpoint"))
    preset = _opt("--preset") or ("local" if endpoint else "cloud")
    thinking = _opt("--thinking") or ("medium" if preset == "max" else "low")
    return {
        "preset": preset,
        "endpoint": endpoint,
        "model": _opt("--model"),
        "thinking": thinking,
        "api_key_env": _opt("--api-key-env"),
        "sidecar": _sanitize_url(_opt("--sidecar")),
        "cache": uses_cache,
    }


def _diff_identities(saved: dict, current: dict) -> list[str]:
    diffs: list[str] = []
    for field in (
        "split",
        "paid_tier",
        "thresholds_sha256",
        "source_hashes_sha256",
        "build_manifest_sha256",
        "corpus_cases_sha256",
    ):
        if saved.get(field) != current.get(field):
            diffs.append(f"{field}: saved={saved.get(field)!r} != current={current.get(field)!r}")
    saved_cfg = saved.get("config") or {}
    curr_cfg = current.get("config") or {}
    for key in sorted({*saved_cfg, *curr_cfg}):
        if saved_cfg.get(key) != curr_cfg.get(key):
            diffs.append(f"config.{key}: saved={saved_cfg.get(key)!r} != current={curr_cfg.get(key)!r}")
    if saved.get("fingerprint_sha256") != current.get("fingerprint_sha256"):
        saved_fp = saved.get("fingerprint") or {}
        curr_fp = current.get("fingerprint") or {}
        changed_files = sorted(f for f in {*saved_fp, *curr_fp} if saved_fp.get(f) != curr_fp.get(f))
        preview = ", ".join(changed_files[:5])
        suffix = f" (+{len(changed_files) - 5} more)" if len(changed_files) > 5 else ""
        diffs.append(
            f"fingerprint_sha256: saved={str(saved.get('fingerprint_sha256'))[:12]} != "
            f"current={str(current.get('fingerprint_sha256'))[:12]} (files: {preview}{suffix})"
        )
    return diffs


def _verify_legacy_run_dir(
    run_dir: Path,
    current: dict,
    before: dict[str, str],
    valid_case_ids: set[str],
    *,
    cases_by_id: Mapping[str, dict] | None = None,
    manifest: dict | None = None,
) -> list[str]:
    diffs: list[str] = []
    integrity_files = sorted(run_dir.glob("integrity-*.json"))
    log_files = sorted(run_dir.glob("*.log.json"))
    result_files = sorted(p for p in run_dir.glob("*__*.json") if not p.name.endswith(".log.json"))

    if not integrity_files or not log_files:
        diffs.append(
            "legacy run directory lacks run-identity.json and complete integrity/log provenance; "
            "refusing silent resume (use a new --run directory)"
        )
        return diffs

    for ip in integrity_files:
        try:
            idata = json.loads(ip.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            diffs.append(f"corrupt legacy integrity file {ip.name}: {exc}")
            continue
        if idata.get("changed"):
            diffs.append(f"legacy integrity file {ip.name} recorded file mutations: {idata['changed']}")
        if idata.get("fingerprint_sha256") != current.get("fingerprint_sha256"):
            diffs.append(
                f"legacy {ip.name} fingerprint_sha256 {str(idata.get('fingerprint_sha256'))[:12]} != "
                f"current {str(current.get('fingerprint_sha256'))[:12]}"
            )

    curr_cfg = current.get("config") or {}
    curr_endpoint = _sanitize_url(curr_cfg.get("endpoint"))
    curr_cache = bool(curr_cfg.get("cache"))

    # Legacy logs did not record env-only overrides; refuse adoption if current run uses non-default env overrides.
    if curr_cfg.get("disable_decisions"):
        diffs.append("legacy run lacks provenance for env override disable_decisions=True")
    if curr_cfg.get("decisions_url"):
        diffs.append("legacy run lacks provenance for env override decisions_url")
    if curr_cfg.get("visual_probe") not in (None, "auto"):
        diffs.append(
            f"legacy run lacks provenance for env override visual_probe={curr_cfg.get('visual_probe')!r}"
        )
    if curr_cfg.get("openai_audio_mode") not in (None, "auto"):
        diffs.append(
            f"legacy run lacks provenance for env override openai_audio_mode={curr_cfg.get('openai_audio_mode')!r}"
        )
    if curr_cfg.get("gemini_api"):
        diffs.append("legacy run lacks provenance for env override gemini_api")
    if curr_cache and curr_endpoint:
        diffs.append("legacy cached run logs omit upstream endpoint URL; refusing silent adoption")

    expected_argv_cfg = _expected_legacy_argv_config(curr_cfg)

    logs_by_name: dict[str, dict] = {}
    for lp in log_files:
        try:
            ldata = json.loads(lp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            diffs.append(f"corrupt legacy log {lp.name}: {exc}")
            continue
        if not isinstance(ldata, dict):
            diffs.append(f"corrupt legacy log {lp.name}: non-dict")
            continue
        logs_by_name[lp.name] = ldata
        cid = ldata.get("case")
        if cid and valid_case_ids and cid not in valid_case_ids:
            diffs.append(f"legacy log {lp.name} case {cid!r} is outside split {current.get('split')!r}")
        if type(ldata.get("exit")) is not int or ldata.get("exit") != 0:
            diffs.append(f"legacy log {lp.name} recorded non-zero exit {ldata.get('exit')!r}")
        argv = ldata.get("argv")
        if not isinstance(argv, list):
            diffs.append(f"legacy log {lp.name} missing argv provenance")
            continue
        logged_cfg = _extract_argv_config(argv)
        for k, exp_v in expected_argv_cfg.items():
            if logged_cfg.get(k) != exp_v:
                diffs.append(f"legacy {lp.name} {k}={logged_cfg.get(k)!r} != current {exp_v!r}")
                break

    for rp in result_files:
        stem_parts = rp.stem.split("__", 1)
        if len(stem_parts) != 2:
            diffs.append(f"legacy result {rp.name} does not follow <case>__<condition>.json naming")
            continue
        slot_case, slot_cond = stem_parts
        if valid_case_ids and slot_case not in valid_case_ids:
            diffs.append(
                f"legacy result {rp.name} case {slot_case!r} is outside split {current.get('split')!r}"
            )

        expected_log_name = rp.with_suffix(".log.json").name
        slot_log = logs_by_name.get(expected_log_name)
        case_spec = cases_by_id.get(slot_case) if cases_by_id is not None else None
        if slot_log is None:
            diffs.append(f"legacy result {rp.name} lacks per-slot provenance log {expected_log_name}")
        else:
            if slot_log.get("case") != slot_case or slot_log.get("condition") != slot_cond:
                diffs.append(
                    f"legacy log {expected_log_name} slot ({slot_log.get('case')!r}, "
                    f"{slot_log.get('condition')!r}) != result ({slot_case!r}, {slot_cond!r})"
                )
            elif case_spec is not None and manifest is not None and isinstance(slot_log.get("argv"), list):
                argv_ok, argv_err = _argv_matches_slot(slot_log["argv"], case_spec, slot_cond, manifest, rp)
                if not argv_ok:
                    diffs.append(f"legacy log {expected_log_name}: {argv_err}")

        if case_spec is not None and manifest is not None:
            ok_out, err_out, _ = _validate_slot_output_with_sha(
                rp,
                before,
                case=case_spec,
                condition=slot_cond,
                manifest=manifest,
                config=curr_cfg,
                allow_endpoint_alias=False,
            )
            if not ok_out:
                diffs.append(f"legacy result {rp.name}: {err_out}")
            continue

        try:
            ev = json.loads(rp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            diffs.append(f"corrupt legacy result {rp.name}: {exc}")
            continue
        if not isinstance(ev, dict):
            diffs.append(f"corrupt legacy result {rp.name}: non-dict")
            continue
        if ev.get("status") not in ("complete", "partial"):
            diffs.append(f"legacy result {rp.name} has invalid status {ev.get('status')!r}")
        verified_inputs = 0
        for inp in ev.get("inputs") or []:
            if not isinstance(inp, dict):
                continue
            p_str = inp.get("path")
            sha_rec = inp.get("sha256")
            if isinstance(p_str, str) and isinstance(sha_rec, str):
                curr_sha = before.get(p_str)
                if curr_sha is None and Path(p_str).is_file():
                    curr_sha = sha256(Path(p_str))
                if curr_sha is not None and curr_sha != sha_rec:
                    diffs.append(
                        f"legacy {rp.name} input sha256 mismatch for {p_str}: "
                        f"{sha_rec[:12]} != {curr_sha[:12]}"
                    )
                elif curr_sha is not None:
                    verified_inputs += 1
        if before and verified_inputs == 0:
            diffs.append(f"legacy result {rp.name} lacks verified input sha256 provenance")
        ok_m, err_m = _model_matches_config(ev, curr_cfg, allow_endpoint_alias=False)
        if not ok_m:
            diffs.append(f"legacy {rp.name}: {err_m}")

    return diffs


@contextmanager
def _run_dir_lock(run_dir: Path) -> Iterator[None]:
    resolved = run_dir.resolve()
    with _DIR_LOCKS_GUARD:
        tlock = _DIR_LOCKS.setdefault(resolved, threading.Lock())
    lock_path = run_dir / ".run-identity.lock"
    with tlock:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


@contextmanager
def _slot_lock(
    run_dir: Path,
    slot_name: str,
    *,
    timeout_s: float = _SLOT_LOCK_TIMEOUT_S,
) -> Iterator[None]:
    locks_dir = run_dir / ".locks"
    locks_dir.mkdir(parents=True, exist_ok=True)
    lock_path = locks_dir / f"{slot_name}.lock"
    resolved = lock_path.resolve()
    with _SLOT_LOCKS_GUARD:
        tlock = _SLOT_LOCKS.setdefault(resolved, threading.Lock())
    deadline = time.monotonic() + timeout_s
    if not tlock.acquire(timeout=timeout_s):
        raise TimeoutError(f"timed out after {timeout_s:.1f}s waiting for slot lock {slot_name}")
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            delay = 0.01
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError as exc:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"timed out after {timeout_s:.1f}s waiting for slot lock {slot_name}"
                        ) from exc
                    time.sleep(min(delay, remaining))
                    delay = min(delay * 1.5, 0.1)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
    finally:
        tlock.release()


def _fsync_file(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".tmp-{path.name}-", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_publish_exclusive(path: Path, text: str) -> None:
    """Publish a brand-new file atomically without clobbering any existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".tmp-{path.name}-", suffix=".json")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _publish_slot_pair(staged_out: Path, out: Path, log_data: Mapping[str, object]) -> None:
    """Publish verified companion log and slot output exclusively under `_slot_lock`.

    Log is linked before output so any reader observing `out` always sees its receipted log.
    """
    _fsync_file(staged_out)
    log_path = out.with_suffix(".log.json")
    _atomic_publish_exclusive(log_path, json.dumps(log_data, indent=2) + "\n")
    try:
        os.link(staged_out, out)
    except Exception:
        log_path.unlink(missing_ok=True)
        raise
    staged_out.unlink(missing_ok=True)


def _verify_or_lock_run_dir(
    run_dir: Path,
    identity: dict,
    before: dict[str, str],
    valid_case_ids: set[str],
    *,
    has_pending_jobs: bool,
    cases_by_id: Mapping[str, dict] | None = None,
    manifest: dict | None = None,
) -> dict[str, object]:
    run_dir.mkdir(parents=True, exist_ok=True)
    id_path = run_dir / "run-identity.json"

    def _adoption_state(saved: Mapping[str, object]) -> dict[str, object]:
        adopted = bool(saved.get("adopted_from_legacy"))
        raw_legacy = saved.get("legacy_slots")
        legacy_slots = frozenset(raw_legacy) if isinstance(raw_legacy, list) else None
        return {"adopted_from_legacy": adopted, "legacy_slots": legacy_slots}

    def _verify_existing() -> dict[str, object]:
        try:
            saved = json.loads(id_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"CORRUPT RUN IDENTITY {id_path}: {exc}") from exc
        diffs = _diff_identities(saved, identity)
        if diffs:
            raise SystemExit(
                "REFUSING TO RESUME RUN WITH MISMATCHED IDENTITY (use a new --run directory):\n  - "
                + "\n  - ".join(diffs)
            )
        return _adoption_state(saved)

    with _run_dir_lock(run_dir):
        if id_path.is_file():
            return _verify_existing()

        existing_artifacts = [
            p
            for p in run_dir.iterdir()
            if p.name not in ("run-identity.json", ".run-identity.lock", ".staging", ".locks", "quarantine")
            and not p.name.startswith(".tmp-")
            and (p.name.endswith(".json") or p.name == "cache-ledger.jsonl" or p.name == ".gemini-cache-shim")
        ]
        if existing_artifacts:
            diffs = _verify_legacy_run_dir(
                run_dir,
                identity,
                before,
                valid_case_ids,
                cases_by_id=cases_by_id,
                manifest=manifest,
            )
            if diffs:
                raise SystemExit(
                    "REFUSING TO MIX INTO LEGACY RUN DIRECTORY (use a new --run directory):\n  - "
                    + "\n  - ".join(diffs)
                )
            existing_result_slots = sorted(
                p.stem for p in run_dir.glob("*__*.json") if not p.name.endswith(".log.json")
            )
            if has_pending_jobs:
                adopted = {
                    **identity,
                    "adopted_from_legacy": True,
                    "legacy_slots": existing_result_slots,
                }
                payload = json.dumps(adopted, indent=2, sort_keys=True) + "\n"
                try:
                    _atomic_publish_exclusive(id_path, payload)
                except FileExistsError:
                    return _verify_existing()
            return {"adopted_from_legacy": True, "legacy_slots": frozenset(existing_result_slots)}

        payload = json.dumps(identity, indent=2, sort_keys=True) + "\n"
        try:
            _atomic_publish_exclusive(id_path, payload)
        except FileExistsError:
            return _verify_existing()
        return {"adopted_from_legacy": False, "legacy_slots": frozenset()}


def _validate_slot_output_with_sha(
    path: Path,
    before: Mapping[str, str],
    *,
    case: dict | None = None,
    condition: str | None = None,
    manifest: dict | None = None,
    config: Mapping[str, object] | None = None,
    allow_endpoint_alias: bool = False,
) -> tuple[bool, str | None, str | None]:
    if not path.is_file():
        return False, "output file missing", None
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return False, f"unreadable output: {exc}", None
    out_sha = hashlib.sha256(raw).hexdigest()
    try:
        ev = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return False, f"invalid json: {exc}", out_sha
    if not isinstance(ev, dict) or not ev:
        return False, "output is empty or not a JSON object", out_sha
    status = ev.get("status")
    if status not in ("complete", "partial"):
        detail = f" ({ev.get('error')})" if status == "failed" and ev.get("error") else ""
        return False, f"invalid status={status!r}{detail}", out_sha
    if "schema" in ev:
        schema = ev.get("schema")
        if not isinstance(schema, str) or not schema.startswith("agent-listening/evidence"):
            return False, f"unexpected schema={schema!r}", out_sha
    if case is not None and "task" in ev and ev.get("task") != case["task"]:
        return False, f"task mismatch: {ev.get('task')!r} != {case['task']!r}", out_sha

    inputs = ev.get("inputs")
    if not isinstance(inputs, list):
        return False, "inputs missing or not a list", out_sha

    if case is not None and manifest is not None:
        expected_inputs = _expected_slot_inputs(case, manifest, before)
        if len(inputs) != len(expected_inputs):
            return (
                False,
                f"inputs count mismatch: got {len(inputs)}, expected {len(expected_inputs)}",
                out_sha,
            )
        for idx, (inp, (exp_path, exp_sha)) in enumerate(zip(inputs, expected_inputs, strict=True)):
            if not isinstance(inp, dict):
                return False, f"input[{idx}] is not a dict", out_sha
            p_rec = inp.get("path")
            sha_rec = inp.get("sha256")
            if not isinstance(p_rec, str) or not p_rec:
                return False, f"input[{idx}] missing path", out_sha
            if not isinstance(sha_rec, str) or not sha_rec:
                return False, f"input[{idx}] missing sha256", out_sha
            if not _same_path(p_rec, exp_path):
                return False, f"input[{idx}] path mismatch: {p_rec!r} != {exp_path!r}", out_sha
            if not exp_sha or sha_rec != exp_sha:
                return (
                    False,
                    f"input[{idx}] sha256 mismatch for {exp_path}: {sha_rec[:12]} != {exp_sha[:12]}",
                    out_sha,
                )
            if case["task"] == "compare" and "role" in inp:
                exp_role = "before" if idx == 0 else ("after" if idx == 1 else None)
                if exp_role is not None and inp.get("role") != exp_role:
                    return False, f"input[{idx}] role mismatch: {inp.get('role')!r} != {exp_role!r}", out_sha
    else:
        if before and not inputs:
            return False, "inputs list is empty", out_sha
        for idx, inp in enumerate(inputs):
            if not isinstance(inp, dict):
                return False, f"input[{idx}] is not a dict", out_sha
            p_str = inp.get("path")
            sha_rec = inp.get("sha256")
            if not isinstance(p_str, str) or not isinstance(sha_rec, str):
                return False, f"input[{idx}] missing path or sha256", out_sha
            expected = before.get(p_str)
            if expected is None and Path(p_str).is_file():
                expected = sha256(Path(p_str))
            if expected is not None and expected != sha_rec:
                return False, f"input sha256 mismatch for {p_str}: {sha_rec[:12]} != {expected[:12]}", out_sha

    if case is not None and condition is not None and manifest is not None:
        if "context" in ev:
            got_ctx = ev.get("context")
            exp_ctx = _expected_slot_contexts(case, condition, manifest, before)
            if not isinstance(got_ctx, list) or len(got_ctx) != len(exp_ctx):
                return False, f"context count mismatch for condition {condition!r}", out_sha
            for idx, (ctx_item, (exp_cp, exp_csha)) in enumerate(zip(got_ctx, exp_ctx, strict=True)):
                if not isinstance(ctx_item, dict):
                    return False, f"context[{idx}] is not a dict", out_sha
                got_cp = ctx_item.get("path")
                if not isinstance(got_cp, str) or not _same_path(got_cp, exp_cp):
                    return False, f"context[{idx}] path mismatch: {got_cp!r} != {exp_cp!r}", out_sha
                if exp_csha and ctx_item.get("sha256") != exp_csha:
                    return False, f"context[{idx}] sha256 mismatch for {exp_cp}", out_sha
        if "request" in ev and ev["request"] is not None:
            req = ev["request"]
            if not isinstance(req, dict):
                return False, "request is not an object", out_sha
            if "counterbalance" in req and bool(req["counterbalance"]) != (condition == "CB"):
                return False, f"request.counterbalance mismatch for condition {condition!r}", out_sha
            if (
                case["task"] in ("ask", "investigate")
                and "question" in req
                and case.get("question") is not None
                and req.get("question") != case["question"]
            ):
                return False, "request.question mismatch", out_sha
            if case["task"] == "investigate" and "focus" in req and case.get("focus") is not None:
                foc = req.get("focus")
                s, e = case["focus"]
                if (
                    not isinstance(foc, dict)
                    or foc.get("start") is None
                    or foc.get("end") is None
                    or float(foc["start"]) != float(s)
                    or float(foc["end"]) != float(e)
                ):
                    return False, f"request.focus mismatch: {foc!r} != ({s}, {e})", out_sha

    ok_m, reason_m = _model_matches_config(ev, config, allow_endpoint_alias=allow_endpoint_alias)
    if not ok_m:
        return False, reason_m, out_sha
    return True, None, out_sha


def _validate_slot_output(
    path: Path,
    before: Mapping[str, str],
    *,
    case: dict | None = None,
    condition: str | None = None,
    manifest: dict | None = None,
    config: Mapping[str, object] | None = None,
    allow_endpoint_alias: bool = False,
) -> tuple[bool, str | None]:
    ok, reason, _ = _validate_slot_output_with_sha(
        path,
        before,
        case=case,
        condition=condition,
        manifest=manifest,
        config=config,
        allow_endpoint_alias=allow_endpoint_alias,
    )
    return ok, reason


def _validate_existing_slot(
    out: Path,
    *,
    case: dict,
    condition: str,
    manifest: dict,
    before: Mapping[str, str],
    identity: Mapping[str, object],
    identity_digest: str,
    allow_legacy: bool,
) -> tuple[bool, str | None]:
    if not out.is_file():
        return False, "output file missing"
    log_path = out.with_suffix(".log.json")
    if not log_path.is_file():
        return False, f"companion log missing: {log_path.name}"
    try:
        log_data = json.loads(log_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"corrupt companion log {log_path.name}: {exc}"
    if not isinstance(log_data, dict):
        return False, f"corrupt companion log {log_path.name}: non-dict"
    if type(log_data.get("exit")) is not int or log_data.get("exit") != 0:
        return False, f"companion log {log_path.name} recorded exit={log_data.get('exit')!r}"
    if log_data.get("case") != case["id"] or log_data.get("condition") != condition:
        return (
            False,
            f"companion log slot ({log_data.get('case')!r}, {log_data.get('condition')!r}) "
            f"!= ({case['id']!r}, {condition!r})",
        )
    argv = log_data.get("argv")
    if not isinstance(argv, list):
        return False, f"companion log {log_path.name} missing argv"
    argv_ok, argv_err = _argv_matches_slot(argv, case, condition, manifest, out)
    if not argv_ok:
        return False, f"companion log {log_path.name}: {argv_err}"

    curr_cfg = identity.get("config")
    cfg_map = curr_cfg if isinstance(curr_cfg, Mapping) else {}
    slot_name = f"{case['id']}__{condition}"
    receipt = log_data.get("receipt")
    has_verified_receipt = False
    if receipt is not None:
        if not isinstance(receipt, dict):
            return False, f"companion log {log_path.name} has non-object receipt"
        if receipt.get("schema") != _SLOT_RECEIPT_SCHEMA:
            return False, f"unsupported receipt schema {receipt.get('schema')!r}"
        if receipt.get("slot") != slot_name:
            return False, f"receipt slot {receipt.get('slot')!r} != {slot_name!r}"
        if receipt.get("run_identity_sha256") != identity_digest:
            return False, "receipt run_identity_sha256 mismatch"
        has_verified_receipt = True
    else:
        if not allow_legacy:
            return False, f"companion log {log_path.name} lacks slot receipt"
        logged_cfg = _extract_argv_config(argv)
        exp_legacy_cfg = _expected_legacy_argv_config(cfg_map)
        for k, exp_v in exp_legacy_cfg.items():
            if logged_cfg.get(k) != exp_v:
                return False, f"legacy log {log_path.name} {k}={logged_cfg.get(k)!r} != current {exp_v!r}"

    ok_out, err_out, out_sha = _validate_slot_output_with_sha(
        out,
        before,
        case=case,
        condition=condition,
        manifest=manifest,
        config=cfg_map,
        allow_endpoint_alias=has_verified_receipt and bool(cfg_map.get("endpoint")),
    )
    if not ok_out:
        return False, err_out
    if has_verified_receipt:
        assert isinstance(receipt, dict)
        rec_sha = receipt.get("output_sha256")
        if not isinstance(rec_sha, str) or out_sha != rec_sha:
            return (
                False,
                f"receipt output_sha256 mismatch: {str(out_sha)[:12]} != {str(rec_sha)[:12]}",
            )
    return True, None


def _quarantine_files(
    run_dir: Path,
    invocation_id: str,
    files: list[Path],
    *,
    reason: str,
    details: dict[str, object] | None = None,
) -> Path:
    with _QUARANTINE_LOCK:
        qdir = run_dir / "quarantine" / invocation_id
        qdir.mkdir(parents=True, exist_ok=True)
        moved: list[str] = []
        for src in files:
            if not src.exists():
                continue
            dst = qdir / src.name
            if dst.exists():
                dst = qdir / f"{src.stem}-{uuid.uuid4().hex[:6]}{src.suffix}"
            shutil.move(str(src), str(dst))
            moved.append(dst.name)
        record: dict[str, object] = {
            "invocation_id": invocation_id,
            "reason": reason,
            "files": moved,
            "ts": round(time.time(), 3),
        }
        if details:
            record["details"] = details
        reason_path = qdir / "reason.json"
        existing: list[dict[str, object]] = []
        if reason_path.is_file():
            try:
                prev = json.loads(reason_path.read_text(encoding="utf-8"))
                existing = prev if isinstance(prev, list) else [prev]
            except (OSError, json.JSONDecodeError):
                existing = []
        existing.append(record)
        _atomic_write_text(reason_path, json.dumps(existing, indent=2, sort_keys=True) + "\n")
        return qdir


def _write_cli_shim(run_dir: Path) -> Path:
    shim = run_dir / ".gemini-cache-shim"
    proxy_script = Path(__file__).resolve().parent / "cache_proxy.py"
    _atomic_write_text(
        shim,
        f'#!/bin/sh\nexec {sys.executable!r} {str(proxy_script)!r} --cli-shim "$@"\n',
    )
    shim.chmod(shim.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return shim


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["pilot", "holdout", "all", "canary"], required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--cli", required=True)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--match", default="")
    parser.add_argument("--cache", action="store_true", help="enable cross-run provider Model Output Caching")
    parser.add_argument("--cache-dir", default="", help="cross-run cache dir (default: $EVAL_DIR/cache)")
    parser.add_argument("--preset", default=None, help="agent-listening --preset value")
    parser.add_argument("--endpoint", default=None, help="OpenAI-compatible endpoint URL")
    parser.add_argument("--model", default=None, help="agent-listening --model value")
    parser.add_argument("--thinking", default=None, help="agent-listening --thinking value")
    parser.add_argument("--api-key-env", default=None, help="agent-listening --api-key-env value")
    parser.add_argument("--sidecar", default=None, help="agent-listening --sidecar URL")
    args = parser.parse_args()

    manifest_path = EVAL_DIR / "build-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    run_dir = EVAL_DIR / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    key_file = os.environ.get("AGENT_LISTENING_EVAL_KEY_FILE")
    if key_file:
        env["GEMINI_API_KEY"] = Path(key_file).read_text().strip()

    all_cases = corpus.cases()
    split_cases: list[dict] = []
    planned_slots: list[tuple[str, str]] = []
    matched_slots: list[tuple[dict, str, Path]] = []
    if args.split == "canary":
        seen_ids: set[str] = set()
        for case, condition in canary.canary_jobs(all_cases):
            if case["id"] not in seen_ids:
                split_cases.append(case)
                seen_ids.add(case["id"])
            planned_slots.append((case["id"], condition))
            if args.match and not re.search(args.match, case["id"]):
                continue
            out = run_dir / f"{case['id']}__{condition}.json"
            matched_slots.append((case, condition, out))
    else:
        for case in all_cases:
            if args.split != "all" and case["split"] != args.split:
                continue
            split_cases.append(case)
            for condition in case["conditions"]:
                planned_slots.append((case["id"], condition))
                if args.match and not re.search(args.match, case["id"]):
                    continue
                out = run_dir / f"{case['id']}__{condition}.json"
                matched_slots.append((case, condition, out))

    before = fingerprint(manifest)
    manifest_mismatches = _verify_manifest_files(manifest, before)
    if manifest_mismatches:
        raise SystemExit(
            "BUILD MANIFEST AUDIO MISMATCH (stimulus files differ from build-manifest.json):\n  - "
            + "\n  - ".join(manifest_mismatches)
        )
    identity = _build_run_identity(
        args,
        manifest_path,
        split_cases,
        before,
        env=env,
        planned_slots=planned_slots if args.split == "canary" else None,
    )
    identity_digest = _identity_digest(identity)
    valid_case_ids = {c["id"] for c in split_cases}
    cases_by_id = {c["id"]: c for c in split_cases}
    id_file_exists = (run_dir / "run-identity.json").is_file()
    has_pending = any(
        not _validate_existing_slot(
            out,
            case=case,
            condition=condition,
            manifest=manifest,
            before=before,
            identity=identity,
            identity_digest=identity_digest,
            allow_legacy=not id_file_exists,
        )[0]
        for case, condition, out in matched_slots
    )
    lock_state = _verify_or_lock_run_dir(
        run_dir,
        identity,
        before,
        valid_case_ids,
        has_pending_jobs=has_pending,
        cases_by_id=cases_by_id,
        manifest=manifest,
    )
    adopted_from_legacy = bool(lock_state.get("adopted_from_legacy"))
    legacy_slots_raw = lock_state.get("legacy_slots")
    legacy_slots: frozenset[str] | None = (
        legacy_slots_raw if isinstance(legacy_slots_raw, frozenset) else None
    )

    invocation_id = f"{int(time.time())}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    effective_cfg = identity["config"]
    assert isinstance(effective_cfg, dict)

    upstream_endpoint = args.endpoint or env.get("AGENT_LISTENING_ENDPOINT") or None
    effective_endpoint = args.endpoint
    effective_gemini_api: str | None = None
    proxy: cache_proxy.CacheProxyServer | None = None
    stats_path: Path | None = None
    if args.cache:
        cache_dir = Path(args.cache_dir) if args.cache_dir else (EVAL_DIR / "cache")
        stats_path = run_dir / "cache-ledger.jsonl"
        real_gemini = env.get("AGENT_LISTENING_GEMINI_API") or shutil.which("gemini-api") or "gemini-api"
        env["AGENT_LISTENING_EVAL_REAL_GEMINI_API"] = real_gemini
        env["AGENT_LISTENING_EVAL_CACHE_DIR"] = str(cache_dir)
        env["AGENT_LISTENING_EVAL_CACHE_STATS"] = str(stats_path)
        shim = _write_cli_shim(run_dir)
        effective_gemini_api = str(shim)
        decisions_up = env.get(
            "AGENT_LISTENING_DECISIONS_URL",
            "https://generativelanguage.googleapis.com/v1beta/decisions",
        )
        proxy = cache_proxy.CacheProxyServer(
            cache_dir=cache_dir,
            decisions_upstream=decisions_up,
            openai_upstream=upstream_endpoint,
            stats_path=stats_path,
        ).start()
        env["AGENT_LISTENING_DECISIONS_URL"] = proxy.decisions_url
        if upstream_endpoint:
            effective_endpoint = proxy.openai_base_url
            if "AGENT_LISTENING_ENDPOINT" in env:
                env["AGENT_LISTENING_ENDPOINT"] = proxy.openai_base_url

    stage_dir = run_dir / ".staging" / invocation_id

    def _slot_allows_legacy(slot_name: str) -> bool:
        if not adopted_from_legacy:
            return False
        return legacy_slots is None or slot_name in legacy_slots

    def execute(job: tuple[dict, str, Path]) -> dict[str, object]:
        case, condition, out = job
        slot_name = f"{case['id']}__{condition}"
        allow_legacy = _slot_allows_legacy(slot_name)
        try:
            with _slot_lock(run_dir, slot_name):
                ok_existing, reason_existing = _validate_existing_slot(
                    out,
                    case=case,
                    condition=condition,
                    manifest=manifest,
                    before=before,
                    identity=identity,
                    identity_digest=identity_digest,
                    allow_legacy=allow_legacy,
                )
                if ok_existing:
                    return {
                        "status": "reused",
                        "case": case["id"],
                        "condition": condition,
                        "slot": slot_name,
                        "out": out,
                        "ok": True,
                        "reason": None,
                        "line": None,
                    }

                log_path = out.with_suffix(".log.json")
                stale_files = [p for p in (out, log_path) if p.exists()]
                if stale_files:
                    stale_reason = (
                        "invalid_existing_slot_on_resume"
                        if out.exists()
                        else "orphan_slot_log_without_output"
                    )
                    _quarantine_files(
                        run_dir,
                        invocation_id,
                        stale_files,
                        reason=stale_reason,
                        details={"slot": out.name, "error": reason_existing},
                    )

                stage_dir.mkdir(parents=True, exist_ok=True)
                staged_out = stage_dir / out.name
                staged_out.unlink(missing_ok=True)
                cmd = commands(
                    case,
                    condition,
                    manifest,
                    args.cli,
                    staged_out,
                    preset=args.preset,
                    endpoint=effective_endpoint,
                    model=args.model,
                    thinking=args.thinking,
                    api_key_env=args.api_key_env,
                    gemini_api=effective_gemini_api,
                    sidecar=args.sidecar,
                )
                started = time.monotonic()
                try:
                    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
                    returncode = proc.returncode
                    stdout_tail = proc.stdout[-2000:]
                    stderr_tail = proc.stderr[-4000:]
                    timed_out = False
                except subprocess.TimeoutExpired as exc:
                    returncode = -1
                    raw_out = exc.stdout or ""
                    raw_err = exc.stderr or ""
                    stdout_tail = (
                        raw_out.decode("utf-8", errors="replace") if isinstance(raw_out, bytes) else raw_out
                    )[-2000:]
                    stderr_tail = (
                        raw_err.decode("utf-8", errors="replace") if isinstance(raw_err, bytes) else raw_err
                    )[-4000:]
                    timed_out = True
                wall_s = round(time.monotonic() - started, 2)
                logged_argv = _sanitize_argv_for_log(cmd[1:])
                # Record final destination path in log argv for readability and legacy parity.
                if "--out" in logged_argv:
                    out_idx = logged_argv.index("--out")
                    if out_idx + 1 < len(logged_argv):
                        logged_argv[out_idx + 1] = str(out)

                ok = (not timed_out) and (returncode == 0)
                reason: str | None = (
                    "subprocess timed out after 1800s"
                    if timed_out
                    else (None if ok else f"exit {returncode}")
                )
                out_sha: str | None = None
                input_mutated = False
                if ok:
                    ok, reason, out_sha = _validate_slot_output_with_sha(
                        staged_out,
                        before,
                        case=case,
                        condition=condition,
                        manifest=manifest,
                        config=effective_cfg,
                        allow_endpoint_alias=bool(effective_cfg.get("endpoint")),
                    )
                if ok:
                    watched_paths = [p for p, _ in _expected_slot_inputs(case, manifest, before)] + [
                        cp for cp, csha in _expected_slot_contexts(case, condition, manifest, before) if csha
                    ]
                    for in_path in watched_paths:
                        p_obj = Path(in_path)
                        if (not p_obj.is_file()) or before.get(in_path) != sha256(p_obj):
                            ok = False
                            input_mutated = True
                            reason = f"input modified during job: {in_path}"
                            break

                log: dict[str, object] = {
                    "case": case["id"],
                    "condition": condition,
                    "argv": logged_argv,
                    "exit": returncode,
                    "wall_s": wall_s,
                    "stdout": stdout_tail,
                    "stderr": stderr_tail,
                }
                if ok:
                    assert out_sha is not None
                    log["receipt"] = {
                        "schema": _SLOT_RECEIPT_SCHEMA,
                        "slot": slot_name,
                        "run_identity_sha256": identity_digest,
                        "output_sha256": out_sha,
                        "invocation_id": invocation_id,
                    }
                    _publish_slot_pair(staged_out, out, log)
                    return {
                        "status": "published",
                        "case": case["id"],
                        "condition": condition,
                        "slot": slot_name,
                        "out": out,
                        "ok": True,
                        "reason": None,
                        "exit": returncode,
                        "line": f"{slot_name}: exit {returncode} in {wall_s} s",
                    }

                bad_files: list[Path] = []
                if staged_out.exists():
                    bad_files.append(staged_out)
                log_tmp = stage_dir / f"{staged_out.stem}.log.json"
                _atomic_write_text(log_tmp, json.dumps(log, indent=2) + "\n")
                bad_files.append(log_tmp)
                _quarantine_files(
                    run_dir,
                    invocation_id,
                    bad_files,
                    reason="input_files_changed_during_run" if input_mutated else "unqualified_job_output",
                    details={"slot": out.name, "error": reason},
                )
                return {
                    "status": "failed",
                    "case": case["id"],
                    "condition": condition,
                    "slot": slot_name,
                    "out": out,
                    "ok": False,
                    "reason": reason,
                    "exit": returncode,
                    "line": f"{slot_name}: exit {returncode} in {wall_s} s (quarantined: {reason})",
                }
        except TimeoutError as exc:
            return {
                "status": "failed",
                "case": case["id"],
                "condition": condition,
                "slot": slot_name,
                "out": out,
                "ok": False,
                "reason": str(exc),
                "exit": None,
                "line": f"{slot_name}: lock timeout ({exc})",
            }

    outcomes: list[dict[str, object]] = []
    try:
        if matched_slots:
            with ThreadPoolExecutor(args.jobs) as pool:
                for outcome in pool.map(execute, matched_slots):
                    outcomes.append(outcome)
                    if outcome["line"] is not None:
                        print(outcome["line"], flush=True)
    finally:
        if proxy is not None:
            proxy.stop()

    after = fingerprint(manifest)
    changed = [f for f in before if before[f] != after.get(f)]

    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    staging_root = run_dir / ".staging"
    if staging_root.is_dir():
        with suppress(OSError):
            staging_root.rmdir()

    if stats_path is not None:
        summary = cache_proxy.summarize_stats_ledger(stats_path)
        _atomic_write_text(run_dir / "cache-stats.json", json.dumps(summary, indent=2))
        print("CACHE:", json.dumps(summary["totals"]))

    published_count = sum(1 for oc in outcomes if oc["status"] == "published")
    reused_count = sum(1 for oc in outcomes if oc["status"] == "reused")
    failed_outcomes = [oc for oc in outcomes if oc["status"] == "failed"]

    integrity = {
        "files_checked": len(before),
        "changed": changed,
        "fingerprint_sha256": _fingerprint_digest(before),
        "quarantined_on_change": bool(changed and (published_count or failed_outcomes)),
        "quarantined_jobs": len(failed_outcomes),
        "published": published_count,
        "reused": reused_count,
        "incomplete": bool(changed or failed_outcomes),
    }
    _atomic_write_text(
        run_dir / f"integrity-{int(time.time())}-{uuid.uuid4().hex[:6]}.json",
        json.dumps(integrity, indent=2),
    )

    if changed:
        print(json.dumps({k: v for k, v in integrity.items() if k != "changed"} | {"changed": len(changed)}))
        raise SystemExit(f"ORIGINAL OR CASE FILES CHANGED: {changed}")

    if args.split == "canary":
        report = canary.evaluate_canary(run_dir, all_cases)
        _atomic_write_text(run_dir / "canary-report.json", json.dumps(report, indent=2))
        print("CANARY:", json.dumps({k: v for k, v in report.items() if k != "slots"}))

    print(json.dumps({k: v for k, v in integrity.items() if k != "changed"} | {"changed": len(changed)}))

    if failed_outcomes:
        details = "\n  - ".join(f"{oc['slot']}: {oc['reason']}" for oc in failed_outcomes)
        raise SystemExit(
            f"INCOMPLETE RUN: {len(failed_outcomes)} job(s) failed or were quarantined:\n  - {details}"
        )


if __name__ == "__main__":
    main()
