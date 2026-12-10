"""Provider adapter: gemini-api subprocess (Tier 2) and /v1beta/decisions REST (Tier 1).

Stdlib only; no internal imports.
"""

from __future__ import annotations

import base64
import contextlib
import json
import math
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_SERIES = "0.4"
DECISIONS_MODEL = "gemini-decision-1"
DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"

_VERSION_RE = re.compile(r"(\d+\.\d+\.\d+)")
_FILE_URI_RE = re.compile(r"files/\S+")
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<(?:think|thought)>.*?</(?:think|thought)>", re.DOTALL | re.IGNORECASE)
_RETRY_AFTER_RE = re.compile(r"retry in ((?:\d+(?:\.\d+)?[hms])+)", re.IGNORECASE)
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)([hms])", re.IGNORECASE)

_RETRYABLE_ERRORS = ("rate_limit_error", "server_error", "connection_error")
_RETRYABLE_HTTP_CODES = (429, 500, 502, 503, 504)
_MAX_ATTEMPTS = 3
_RETRY_BACKOFF_S = (15.0, 45.0)
_DECISION_BACKOFF_S = (0.5, 1.5)
_RETRY_AFTER_CAP_S = 90.0
_AUDIO_FORMATS: tuple[tuple[str, str], ...] = (
    (".mp3", "mp3"),
    (".wav", "wav"),
    (".flac", "flac"),
    (".ogg", "ogg"),
    (".oga", "ogg"),
    (".opus", "opus"),
    (".m4a", "m4a"),
    (".aif", "aiff"),
    (".aiff", "aiff"),
)
OPENAI_AUDIO_MODES = ("auto", "input_audio", "audio_url")


class ProviderError(Exception):
    def __init__(self, code: str, message: str, exit_code: int, *, attempts: int = 0) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.exit_code = exit_code
        self.attempts = attempts


@dataclass(frozen=True)
class Reply:
    payload: dict[str, object]
    text: str
    interaction_id: str | None
    usage: dict[str, int]
    latency_s: float
    cli_version: str
    attempts: int
    provider: str = "gemini-api"
    model: str | None = None
    schema_constrained: bool = True


def _hinted_delay_s(message: str) -> float | None:
    """Seconds from a "retry in 19h54m1s" / "1m5s" / "20s" style hint, if present."""
    match = _RETRY_AFTER_RE.search(message)
    if match is None:
        return None
    scales = {"h": 3600.0, "m": 60.0, "s": 1.0}
    return sum(
        float(value) * scales[unit.lower()] for value, unit in _DURATION_PART_RE.findall(match.group(1))
    )


def _retry_delay_s(error: ProviderError, failures: int) -> float | None:
    """Delay before the next attempt; None when a hint exceeds the cap (don't retry)."""
    hinted = _hinted_delay_s(error.message)
    if hinted is not None:
        return hinted if hinted <= _RETRY_AFTER_CAP_S else None
    return _RETRY_BACKOFF_S[min(failures - 1, len(_RETRY_BACKOFF_S) - 1)]


def _run(
    argv: Sequence[str], *, input_text: str | None, timeout_s: float
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            list(argv),
            input=input_text,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError as exc:
        raise ProviderError("PROVIDER_MISSING", f"provider executable not found: {argv[0]}", 1) from exc
    except subprocess.TimeoutExpired as exc:
        raise ProviderError("PROVIDER_TIMEOUT", f"provider call timed out after {timeout_s}s", 1) from exc


def _agent_mode_error(stderr: str, fallback_code: str, exit_code: int) -> ProviderError:
    detail = stderr.strip()
    if detail:
        try:
            body = json.loads(detail)
            return ProviderError(
                str(body.get("error_type") or fallback_code),
                str(body.get("message") or body.get("error") or detail),
                int(body.get("exit_code") or exit_code),
            )
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
    return ProviderError(fallback_code, detail or f"provider exited {exit_code}", exit_code)


def version(executable: str) -> str:
    proc = _run([executable, "--version"], input_text=None, timeout_s=30)
    if proc.returncode != 0:
        raise _agent_mode_error(proc.stderr, "PROVIDER_ERROR", proc.returncode)
    match = _VERSION_RE.search(proc.stdout)
    if match is None:
        raise ProviderError("PROVIDER_BAD_OUTPUT", f"cannot parse version output: {proc.stdout.strip()!r}", 1)
    return match.group(1)


_CRED_SOURCE_RE = re.compile(r"\[\s*([A-Za-z_-]+)\s*\]")


def credential_status(executable: str) -> str:
    """'configured' or 'missing' per `whoami`; never touches key material."""
    try:
        proc = _run([executable, "whoami"], input_text=None, timeout_s=30)
    except ProviderError:
        return "missing"
    if proc.returncode != 0:
        return "missing"
    in_credentials = False
    for line in proc.stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("Credentials:"):
            in_credentials = True
            continue
        if not in_credentials:
            continue
        match = _CRED_SOURCE_RE.search(stripped)
        if match and match.group(1).lower() != "unset":
            return "configured"
    return "missing"


def _upload(executable: str, path: Path, timeout_s: float) -> str:
    proc = _run([executable, "files", "upload", str(path), "--wait"], input_text=None, timeout_s=timeout_s)
    if proc.returncode != 0:
        raise _agent_mode_error(proc.stderr, "PROVIDER_UPLOAD_FAILED", proc.returncode)
    match = _FILE_URI_RE.search(proc.stdout)
    if match is None:
        raise ProviderError(
            "PROVIDER_BAD_OUTPUT", f"files upload returned no files/<id>: {proc.stdout.strip()!r}", 1
        )
    return match.group(0)


def _delete(executable: str, file_uri: str) -> None:
    with contextlib.suppress(ProviderError):
        _run([executable, "files", "delete", file_uri], input_text=None, timeout_s=60)


def _model_text(interaction: Mapping[str, object]) -> str:
    parts = []
    steps = interaction.get("steps")
    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, dict) or step.get("type") != "model_output":
                continue
            content = step.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                if (
                    isinstance(item, dict)
                    and item.get("type") == "text"
                    and isinstance(item.get("text"), str)
                ):
                    parts.append(item["text"])
    return "".join(parts)


def _opt_nonneg_int(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, float):
        return max(0, int(value)) if math.isfinite(value) else None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return max(0, int(stripped))
        except ValueError:
            return None
    return None


def _nonneg_int(*values: object) -> int:
    for value in values:
        parsed = _opt_nonneg_int(value)
        if parsed is not None:
            return parsed
    return 0


def _map_usage(raw: object) -> dict[str, int]:
    usage = raw if isinstance(raw, dict) else {}
    audio_tokens = 0
    by_modality = usage.get("input_tokens_by_modality")
    if isinstance(by_modality, list):
        for entry in by_modality:
            if isinstance(entry, dict) and entry.get("modality") == "audio":
                audio_tokens += _nonneg_int(entry.get("tokens"), entry.get("token_count"))
    return {
        "input_tokens": _nonneg_int(usage.get("total_input_tokens")),
        "audio_tokens": audio_tokens,
        "output_tokens": _nonneg_int(usage.get("total_output_tokens")),
        "thought_tokens": _nonneg_int(usage.get("total_thought_tokens")),
    }


def _parse_json_object(
    raw_text: str, code: str, label: str, *, preview: str | None = None
) -> dict[str, object]:
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        shown = raw_text if preview is None else preview
        raise ProviderError(code, f"{label} is not JSON: {shown[:200]!r}", 1) from exc
    if not isinstance(parsed, dict):
        raise ProviderError(code, f"{label} is not a JSON object", 1)
    return parsed


def _post_json_retry(
    url: str,
    payload_obj: Mapping[str, object],
    headers: Mapping[str, str],
    *,
    timeout_s: float,
    sleep: Callable[[float], object],
    http_code_fn: Callable[[int], str],
    conn_code: str,
    bad_out_code: str,
    err_limit: int,
    label: str,
) -> tuple[dict[str, object], int]:
    data = json.dumps(payload_obj, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=dict(headers), method="POST")
    attempts = 0
    while True:
        attempts += 1
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw_text = resp.read().decode("utf-8")
            break
        except urllib.error.HTTPError as exc:
            err_body = ""
            with contextlib.suppress(Exception):
                err_body = exc.read().decode("utf-8", errors="replace")
            if exc.code in _RETRYABLE_HTTP_CODES and attempts < _MAX_ATTEMPTS:
                sleep(_DECISION_BACKOFF_S[min(attempts - 1, len(_DECISION_BACKOFF_S) - 1)])
                continue
            code = "PROVIDER_AUTH" if exc.code in (401, 403) else http_code_fn(exc.code)
            raise ProviderError(
                code,
                f"HTTP {exc.code}: {err_body[:err_limit]}",
                3 if code == "PROVIDER_AUTH" else 1,
                attempts=attempts,
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempts < _MAX_ATTEMPTS:
                sleep(_DECISION_BACKOFF_S[min(attempts - 1, len(_DECISION_BACKOFF_S) - 1)])
                continue
            raise ProviderError(conn_code, str(exc), 1, attempts=attempts) from exc
    return _parse_json_object(raw_text, bad_out_code, label), attempts


def _get_json_probe(
    url: str, *, headers: Mapping[str, str], timeout_s: float, endpoint_name: str
) -> tuple[bool, object, str]:
    req = urllib.request.Request(url, headers=dict(headers), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return False, None, f"HTTP {exc.code}"
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return False, None, str(exc)
    try:
        return True, json.loads(raw), "ok"
    except json.JSONDecodeError:
        return False, None, f"non-JSON {endpoint_name} response"


def _strip_fence(text: str) -> str:
    stripped = text.strip()
    match = _FENCE_RE.match(stripped)
    if match is not None:
        return match.group(1)
    return stripped


def listen(
    *,
    executable: str,
    model: str,
    thinking: str,
    system: str,
    prompt: str,
    audio: Sequence[Path],
    schema: Mapping[str, object],
    images: Sequence[Path] = (),
    timeout_s: float = 900,
    inline_limit_bytes: int = 14_000_000,
    sleep: Callable[[float], object] = time.sleep,
) -> Reply:
    """One non-streaming structured `gemini-api generate` call with bounded retries."""
    cli_version = version(executable)
    if cli_version.split(".")[:2] != SUPPORTED_SERIES.split("."):
        raise ProviderError(
            "PROVIDER_UNSUPPORTED",
            f"gemini-api {cli_version} unsupported (need {SUPPORTED_SERIES}.x)",
            3,
        )
    uploads: list[str] = []
    inputs: list[str] = []
    try:
        paths = [Path(p) for p in (*audio, *images)]
        upload_all = sum(p.stat().st_size for p in paths) > inline_limit_bytes
        for p in paths:
            if upload_all:
                uploads.append(_upload(executable, p, timeout_s))
                inputs.append(uploads[-1])
            else:
                inputs.append(str(p))
        body = json.dumps(
            {
                "generation_config": {"thinking_level": thinking},
                "response_format": {"type": "text", "mime_type": "application/json", "schema": dict(schema)},
                "response_mime_type": "application/json",
            }
        )
        argv = [executable, "generate", prompt, "-m", model, "--system", system]
        for item in inputs:
            argv += ["-i", item]
        argv += ["--body", "@-", "--stream=false", "-o", "json", "--agent-mode"]
        started = time.monotonic()
        attempts = 0
        while True:
            attempts += 1
            proc = _run(argv, input_text=body, timeout_s=timeout_s)
            if proc.returncode != 0:
                code = "PROVIDER_AUTH" if proc.returncode == 3 else "PROVIDER_ERROR"
                error = _agent_mode_error(proc.stderr, code, proc.returncode)
                if error.code in _RETRYABLE_ERRORS and attempts < _MAX_ATTEMPTS:
                    delay = _retry_delay_s(error, attempts)
                    if delay is not None:
                        sleep(delay)
                        continue
                raise error
            break
        latency_s = time.monotonic() - started
        interaction = _parse_json_object(proc.stdout, "PROVIDER_BAD_OUTPUT", "provider stdout")
        text = _model_text(interaction)
        payload = _parse_json_object(
            _strip_fence(text), "PROVIDER_BAD_PAYLOAD", "model reply text", preview=text
        )
        raw_id = interaction.get("id")
        return Reply(
            payload=payload,
            text=text,
            interaction_id=str(raw_id) if raw_id is not None else None,
            usage=_map_usage(interaction.get("usage")),
            latency_s=latency_s,
            cli_version=cli_version,
            attempts=attempts,
            provider="gemini-api",
            model=model,
            schema_constrained=True,
        )
    finally:
        for file_uri in uploads:
            _delete(executable, file_uri)


@dataclass(frozen=True)
class DecisionReply:
    answers: Mapping[str, Mapping[str, object]]
    usage: dict[str, int]
    latency_s: float
    model: str
    attempts: int


def decisions_api_key(executable: str = "gemini-api") -> str | None:
    """Return API key for /v1beta/decisions, or None when disabled or unavailable."""
    if os.environ.get("AGENT_LISTENING_DISABLE_DECISIONS") == "1":
        return None
    if Path(executable).name not in ("gemini-api", "gemini-api.exe") and not os.environ.get(
        "AGENT_LISTENING_DECISIONS_URL"
    ):
        return None
    key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    return key or None


def decisions_available(executable: str = "gemini-api") -> bool:
    return decisions_api_key(executable) is not None


def _audio_format_name(path: Path, *, default: str = "wav") -> str:
    suffix = path.suffix.lower()
    for ext, fmt in _AUDIO_FORMATS:
        if suffix == ext:
            return fmt
    return default


def _audio_mime_type(path: Path) -> str:
    return f"audio/{_audio_format_name(path, default='flac')}"


def _image_mime_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".jpg", ".jpeg"):
        return "image/jpeg"
    if suffix == ".webp":
        return "image/webp"
    return "image/png"


def _encode_decision_blocks(blocks: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for block in blocks:
        btype = block.get("type")
        if btype in ("audio_path", "image_path"):
            raw_path = block.get("path")
            if not isinstance(raw_path, (str, Path)):
                raise ProviderError("DECISIONS_BAD_INPUT", f"{btype} block missing path", 1)
            p = Path(raw_path)
            is_audio = btype == "audio_path"
            mime = str(block.get("mime_type") or (_audio_mime_type(p) if is_audio else _image_mime_type(p)))
            encoded = base64.b64encode(p.read_bytes()).decode("ascii")
            out.append({"type": "audio" if is_audio else "image", "data": encoded, "mime_type": mime})
        else:
            out.append(dict(block))
    return out


def decide(
    *,
    input_blocks: Sequence[Mapping[str, object]],
    questions: Mapping[str, Mapping[str, object]],
    model: str = DECISIONS_MODEL,
    api_key: str | None = None,
    url: str | None = None,
    timeout_s: float = 30.0,
    sleep: Callable[[float], object] = time.sleep,
) -> DecisionReply:
    """Single-pass calibrated Decisions API call over /v1beta/decisions (0 output tokens)."""
    key = (api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not key:
        raise ProviderError("PROVIDER_AUTH", "GEMINI_API_KEY is not configured for Decisions API", 3)
    if not questions:
        raise ProviderError("DECISIONS_BAD_INPUT", "questions must be non-empty", 1)
    endpoint = url or os.environ.get("AGENT_LISTENING_DECISIONS_URL") or DECISIONS_URL
    started = time.monotonic()
    body, attempts = _post_json_retry(
        endpoint,
        {
            "model": model,
            "input": _encode_decision_blocks(input_blocks),
            "questions": {k: dict(v) for k, v in questions.items()},
        },
        {"x-goog-api-key": key, "Content-Type": "application/json"},
        timeout_s=timeout_s,
        sleep=sleep,
        http_code_fn=lambda _: "DECISIONS_HTTP_ERROR",
        conn_code="DECISIONS_CONNECTION_ERROR",
        bad_out_code="DECISIONS_BAD_OUTPUT",
        err_limit=300,
        label="decisions response",
    )
    latency_s = time.monotonic() - started
    raw_answers = body.get("answers")
    if not isinstance(raw_answers, dict):
        raise ProviderError("DECISIONS_BAD_OUTPUT", "decisions response missing answers map", 1)
    answers: dict[str, Mapping[str, object]] = {
        str(k): v for k, v in raw_answers.items() if isinstance(v, Mapping)
    }
    usage = _map_usage(body.get("usage"))
    usage["output_tokens"] = 0
    usage["thought_tokens"] = 0
    return DecisionReply(
        answers=answers,
        usage=usage,
        latency_s=latency_s,
        model=model,
        attempts=attempts,
    )


def decide_optional(
    *,
    executable: str = "gemini-api",
    input_blocks: Sequence[Mapping[str, object]],
    questions: Mapping[str, Mapping[str, object]],
    model: str = DECISIONS_MODEL,
    timeout_s: float = 30.0,
) -> DecisionReply | None:
    """Gracefully return None when Decisions API key is absent or request fails."""
    key = decisions_api_key(executable)
    if key is None:
        return None
    try:
        return decide(
            input_blocks=input_blocks,
            questions=questions,
            model=model,
            api_key=key,
            timeout_s=timeout_s,
        )
    except (ProviderError, OSError):
        return None


def validate_http_url(base_url: str, *, code: str = "BAD_URL", label: str = "URL") -> str:
    """Validate and normalize an http:// or https:// base URL."""
    raw = base_url.strip().rstrip("/")
    if not raw:
        raise ProviderError(code, f"{label} is empty", 2)
    if any(ch.isspace() for ch in raw):
        raise ProviderError(code, f"invalid {label} {base_url!r}: whitespace not allowed", 2)
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc or not parsed.hostname:
        raise ProviderError(
            code, f"invalid {label} {base_url!r}: expected http:// or https:// URL with host", 2
        )
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ProviderError(code, f"invalid {label} {base_url!r}: {exc}", 2) from exc
    return raw


def _openai_urls(base_url: str) -> tuple[str, str]:
    """Normalize an OpenAI-compatible base URL into (models_url, chat_completions_url)."""
    raw = validate_http_url(base_url, code="OPENAI_BAD_ENDPOINT", label="OpenAI-compatible endpoint URL")
    if raw.endswith("/chat/completions"):
        root = raw[: -len("/chat/completions")]
        return f"{root}/models", raw
    if raw.endswith("/v1"):
        return f"{raw}/models", f"{raw}/chat/completions"
    return f"{raw}/v1/models", f"{raw}/v1/chat/completions"


def _openai_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    token = (api_key or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def resolve_openai_api_key(api_key_env: str | None = None) -> str | None:
    """Resolve optional Bearer token from the named env var (never touches CLI secrets)."""
    if api_key_env:
        val = (os.environ.get(api_key_env) or "").strip()
        return val or None
    val = (os.environ.get("AGENT_LISTENING_API_KEY") or "").strip()
    return val or None


def probe_openai(
    base_url: str,
    *,
    api_key: str | None = None,
    timeout_s: float = 10.0,
) -> tuple[bool, tuple[str, ...], str]:
    """Probe GET /v1/models on an OpenAI-compatible server."""
    try:
        models_url, _ = _openai_urls(base_url)
    except ProviderError as exc:
        return False, (), exc.message
    headers = {"Accept": "application/json"}
    if api_key and api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    ok, body, detail = _get_json_probe(
        models_url, headers=headers, timeout_s=timeout_s, endpoint_name="/v1/models"
    )
    if not ok:
        return False, (), detail
    models: list[str] = []
    if isinstance(body, dict) and isinstance(body.get("data"), list):
        for item in body["data"]:
            if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip():
                models.append(item["id"].strip())
    return True, tuple(models), "ok"


def _strip_thinking_and_fence(text: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    fenced = _strip_fence(cleaned)
    if fenced.startswith("{"):
        return fenced
    start = fenced.find("{")
    end = fenced.rfind("}")
    if start != -1 and end > start:
        return fenced[start : end + 1]
    return fenced


def _schema_vocabulary_hint(schema: Mapping[str, object]) -> str:
    """Two-layer structured output: expose exact enum values in prompt text alongside grammar masks."""
    props = schema.get("properties")
    if not isinstance(props, Mapping):
        return ""
    lines = ["Return a single JSON object conforming strictly to this output contract:"]
    req = schema.get("required")
    if isinstance(req, list):
        lines.append(f"- Required top-level keys: {', '.join(str(k) for k in req)}.")
    claims_prop = props.get("claims")
    if isinstance(claims_prop, Mapping):
        items = claims_prop.get("items")
        cprops = items.get("properties") if isinstance(items, Mapping) else None
        if isinstance(cprops, Mapping):
            lines.append(f"- Each item in `claims` has keys: {', '.join(str(k) for k in cprops)}.")
            for field in cprops:
                fspec = cprops.get(field)
                if isinstance(fspec, Mapping) and isinstance(fspec.get("enum"), list):
                    vals = ", ".join(str(v) for v in fspec["enum"])
                    lines.append(f"  - `{field}` enum: {vals}.")
            loci_spec = cprops.get("loci")
            if isinstance(loci_spec, Mapping):
                litems = loci_spec.get("items")
                lprops = litems.get("properties") if isinstance(litems, Mapping) else None
                if isinstance(lprops, Mapping):
                    clip_spec = lprops.get("clip")
                    clip_vals = (
                        ", ".join(str(v) for v in clip_spec["enum"])
                        if isinstance(clip_spec, Mapping) and isinstance(clip_spec.get("enum"), list)
                        else "A"
                    )
                    lines.append(
                        f"  - Each `loci` object has required keys `clip` (one of: {clip_vals}), "
                        "`start` (number, seconds), `end` (number, seconds), optional `voice` (string)."
                    )
    assess_prop = props.get("assessments")
    if isinstance(assess_prop, Mapping):
        aitems = assess_prop.get("items")
        aprops = aitems.get("properties") if isinstance(aitems, Mapping) else None
        if isinstance(aprops, Mapping):
            lines.append(
                "- Each item in `assessments` has keys: target, verdict, claims (array of ints), note."
            )
            for field in ("target", "verdict"):
                fspec = aprops.get(field)
                if isinstance(fspec, Mapping) and isinstance(fspec.get("enum"), list):
                    vals = ", ".join(str(v) for v in fspec["enum"])
                    lines.append(f"  - `{field}` enum: {vals}.")
    return "\n".join(lines)


def _openai_audio_part(path: Path, audio_mode: str) -> dict[str, object]:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    if audio_mode == "audio_url":
        mime = _audio_mime_type(path)
        return {"type": "audio_url", "audio_url": {"url": f"data:{mime};base64,{b64}"}}
    return {"type": "input_audio", "input_audio": {"data": b64, "format": _audio_format_name(path)}}


def _openai_image_part(path: Path) -> dict[str, object]:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    mime = _image_mime_type(path)
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def _map_openai_usage(raw: object) -> dict[str, int]:
    usage = raw if isinstance(raw, dict) else {}
    in_tok = _nonneg_int(usage.get("prompt_tokens"), usage.get("input_tokens"))
    out_tok = _nonneg_int(usage.get("completion_tokens"), usage.get("output_tokens"))
    audio_tok = 0
    in_details = usage.get("prompt_tokens_details")
    if isinstance(in_details, dict):
        audio_tok = _nonneg_int(in_details.get("audio_tokens"))
    th_tok = 0
    out_details = usage.get("completion_tokens_details")
    if isinstance(out_details, dict):
        th_tok = _nonneg_int(out_details.get("reasoning_tokens"))
    return {
        "input_tokens": in_tok,
        "audio_tokens": audio_tok,
        "output_tokens": out_tok,
        "thought_tokens": th_tok,
    }


def _openai_reply_text(body: Mapping[str, object]) -> str:
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProviderError("PROVIDER_BAD_OUTPUT", "OpenAI-compatible response missing choices", 1)
    first = choices[0]
    if not isinstance(first, Mapping):
        raise ProviderError("PROVIDER_BAD_OUTPUT", "OpenAI-compatible choice is not an object", 1)
    msg = first.get("message")
    if not isinstance(msg, Mapping):
        raise ProviderError("PROVIDER_BAD_OUTPUT", "OpenAI-compatible choice missing message", 1)
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    raise ProviderError("PROVIDER_BAD_OUTPUT", "OpenAI-compatible message content missing text", 1)


def _post_openai_json(
    url: str,
    payload_obj: Mapping[str, object],
    *,
    api_key: str | None,
    timeout_s: float,
    sleep: Callable[[float], object],
) -> tuple[dict[str, object], int]:
    return _post_json_retry(
        url,
        payload_obj,
        _openai_headers(api_key),
        timeout_s=timeout_s,
        sleep=sleep,
        http_code_fn=lambda code: f"OPENAI_HTTP_{code}",
        conn_code="OPENAI_CONNECTION_ERROR",
        bad_out_code="PROVIDER_BAD_OUTPUT",
        err_limit=400,
        label="OpenAI-compatible response",
    )


_PART_TOKEN_RE = re.compile(r"\b(input_audio|audio_url|image_url|input_image|images?|audios?|vision|text)\b")
_GRAMMAR_CUE_RE = re.compile(
    r"\b(response_format|json_schema|json_object|grammar(?:-based)?|structured\s+outputs?|guided_json)\b"
)
_COUNT_LIMIT_RE = re.compile(r"\bat most\s+\d+\s+(image|audio|video|file)")
_SUPPORTED_LIST_RE = re.compile(
    r"(supported values?|supported types?|allowed values?|allowed types?|expected|must be one of|"
    r"one of|only supports?|supports? only|accepted)"
)
_REJECT_CUE_RE = re.compile(
    r"(not supported|unsupported|does not support|doesn't support|not allowed|disallowed|invalid|"
    r"unknown|unexpected|unrecognized|disabled|cannot|can't|rejected|no vision|without vision)"
)
_IMAGE_TOKENS = frozenset({"image_url", "input_image", "image", "images", "vision"})
_AUDIO_PART_TOKENS = frozenset({"input_audio", "audio_url"})
OPENAI_REJECTIONS = ("audio-limit", "image", "audio-format", "other")


def classify_openai_rejection(code: str, message: str) -> str:
    """Classify an OpenAI-compatible 4xx rejection by refused request item."""
    low = message.lower()
    limit = _COUNT_LIMIT_RE.search(low)
    if limit is not None:
        return "image" if limit.group(1) == "image" else "audio-limit"
    got = re.search(r"\bgot\b(.*)$", low)
    listed = _SUPPORTED_LIST_RE.search(low)
    if got is not None:
        refused_text = got.group(1)
        supported_text = low[: got.start()]
    elif listed is not None:
        refused_text = low[: listed.start()]
        supported_text = low[listed.end() :]
    else:
        refused_text, supported_text = low, ""
    refused = set(_PART_TOKEN_RE.findall(refused_text))
    supported = set(_PART_TOKEN_RE.findall(supported_text))
    grammar_m = _GRAMMAR_CUE_RE.search(refused_text)
    if grammar_m is not None:
        subject = re.split(r"\b(?:with|for|when|in)\b", refused_text, maxsplit=1)[0]
        if _GRAMMAR_CUE_RE.search(subject):
            return "other"
        part_m = _PART_TOKEN_RE.search(refused_text)
        if part_m is None or grammar_m.start() < part_m.start():
            return "other"
    if refused & _AUDIO_PART_TOKENS:
        return "audio-format"
    image_named = bool(refused & _IMAGE_TOKENS) or "audio-only" in low or "audio only" in low
    if image_named and (_REJECT_CUE_RE.search(refused_text) or code == "OPENAI_HTTP_415" or got or listed):
        return "image"
    if "image_url" not in supported and supported & (_AUDIO_PART_TOKENS | {"text"}) and "image" in low:
        return "image"
    return "other"


def listen_openai(
    *,
    base_url: str,
    model: str | None,
    thinking: str,
    system: str,
    prompt: str,
    audio: Sequence[Path],
    schema: Mapping[str, object],
    images: Sequence[Path] = (),
    api_key: str | None = None,
    audio_mode: str = "auto",
    timeout_s: float = 300.0,
    max_tokens: int = 2048,
    sleep: Callable[[float], object] = time.sleep,
) -> Reply:
    """Structured call against an OpenAI-compatible multimodal endpoint."""
    _, chat_url = _openai_urls(base_url)
    resolved_model = (model or "").strip()
    if not resolved_model:
        ok, discovered, detail = probe_openai(base_url, api_key=api_key, timeout_s=min(15.0, timeout_s))
        if not ok or not discovered:
            raise ProviderError(
                "OPENAI_NO_MODEL",
                f"no model specified and /v1/models discovery failed on {base_url}: {detail}",
                3,
            )
        resolved_model = discovered[0]

    schema_hint = _schema_vocabulary_hint(schema)
    full_system = f"{system.rstrip()}\n\n{schema_hint}" if schema_hint else system
    audio_paths = [Path(p) for p in audio]
    image_paths = [Path(p) for p in images]

    def _build_body(mode: str, fmt_mode: str) -> dict[str, object]:
        if audio_paths or image_paths:
            user_content: object = [
                *[_openai_audio_part(p, mode) for p in audio_paths],
                *[_openai_image_part(p) for p in image_paths],
                {"type": "text", "text": prompt},
            ]
        else:
            user_content = prompt
        req_body: dict[str, object] = {
            "model": resolved_model,
            "messages": [
                {"role": "system", "content": full_system},
                {"role": "user", "content": user_content},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
        }
        if fmt_mode == "json_schema":
            req_body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "agent_listening_output",
                    "strict": True,
                    "schema": dict(schema),
                },
            }
        elif fmt_mode == "json_object":
            req_body["response_format"] = {"type": "json_object"}
        return req_body

    modes_to_try = (
        ("input_audio", "audio_url")
        if (audio_mode == "auto" and audio_paths)
        else (("input_audio",) if audio_mode == "auto" else (audio_mode,))
    )
    started = time.monotonic()
    total_attempts = 0
    schema_constrained = True
    body_resp: dict[str, object] | None = None
    last_err: ProviderError | None = None

    fmt_modes = ("json_schema", "json_object", "none")
    mode_idx = 0
    fmt_idx = 0
    rejected_formats: set[str] = set()
    while mode_idx < len(modes_to_try) and fmt_idx < len(fmt_modes):
        mode = modes_to_try[mode_idx]
        fmt_mode = fmt_modes[fmt_idx]
        if fmt_mode in rejected_formats:
            fmt_idx += 1
            continue
        try:
            body_resp, used = _post_openai_json(
                chat_url,
                _build_body(mode, fmt_mode),
                api_key=api_key,
                timeout_s=timeout_s,
                sleep=sleep,
            )
            total_attempts += used
            schema_constrained = fmt_mode == "json_schema"
            break
        except ProviderError as exc:
            total_attempts += exc.attempts
            exc.attempts = total_attempts
            last_err = exc
            if exc.code not in ("OPENAI_HTTP_400", "OPENAI_HTTP_415", "OPENAI_HTTP_422"):
                raise
            kind = classify_openai_rejection(exc.code, exc.message)
            if kind == "audio-limit":
                raise
            if kind == "image" and image_paths:
                raise ProviderError(
                    "OPENAI_IMAGE_UNSUPPORTED", exc.message, 3, attempts=total_attempts
                ) from exc
            if kind == "audio-format" and audio_paths:
                if mode_idx + 1 < len(modes_to_try):
                    mode_idx += 1
                    fmt_idx = 0
                    continue
                raise
            if exc.code == "OPENAI_HTTP_415":
                raise
            if fmt_idx + 1 < len(fmt_modes):
                message = exc.message.lower()
                if _GRAMMAR_CUE_RE.search(message) and not _PART_TOKEN_RE.search(message):
                    rejected_formats.add(fmt_mode)
                fmt_idx += 1
                continue
            if mode_idx + 1 < len(modes_to_try):
                mode_idx += 1
                fmt_idx = 0
                continue
            raise

    if body_resp is None:
        raise last_err or ProviderError("OPENAI_ERROR", "OpenAI-compatible request failed", 1)

    latency_s = time.monotonic() - started
    text = _openai_reply_text(body_resp)
    payload = _parse_json_object(
        _strip_thinking_and_fence(text), "PROVIDER_BAD_PAYLOAD", "OpenAI-compatible reply text", preview=text
    )
    raw_id = body_resp.get("id")
    returned_model = str(body_resp.get("model") or resolved_model)
    return Reply(
        payload=payload,
        text=text,
        interaction_id=str(raw_id) if raw_id is not None else None,
        usage=_map_openai_usage(body_resp.get("usage")),
        latency_s=latency_s,
        cli_version="openai-compat-v1",
        attempts=total_attempts,
        provider="openai-compatible",
        model=returned_model,
        schema_constrained=schema_constrained,
    )


def _sidecar_url(base_url: str, path: str) -> str:
    raw = validate_http_url(base_url, code="SIDECAR_BAD_URL", label="sidecar URL")
    return f"{raw}/{path.lstrip('/')}"


def probe_sidecar(base_url: str, *, timeout_s: float = 5.0) -> tuple[bool, dict[str, object], str]:
    """Probe GET /health on a decoupled Tier 0.5 neural-symbolic sidecar server."""
    try:
        url = _sidecar_url(base_url, "/health")
    except ProviderError as exc:
        return False, {}, exc.message
    ok, body, detail = _get_json_probe(
        url, headers={"Accept": "application/json"}, timeout_s=timeout_s, endpoint_name="/health"
    )
    if not ok:
        return False, {}, detail
    if not isinstance(body, dict):
        return False, {}, "non-object /health response"
    return bool(body.get("ok", True)), body, "ok"


def extract_sidecar(
    *,
    base_url: str,
    audio_path: Path,
    task: str,
    focus: tuple[float, float] | None = None,
    question: str | None = None,
    timeout_s: float = 120.0,
) -> dict[str, object] | None:
    """Call POST /v1/analyze on a Tier 0.5 sidecar over stdlib HTTP; returns None on unavailability."""
    try:
        url = _sidecar_url(base_url, "/v1/analyze")
    except ProviderError:
        return None
    req_body: dict[str, object] = {
        "audio_path": str(Path(audio_path).resolve()),
        "task": task,
        "focus": [float(focus[0]), float(focus[1])] if focus is not None else None,
        "question": question,
    }
    data = json.dumps(req_body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError):
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    if "latency_s" not in parsed:
        parsed["latency_s"] = round(time.monotonic() - started, 3)
    return parsed
