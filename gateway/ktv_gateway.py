#!/usr/bin/env python3
"""
ktv_gateway.py — KTV Production Inference Gateway.

Original KTV production serving gateway (zero external dependencies):
  1. Billing-header stripping (x-anthropic-billing-header) for 99.9% KV prefix cache hit.
  2. O(1) bounded LRU ToolCallRecallCache preserving exact emitted JSON parameter order
     across multi-turn coding-agent loops (prevents client key alphabetization cache-busts).
  3. Universal thinking / reasoning_effort normalization (handles OpenAI, Anthropic,
     chat_template_kwargs.thinking / enable_thinking / Anthropic thinking objects).
  4. Native Anthropic Messages API (/v1/messages streaming SSE FSM & non-streaming +
     /v1/messages/count_tokens) with thinking signatures and tool_use input_json_delta.
  5. Zero-DSML failsafe sanitizer + live telemetry endpoint (/ktv/stats).

Zero external dependencies (Python 3 stdlib only, TCP_NODELAY, <0.3 ms proxy overhead).
"""

import argparse
import collections
import difflib
import gzip
import hashlib
import http.client
import json
import os
import re
import signal
import socket
import struct
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

BILLING_RE = re.compile(r"(?im)^[ \t]*x-anthropic-billing-header:[^\n]*\n?")
DSML_TAG_RE = re.compile(r"</?[\uFF5C|]DSML[\uFF5C|][^>\n]*>?")
DSML_CLOSED_TAG_RE = re.compile(r"</?[\uFF5C|]DSML[\uFF5C|][^>\n]*>")
DSML_UNCLOSED_TAIL_RE = re.compile(r"</?[\uFF5C|]DSML[\uFF5C|][^>\n]*$")
UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
ISO_TS_RE = re.compile(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}[T ]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?Z?\b")
CLOCK_TS_RE = re.compile(r"\b\d{1,2}:\d{2}:\d{2}(?:\.\d+)?\b")
DATE_SLASH_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b")
TIME_PAYLOAD_RE = re.compile(r"(\d{4}[-/年]\d{1,2}[-/月]\d{1,2}|\d{1,2}:\d{2}|\d{1,2}时\d{1,2}分)")
LONG_NUM_RE = re.compile(r"\b\d{10,}\b")
AUTO_USER_PREFIXES = (
    "<time-context", "[time-context", "[当前时间",
    "<system-reminder", "<system_reminder", "<environment_details",
    "<context", "<reminder", "<attached_files", "<ide_", "<user_info",
    "[system ", "[auto", "[上下文注入", "[repeat-tool-reminder", "<repeat-tool-reminder",
)
ROTATING_IMG_RE = re.compile(r"(?i)\b([a-z_-]{2,16})[-_]?\d{3,8}\.(png|jpe?g|webp|log)\b")
SECRET_RE = re.compile(r"(?i)(Bearer\s+[A-Za-z0-9._\-+/=]{8,}|sk-[A-Za-z0-9_\-]{12,}|eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,})")
PAGING_KEYS = frozenset({
    "page", "page_num", "pagenum", "page_number", "pagenumber", "page_index",
    "offset", "cursor", "next_cursor", "nextcursor", "after", "before",
    "start", "start_line", "startline", "end_line", "endline", "line", "limit", "skip",
})
HOSTED_TOOL_PREFIXES = (
    "bash", "text_editor", "str_replace", "web_search", "web_fetch",
    "code_execution", "computer", "memory",
)
MAX_MEDIA_B64_BYTES = 32 * 1024 * 1024  # KTV 32 MiB new/uncached Base64/DataURL media cap
SEEN_MEDIA_DIGESTS_CAP = 2048  # Bounded LRU of already-cached image digests across multi-turn sessions
SEEN_MEDIA_DIGESTS: "collections.OrderedDict[str, None]" = collections.OrderedDict()

STATS_LOCK = threading.Lock()
STATS = {
    "requests_openai": 0,
    "requests_anthropic": 0,
    "billing_headers_stripped": 0,
    "tool_recall_stored": 0,
    "tool_recall_hits": 0,
    "thinking_normalized": 0,
    "dsml_sanitized": 0,
    "loop_guard_pivots": 0,
    "tool_choice_rejected": 0,
    "hosted_tools_mapped": 0,
}


def inc_stat(key: str, n: int = 1) -> None:
    with STATS_LOCK:
        STATS[key] = STATS.get(key, 0) + n


_ERR_LOG_LOCK = threading.Lock()
_LAST_CONN_ERR_TS = 0.0
_SUPPRESSED_CONN_ERRS = 0


def _log_backend_err(tag: str, exc: object) -> None:
    """Rate-limit repetitive Connection refused boot noise while preserving all other backend errors."""
    global _LAST_CONN_ERR_TS, _SUPPRESSED_CONN_ERRS
    msg = redact_log(exc)
    if "Connection refused" in msg:
        now = time.monotonic()
        with _ERR_LOG_LOCK:
            if now - _LAST_CONN_ERR_TS < 5.0:
                _SUPPRESSED_CONN_ERRS += 1
                return
            sup = _SUPPRESSED_CONN_ERRS
            _SUPPRESSED_CONN_ERRS = 0
            _LAST_CONN_ERR_TS = now
        suffix = f" (+{sup} suppressed)" if sup else ""
        sys.stderr.write(f"[ktv-gateway] {tag}: {msg}{suffix}\n")
        sys.stderr.flush()
    else:
        sys.stderr.write(f"[ktv-gateway] {tag}: {msg}\n")
        sys.stderr.flush()


def _log_access(
    ip: str,
    ep: str,
    status: int,
    stream: int,
    *,
    pt: int = 0,
    cached: int = 0,
    ct: int = 0,
    rtok: int = 0,
    fin: str = "",
    ttft_ms: float | None = None,
    t0: float = 0.0,
    err: str = "",
    extra: str = "",
) -> None:
    """Compact zero-PII 1-line access log for downstream latency/error/cache observability."""
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tot_ms = (time.perf_counter() - t0) * 1000.0 if t0 else 0.0
    parts = [f"[ktv-access] {ts} ip={ip} ep={ep} st={status} s={stream}"]
    if pt or ct:
        parts.append(f"pt={pt} cached={cached} ct={ct} rtok={rtok}")
    if fin:
        parts.append(f"fin={fin}")
    if extra:
        parts.append(extra)
    if ttft_ms is not None:
        parts.append(f"ttft={ttft_ms:.0f}ms")
    parts.append(f"total={tot_ms:.0f}ms")
    if err:
        parts.append(f"err={err}")
    sys.stdout.write(" ".join(parts) + "\n")
    sys.stdout.flush()


class ToolCallRecallCache:
    """Bounded O(1) LRU recalling exact emitted JSON key order / raw string per tool_call_id."""

    def __init__(self, max_entries: int = 16384, max_bytes: int = 64 * 1024 * 1024, max_entry_bytes: int = 2 * 1024 * 1024):
        self._lock = threading.Lock()
        self._lru: collections.OrderedDict[str, tuple[str, list[str], str, int]] = collections.OrderedDict()
        self._bytes = 0
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._max_entry_bytes = max_entry_bytes

    def record(self, call_id: str, name: str, raw_args: str) -> None:
        if not call_id or not name or not raw_args:
            return
        entry_bytes = len(call_id) + len(name) + len(raw_args)
        if entry_bytes > self._max_entry_bytes:
            return
        try:
            parsed = json.loads(raw_args)
        except Exception:
            return
        if not isinstance(parsed, dict) or len(parsed) <= 1:
            return
        key_order = list(parsed.keys())
        with self._lock:
            old = self._lru.pop(call_id, None)
            if old is not None:
                self._bytes -= old[3]
            self._lru[call_id] = (name, key_order, raw_args, entry_bytes)
            self._bytes += entry_bytes
            while len(self._lru) > self._max_entries or self._bytes > self._max_bytes:
                _, evicted = self._lru.popitem(last=False)
                self._bytes -= evicted[3]
        inc_stat("tool_recall_stored")

    def recall_reordered(self, call_id: str, name: str, args_obj_or_str):
        """Return (reordered_json_str_or_dict, hit_bool) matching original emitted key order."""
        if not call_id:
            return args_obj_or_str, False
        with self._lock:
            rec = self._lru.get(call_id)
            if rec is None or rec[0] != name:
                return args_obj_or_str, False
            self._lru.move_to_end(call_id)
            _, key_order, raw_args, _ = rec

        is_str = isinstance(args_obj_or_str, str)
        if is_str:
            try:
                parsed = json.loads(args_obj_or_str)
            except Exception:
                return args_obj_or_str, False
        elif isinstance(args_obj_or_str, dict):
            parsed = args_obj_or_str
        else:
            return args_obj_or_str, False

        if not isinstance(parsed, dict):
            return args_obj_or_str, False

        # If exact semantic match with originally emitted raw_args, return raw_args verbatim for 100% token identity
        if is_str:
            try:
                if json.loads(raw_args) == parsed:
                    inc_stat("tool_recall_hits")
                    return raw_args, True
            except Exception:
                pass

        # Otherwise preserve original key order for matching keys, then append any extra keys
        reordered = {}
        for k in key_order:
            if k in parsed:
                reordered[k] = parsed[k]
        for k, v in parsed.items():
            if k not in reordered:
                reordered[k] = v
        inc_stat("tool_recall_hits")
        return (json.dumps(reordered, ensure_ascii=False) if is_str else reordered), True

    def stats(self) -> dict:
        with self._lock:
            return {"entries": len(self._lru), "bytes": self._bytes}


RECALL_CACHE = ToolCallRecallCache()


def strip_billing_text(text: str) -> tuple[str, int]:
    new_text, count = BILLING_RE.subn("", text)
    if count:
        inc_stat("billing_headers_stripped", count)
    return new_text, count


def sanitize_dsml(text: str) -> str:
    if not text or "DSML" not in text:
        return text
    cleaned, n = DSML_TAG_RE.subn("", text)
    if n:
        inc_stat("dsml_sanitized", n)
    return cleaned


class DsmlStreamGuard:
    """Zero-latency sliding-tail filter preventing cross-chunk DSML tag & split-attribute leaks."""

    _PREFIXES = ("<\uff5cDSML\uff5c", "</\uff5cDSML\uff5c", "<|DSML|", "</|DSML|")

    def __init__(self) -> None:
        self._buf = ""

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        s = self._buf + chunk
        self._buf = ""
        if "DSML" in s:
            # Strip ONLY complete `<...>` DSML tags during streaming; hold unclosed `<｜DSML｜...` until `>` arrives
            # so split attribute fragments (like `="true">`) can NEVER leak into downstream UI!
            cleaned, n = DSML_CLOSED_TAG_RE.subn("", s)
            if n:
                inc_stat("dsml_sanitized", n)
            s = cleaned
            m = DSML_UNCLOSED_TAIL_RE.search(s)
            if m is not None and (len(s) - m.start()) <= 256:
                self._buf = s[m.start():]
                return s[:m.start()]
            if "DSML" in s:
                s = sanitize_dsml(s)
        # Hold only a partial opener at the very end of the chunk (<= 9 chars)
        tail_idx = s.rfind("<")
        if tail_idx != -1 and len(s) - tail_idx <= 9:
            tail = s[tail_idx:]
            if any(p.startswith(tail) for p in self._PREFIXES):
                self._buf = tail
                return s[:tail_idx]
        return s

    def flush(self) -> str:
        out, self._buf = self._buf, ""
        return sanitize_dsml(out) if out else ""


def strip_system_billing_openai(messages: list) -> None:
    for msg in messages:
        if msg.get("role") != "system":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            msg["content"], _ = strip_billing_text(content)
        elif isinstance(content, list):
            new_blocks = []
            for blk in content:
                if isinstance(blk, dict) and blk.get("type") == "text" and isinstance(blk.get("text"), str):
                    t, _ = strip_billing_text(blk["text"])
                    if t.strip():
                        blk = dict(blk, text=t)
                        new_blocks.append(blk)
                else:
                    new_blocks.append(blk)
            msg["content"] = new_blocks


def recall_tool_calls_openai(messages: list) -> None:
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        tcs = msg.get("tool_calls")
        if not isinstance(tcs, list):
            continue
        for tc in tcs:
            cid = tc.get("id")
            fn = tc.get("function")
            if cid and isinstance(fn, dict) and fn.get("name") and "arguments" in fn:
                fn["arguments"], _ = RECALL_CACHE.recall_reordered(cid, fn["name"], fn["arguments"])


def reorder_tool_results_openai(messages: list) -> None:
    """
    KTV v9.15 Official chat_template.jinja Step-2 Parity:
    DeepSeek-V4.1 `<tool_result>...</tool_result>` blocks are positional (no tool_call_id inside tags).
    Whenever an assistant emits >=2 parallel `tool_calls` and the client returns `role="tool"` results
    out of order (e.g. async completion order), stably reorder the contiguous `role="tool"` slice
    to match `assistant.tool_calls` order by `tool_call_id`!
    """
    n = len(messages)
    i = 0
    while i < n:
        m = messages[i]
        if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list) and len(m["tool_calls"]) >= 2:
            id_order = {
                str(tc.get("id", "")): idx
                for idx, tc in enumerate(m["tool_calls"])
                if isinstance(tc, dict) and tc.get("id")
            }
            j = i + 1
            while j < n and messages[j].get("role") == "tool":
                j += 1
            if id_order and j - (i + 1) >= 2:
                span = messages[i + 1 : j]
                span.sort(key=lambda tm: id_order.get(str(tm.get("tool_call_id", "")), len(id_order)))
                messages[i + 1 : j] = span
            i = j
        else:
            i += 1


def normalize_thinking_openai(payload: dict) -> None:
    changed = False
    eb = payload.get("extra_body")
    if isinstance(eb, dict):
        for k in ("thinking", "enable_thinking", "thinking_mode", "reasoning_effort", "max_thinking_tokens", "thinking_budget", "chat_template_kwargs"):
            if k in eb and k not in payload:
                payload[k] = eb[k]
                changed = True
    ctk = payload.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        for key in ("thinking", "enable_thinking"):
            if key in ctk:
                val = ctk.pop(key)
                changed = True
                if val is False:
                    payload.setdefault("reasoning_effort", "none")
                elif val is True:
                    payload.setdefault("reasoning_effort", "high")
        if not ctk:
            payload.pop("chat_template_kwargs", None)

    if "enable_thinking" in payload:
        val = payload.pop("enable_thinking")
        changed = True
        if val is False:
            payload.setdefault("reasoning_effort", "none")
        elif val is True:
            payload.setdefault("reasoning_effort", "high")

    if "thinking" in payload:
        tval = payload.pop("thinking")
        changed = True
        if tval is False or (isinstance(tval, dict) and str(tval.get("type", "")).lower() in ("disabled", "off", "none")):
            payload.setdefault("reasoning_effort", "none")
        elif tval is True:
            payload.setdefault("reasoning_effort", "high")
        elif isinstance(tval, dict) and str(tval.get("type", "")).lower() in ("enabled", "adaptive", "on", "true"):
            payload.setdefault("reasoning_effort", "high")
            if isinstance(tval.get("budget_tokens"), (int, float)) and "max_thinking_tokens" not in payload:
                payload["max_thinking_tokens"] = max(0, int(tval["budget_tokens"]))

    if "reasoning_effort" in payload:
        re_val = payload["reasoning_effort"]
        num_val = None
        if isinstance(re_val, bool):
            payload["reasoning_effort"] = "high" if re_val else "none"
            changed = True
        elif isinstance(re_val, (int, float)):
            num_val = int(re_val)
        elif isinstance(re_val, str):
            low = re_val.strip().lower()
            if low in ("none", "off", "disabled", "0", "false"):
                payload["reasoning_effort"] = "none"
                changed = True
            elif low in ("on", "true", "enabled", "auto", "default"):
                payload["reasoning_effort"] = "high"
                changed = True
            elif low.isdigit():
                num_val = int(low)
            elif low not in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
                payload.pop("reasoning_effort", None)
                changed = True
        if num_val is not None:
            if num_val <= 0:
                payload["reasoning_effort"] = "none"
            elif num_val <= 33:
                payload["reasoning_effort"] = "low"
            elif num_val <= 66:
                payload["reasoning_effort"] = "medium"
            else:
                payload["reasoning_effort"] = "high"
            changed = True

    if changed:
        inc_stat("thinking_normalized")


def redact_log(text: str, limit: int = 240) -> str:
    """KTV Redact Bearer/API keys/JWTs and strip control chars from error logs."""
    cleaned = SECRET_RE.sub("[REDACTED]", str(text))
    cleaned = "".join(ch if (ch >= " " or ch == "\t") else " " for ch in cleaned)
    return cleaned[:limit]


def validate_tool_choice_openai(payload: dict) -> str | None:
    """KTV Fail-closed checks for n>1 and unsatisfiable tool_choice."""
    n_val = payload.get("n")
    if isinstance(n_val, int) and n_val > 1:
        return f"n={n_val} is not supported (must be 1)"
    tc = payload.get("tool_choice")
    tools = payload.get("tools") or []
    offered: set[str] = set()
    for t in tools:
        if not isinstance(t, dict):
            continue
        if str(t.get("type", "")).lower() == "namespace" and isinstance(t.get("tools"), list):
            ns = str(t.get("name") or "")
            for sub in t["tools"]:
                if not isinstance(sub, dict):
                    continue
                fn = sub.get("function") if isinstance(sub.get("function"), dict) else sub
                cn = fn.get("name")
                if isinstance(cn, str) and cn:
                    offered.add(cn if ("::" in cn or not ns) else f"{ns}::{cn}")
        elif isinstance(t.get("function"), dict) and t["function"].get("name"):
            offered.add(t["function"]["name"])
        elif isinstance(t.get("name"), str) and t["name"]:
            offered.add(t["name"])
    if isinstance(tc, dict) and tc.get("type") == "function":
        want = (tc.get("function") or {}).get("name")
        if want and want not in offered:
            inc_stat("tool_choice_rejected")
            return f"tool_choice specifies function '{want}', which is not present in tools"
    elif tc == "required" and not offered:
        inc_stat("tool_choice_rejected")
        return "tool_choice='required' cannot be satisfied with an empty tools list"
    return None


COUNTER_TOKEN_RE = re.compile(r"(?i)\b([a-z][a-z0-9_-]{1,28}?)(\d{1,6}[a-z]{0,3})(?=[-_.'\"/\s\\)}\];,:]|$)")


def _fold_loop_arg(val, fold_counters: bool = False) -> str:
    """KTV volatile-digit/UUID folding with strict paging-key neutrality."""
    if isinstance(val, dict):
        parts = []
        for k in sorted(val.keys()):
            kl = str(k).lower()
            v = val[k]
            if kl in PAGING_KEYS:
                parts.append(f"{k}={json.dumps(v, sort_keys=True, ensure_ascii=False)}")
            else:
                parts.append(f"{k}={_fold_loop_arg(v, fold_counters=fold_counters)}")
        return "{" + ",".join(parts) + "}"
    if isinstance(val, list):
        return "[" + ",".join(_fold_loop_arg(x, fold_counters=fold_counters) for x in val) + "]"
    s = str(val)
    s = UUID_RE.sub("<UUID>", s)
    s = ISO_TS_RE.sub("<TS>", s)
    s = ROTATING_IMG_RE.sub(r"\1.<EXT>", s)
    s = LONG_NUM_RE.sub("<NUM>", s)
    if fold_counters:
        s = COUNTER_TOKEN_RE.sub(r"\1<N>", s)
    return s


def _extract_paging_sig(val, out: list[str]) -> None:
    if isinstance(val, dict):
        for k in sorted(val.keys()):
            kl = str(k).lower()
            v = val[k]
            if kl in PAGING_KEYS:
                out.append(f"{kl}={json.dumps(v, sort_keys=True, ensure_ascii=False)}")
            else:
                _extract_paging_sig(v, out)
    elif isinstance(val, list):
        for x in val:
            _extract_paging_sig(x, out)


def _tool_turn_meta(msg: dict) -> tuple[tuple[str, ...], str, str, str]:
    """Return (tool_names, paging_sig, normalized_prose_sig, desc_sig) for near-duplicate loop checks."""
    tcs = msg.get("tool_calls") or []
    names: list[str] = []
    paging: list[str] = []
    descs: list[str] = []
    for tc in tcs:
        fn = tc.get("function") or {}
        names.append(str(fn.get("name", "")))
        raw_args = fn.get("arguments", "")
        try:
            parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            _extract_paging_sig(parsed, paging)
            if isinstance(parsed, dict):
                d = parsed.get("description")
                if isinstance(d, str):
                    dn = " ".join(d.split())[:160]
                    if len(dn) >= 16:
                        descs.append(dn)
        except Exception:
            pass
    c = msg.get("content")
    prose = _extract_user_text(c) if isinstance(c, (str, list)) else ""
    prose_norm = " ".join(prose.split())[:256]
    if len(prose_norm) < 20:
        prose_norm = ""
    desc_sig = "|".join(descs) if len(descs) == len(tcs) and descs else ""
    return tuple(names), "|".join(paging), prose_norm, desc_sig


def _common_affix_similarity(a: str, b: str) -> float:
    """O(L) prefix+suffix overlap similarity (catches single-site alphabetic/hex temp-name mutations instantly)."""
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    lim = min(la, lb)
    pref = 0
    while pref < lim and a[pref] == b[pref]:
        pref += 1
    suf = 0
    rem = lim - pref
    while suf < rem and a[la - 1 - suf] == b[lb - 1 - suf]:
        suf += 1
    return (pref + suf) / max(la, lb)


def _tool_turn_skeleton(msg: dict, fold_counters: bool = False) -> str | None:
    tcs = msg.get("tool_calls")
    if not isinstance(tcs, list) or not tcs:
        return None
    sigs = []
    for tc in tcs:
        fn = tc.get("function") or {}
        name = fn.get("name", "")
        raw_args = fn.get("arguments", "")
        try:
            parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            folded = _fold_loop_arg(parsed, fold_counters=fold_counters)
        except Exception:
            folded = _fold_loop_arg(raw_args, fold_counters=fold_counters)
        sigs.append(f"{name}({folded})")
    return "|".join(sigs)


def _fold_tool_output(text: str) -> str:
    """Normalize volatile timestamps/UUIDs/temp-script counters in tool output while preserving numeric progress."""
    s = text.strip()[:2048]
    s = UUID_RE.sub("<UUID>", s)
    s = ISO_TS_RE.sub("<TS>", s)
    s = DATE_SLASH_RE.sub("<DATE>", s)
    s = CLOCK_TS_RE.sub("<CLK>", s)
    s = LONG_NUM_RE.sub("<NUM>", s)
    s = COUNTER_TOKEN_RE.sub(r"\1<N>", s)
    return s


def _extract_user_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") in ("text", "input_text") and isinstance(b.get("text"), str)
        )
    return ""


def apply_cross_turn_loop_guard(messages: list, payload: dict | None = None) -> str:
    """
    KTV CrossTurnLoopGuard v4.1 (Early Pivot + Cross-Tool Verbatim Prose + 2-Stage Escalation):
    - Walks trailing tool-call turns transparently across automated client reminders.
    - Catches exact loops, numeric & alphanumeric/alphabetic suffix counters (`recheck49->50`, `probe62222ai->aj`),
      random temp-file mutations (>=92% O(L) similarity on >=120-char commands with identical paging & stagnant output),
      and verbatim/near-verbatim repeated assistant prose (>=24 chars, EVEN across tool switches like `cua_run_code->pwsh`,
      when paging has not advanced!).
    - Stage 0 EARLY Pivot (`same_prose_n >= 2` AND `same_tail_n >= 2` — 2 consecutive identical prose + identical tool call):
      Non-blocking Anti-Repeat Pivot + exploration boost (`T>=0.75`, `presence_penalty>=0.5`, tools STAY ON).
    - Stage 1 SOFT Pivot (prose streak >=3 even across tool switches, or p=1 >=4 stagnant / >=5 near-dup, or p=2..4 >=3*p stagnant):
      Appends explicit Anti-Repeat / Pivot Notice + boosts exploration (`temperature>=0.75`, `presence_penalty>=0.5`).
    - Stage 2 HARD Circuit-Breaker (prose streak >=4, or p=1 >=6 stagnant / near-dup, or >=7 repeated, or p=2..4 >=4*p):
      Forces `tool_choice="none"` (KV-cache-preserving via v9.15!) to guarantee clean loop termination.
    - Changing paging keys, short (<24-char) narrations, or varied narrations NEVER false-trigger!
    """
    turns: list[tuple[str, str, str, tuple[str, ...], str, str, str]] = []
    pending_tool_outs: list[str] = []
    for m in reversed(messages):
        role = m.get("role")
        if role == "tool":
            c = m.get("content")
            pending_tool_outs.append(_fold_tool_output(c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)))
        elif role == "assistant":
            sk = _tool_turn_skeleton(m, fold_counters=False)
            if sk is None:
                break
            sk_cnt = _tool_turn_skeleton(m, fold_counters=True) or sk
            out_sig = hashlib.sha256("\n".join(reversed(pending_tool_outs)).encode("utf-8", errors="replace")).hexdigest()[:16]
            names, paging, prose, desc_sig = _tool_turn_meta(m)
            turns.append((sk, sk_cnt, out_sig, names, paging, prose, desc_sig))
            pending_tool_outs = []
            if len(turns) >= 20:
                break
        elif role == "user":
            tr = _extract_user_text(m.get("content")).strip()
            trl = tr.lower()
            is_empty = not tr
            is_auto_wrapper = (
                len(tr) <= 4096
                and any(trl.startswith(pfx) for pfx in AUTO_USER_PREFIXES)
                and ("?" not in tr and "？" not in tr)
            )
            is_auto_time = (
                len(tr) <= 2048
                and (trl.startswith("<time-context") or trl.startswith("[time-context") or tr.startswith("[当前时间"))
                and bool(TIME_PAYLOAD_RE.search(tr))
            )
            is_loop_warn = (
                len(tr) <= 4096
                and (
                    tr.startswith("You are repeating the exact same tool call")
                    or tr.startswith("You have repeated the exact same tool call")
                    or "the repeated calls are not making progress" in trl
                    or "do not call this tool with these exact arguments again" in trl
                    or "repeat-tool-reminder" in trl
                )
                and ("?" not in tr and "？" not in tr)
            )
            if is_empty or is_auto_wrapper or is_auto_time or is_loop_warn:
                continue
            break

    if len(turns) < 2:
        return ""
    turns.reverse()
    skels = [t[0] for t in turns]
    skels_cnt = [t[1] for t in turns]
    outs = [t[2] for t in turns]
    names_l = [t[3] for t in turns]
    paging_l = [t[4] for t in turns]
    prose_l = [t[5] for t in turns]
    desc_l = [t[6] for t in turns]

    detected_p = 0
    detected_tag = ""
    hard_break = False
    same_tail_n = 0
    for s in reversed(skels):
        if s == skels[-1]:
            same_tail_n += 1
        else:
            break
    same_cnt_n = 0
    for s in reversed(skels_cnt):
        if s == skels_cnt[-1]:
            same_cnt_n += 1
        else:
            break

    # Near-duplicate command streak (same tool & paging), silent identical-description streak (cc=0 pwsh loops!),
    # & decoupled verbatim/near-verbatim prose streak (cross-tool!)
    same_near_n = 1
    same_prose_n = 1
    same_desc_n = 1
    last_sc = skels_cnt[-1]
    last_out = outs[-1]
    last_names = names_l[-1]
    last_paging = paging_l[-1]
    last_prose = prose_l[-1]
    last_desc = desc_l[-1]
    near_alive = True
    prose_alive = len(last_prose) >= 24
    desc_alive = bool(last_desc)
    for i in range(len(turns) - 2, -1, -1):
        same_tool_and_page = names_l[i] == last_names and paging_l[i] == last_paging
        if not same_tool_and_page:
            near_alive = False
            desc_alive = False
        if desc_alive:
            if desc_l[i] == last_desc:
                same_desc_n += 1
            else:
                desc_alive = False
        if prose_alive:
            if paging_l[i] != last_paging and (paging_l[i] or last_paging):
                prose_alive = False
            else:
                pi = prose_l[i]
                if pi == last_prose or (
                    len(last_prose) >= 36
                    and len(pi) >= 36
                    and (
                        _common_affix_similarity(pi, last_prose) >= 0.90
                        or difflib.SequenceMatcher(None, pi, last_prose).quick_ratio() >= 0.90
                    )
                ):
                    same_prose_n += 1
                else:
                    prose_alive = False
        if near_alive:
            cur_sc = skels_cnt[i]
            matched = cur_sc == last_sc
            if not matched and len(last_sc) >= 120 and len(cur_sc) >= 120:
                la, lb = len(cur_sc), len(last_sc)
                if min(la, lb) / max(la, lb) >= 0.90:
                    sim = _common_affix_similarity(cur_sc, last_sc)
                    if sim >= 0.92:
                        matched = True
                    elif outs[i] == last_out and difflib.SequenceMatcher(None, cur_sc[:4096], last_sc[:4096]).quick_ratio() >= 0.92:
                        matched = True
                    elif difflib.SequenceMatcher(None, cur_sc[:2048], last_sc[:2048]).quick_ratio() >= 0.94:
                        # KTV v9.32: Catch 2-site script counter/temp-file mutations even when tool output timestamps vary!
                        matched = True
            if not matched and last_prose and prose_l[i] == last_prose and outs[i] == last_out:
                matched = True
            if matched:
                same_near_n += 1
            else:
                near_alive = False
        if not near_alive and not prose_alive and not desc_alive:
            break

    eff_same_n = same_tail_n
    if same_cnt_n > eff_same_n and (len(skels[-1]) >= 120 or sum(1 for o in outs[-same_cnt_n:] if o == last_out) >= 4):
        eff_same_n = same_cnt_n
    if same_near_n > eff_same_n:
        near_stag = sum(1 for o in outs[-same_near_n:] if o == last_out)
        if near_stag >= 4 or (len(skels[-1]) >= 200 and same_near_n >= 5):
            eff_same_n = same_near_n
    if same_desc_n >= 5 and same_desc_n > eff_same_n:
        # KTV v9.32: Catch silent (cc=0) repeated tool calls sharing the exact same >=16-char description
        # (e.g. 18x `Check .61 and .62 status...`) even when tool stdout timestamps/PIDs drift!
        eff_same_n = same_desc_n

    stag_n = sum(1 for o in outs[-eff_same_n:] if o == last_out) if eff_same_n >= 1 else 0
    if len(turns) >= 4:
        if eff_same_n >= 7:
            detected_p = 1
            hard_break = True
        elif eff_same_n >= 4 and (stag_n >= 4 or eff_same_n >= 5):
            detected_p = 1
            hard_break = stag_n >= 6 or eff_same_n >= 6
        if not detected_p:
            for seq in (skels, skels_cnt):
                for p in (1, 2, 3, 4):
                    need = 4 if p == 1 else 3 * p
                    if len(seq) < need:
                        continue
                    tail_s = seq[-need:]
                    tail_o = outs[-need:]
                    pat_s = tail_s[:p]
                    pat_o = tail_o[:p]
                    if all(tail_s[i] == pat_s[i % p] for i in range(need)) and all(tail_o[i] == pat_o[i % p] for i in range(need)):
                        detected_p = p
                        hard_need = 6 if p == 1 else 4 * p
                        if len(seq) >= hard_need:
                            ht_s = seq[-hard_need:]
                            ht_o = outs[-hard_need:]
                            if all(ht_s[i] == pat_s[i % p] for i in range(hard_need)) and all(ht_o[i] == pat_o[i % p] for i in range(hard_need)):
                                hard_break = True
                        break
                if detected_p:
                    break

    # Independent verbatim/near-verbatim assistant prose parroting catcher (including cross-tool prose parroting
    # and early Turn-2 exact prose+tool double-repeat pivot!):
    # KTV v9.30: Escalate 3 consecutive 100% IDENTICAL prose + 100% IDENTICAL tool call & args (`same_tail_n >= 3`)
    # directly to HARD circuit-breaker (stops dead verbatim loops in 2 calls instead of 7!), while cross-tool prose
    # parroting stays SOFT at n=3 and HARD at n=4.
    prose_triggered = False
    if same_prose_n >= 3:
        prose_hard = same_prose_n >= 4 or (same_tail_n >= 3 and stag_n >= 2)
        if not detected_p or (prose_hard and not hard_break):
            detected_p = 1
            hard_break = hard_break or prose_hard
            prose_triggered = True
            detected_tag = f"lg=prose{'_HARD' if hard_break else '_SOFT'}(n={same_prose_n})"
        elif detected_p:
            prose_triggered = True
    elif same_prose_n >= 2 and same_tail_n >= 2:
        # 2 consecutive 100% identical >=24-char prose + 100% identical tool call & args (same paging):
        # fire non-blocking Early Pivot BEFORE Turn 3 repeats!
        if not detected_p:
            detected_p = 1
            prose_triggered = True
            detected_tag = f"lg=prose_EARLY(n={same_prose_n})"

    if not detected_p:
        return ""
    inc_stat("loop_guard_pivots")
    if hard_break and isinstance(payload, dict) and payload.get("tools"):
        payload["tool_choice"] = "none"
        if prose_triggered:
            hint = (
                f"\n[System Loop Circuit-Breaker: You repeated nearly identical assistant text ({same_prose_n} consecutive turns) "
                f"while calling tools. Tool execution is paused for this turn. Do NOT copy your previous sentence; "
                f"read the latest tool output above, state the concrete new facts or exact error observed, and give the user a direct summary.]"
            )
        else:
            hint = (
                f"\n[System Loop Circuit-Breaker: Detected a repeating period-{detected_p} tool-call loop "
                f"({eff_same_n} repeated calls) without progress. Tool execution is paused for this turn. "
                f"Do NOT attempt to call tools; clearly summarize the tool output you already observed, "
                f"what is failing or stuck, and the exact next step for the user.]"
            )
    else:
        if isinstance(payload, dict):
            if float(payload.get("temperature", 0.6)) < 0.75:
                payload["temperature"] = 0.75
            if float(payload.get("presence_penalty", 0.0)) < 0.5:
                payload["presence_penalty"] = 0.5
        if prose_triggered:
            hint = (
                f"\n[System Anti-Repeat Pivot: You have repeated the exact same narration text {same_prose_n} consecutive turns. "
                f"Do NOT copy your previous message verbatim. Inspect the latest tool output above, "
                f"state what specific new evidence/error you see, and either run a genuinely different action or stop and report to the user.]"
            )
        else:
            hint = (
                f"\n[System Pivot Notice: Detected a repeating period-{detected_p} tool-call loop "
                f"producing stagnant output. Do NOT repeat the same call again; inspect the prior "
                f"tool output carefully, change parameters/strategy, or summarize what is blocking you.]"
            )
    if messages:
        last = messages[-1]
        if isinstance(last.get("content"), str):
            last["content"] = last["content"] + hint
        elif isinstance(last.get("content"), list):
            last["content"].append({"type": "text", "text": hint})
    return detected_tag or f"lg=p{detected_p}{'_HARD' if hard_break else '_SOFT'}(n={eff_same_n})"


def _check_uncached_media_budget(blobs: list[str], err_prefix: str, record_seen: bool = True) -> str | None:
    """KTV v9.18: Deduplicate repeated images and charge only newly-seen (uncached) unique blobs
    against MAX_MEDIA_B64_BYTES so long multi-turn sessions with cached screenshots don't trip 413."""
    if not blobs:
        return None
    req_unique: dict[str, int] = {}
    for b in blobs:
        dig = hashlib.sha256(b.encode("ascii", errors="ignore")).hexdigest()[:24]
        if dig not in req_unique:
            req_unique[dig] = len(b)
    uncached_bytes = 0
    with STATS_LOCK:
        for dig, blen in req_unique.items():
            if dig in SEEN_MEDIA_DIGESTS:
                SEEN_MEDIA_DIGESTS.move_to_end(dig)
            else:
                uncached_bytes += blen
        if uncached_bytes > MAX_MEDIA_B64_BYTES:
            return f"{err_prefix} exceeds 32 MiB uncached cap ({uncached_bytes} bytes)"
        if record_seen:
            for dig in req_unique:
                SEEN_MEDIA_DIGESTS[dig] = None
                SEEN_MEDIA_DIGESTS.move_to_end(dig)
            while len(SEEN_MEDIA_DIGESTS) > SEEN_MEDIA_DIGESTS_CAP:
                SEEN_MEDIA_DIGESTS.popitem(last=False)
    return None


def check_media_budget_openai(messages: list) -> str | None:
    """KTV Enforce 32 MiB uncached Base64/DataURL media budget cap per request."""
    blobs: list[str] = []
    for m in messages:
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for blk in c:
            if not isinstance(blk, dict):
                continue
            if blk.get("type") in ("image_url", "video_url"):
                u = (blk.get("image_url") or blk.get("video_url") or {}).get("url", "")
                if isinstance(u, str) and u.startswith("data:"):
                    blobs.append(u)
    return _check_uncached_media_budget(blobs, "Media payload")


def deterministic_thinking_sig(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:32]


def validate_anthropic_request(req: dict, require_max_tokens: bool = True) -> tuple[int, str] | None:
    """KTV Pre-decode media cap, malformed image rejection, max_tokens check, and strict tool type allowlist."""
    if require_max_tokens:
        mt = req.get("max_tokens")
        if isinstance(mt, bool) or not isinstance(mt, int) or mt <= 0:
            return 400, "max_tokens: Field required (must be a positive integer)"
    msgs = req.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return 400, "messages must be a non-empty list"
    blobs: list[str] = []
    for m in msgs:
        if not isinstance(m, dict):
            return 400, "each message must be an object"
        content = m.get("content")
        if isinstance(content, list):
            for blk in content:
                if not isinstance(blk, dict):
                    return 400, "each content block must be an object"
                if blk.get("type") == "image":
                    src = blk.get("source")
                    if not isinstance(src, dict):
                        return 400, "malformed image block: missing source object"
                    stype = src.get("type")
                    if stype == "base64":
                        data = src.get("data")
                        if not isinstance(data, str) or not data:
                            return 400, "malformed base64 image block: missing data"
                        blobs.append(data)
                    elif stype == "url":
                        if not isinstance(src.get("url"), str) or not src.get("url"):
                            return 400, "malformed url image block: missing url"
                    else:
                        return 400, f"unsupported image source type: {stype!r}"
    media_err = _check_uncached_media_budget(blobs, "Anthropic image payload", record_seen=require_max_tokens)
    if media_err:
        return 413, media_err
    for t in req.get("tools") or []:
        if not isinstance(t, dict):
            return 400, "each tool must be an object"
        ttype = str(t.get("type", ""))
        if not t.get("input_schema") and ttype and ttype != "custom":
            if not any(ttype.startswith(pfx) for pfx in HOSTED_TOOL_PREFIXES):
                return 400, f"unsupported built-in tool type: {ttype!r}"
    return None


def anthropic_to_openai(req: dict, default_model: str) -> dict:
    oai_messages = []

    # 1. System prompt (with billing-header stripping!)
    sys_val = req.get("system")
    if isinstance(sys_val, str):
        cleaned, _ = strip_billing_text(sys_val)
        if cleaned.strip():
            oai_messages.append({"role": "system", "content": cleaned})
    elif isinstance(sys_val, list):
        parts = []
        for blk in sys_val:
            if isinstance(blk, dict) and blk.get("type") == "text":
                cleaned, _ = strip_billing_text(blk.get("text", ""))
                if cleaned.strip():
                    parts.append(cleaned)
        if parts:
            oai_messages.append({"role": "system", "content": "\n\n".join(parts)})

    # 2. Messages
    for m in req.get("messages", []):
        role = m.get("role", "user")
        content = m.get("content")
        if isinstance(content, str):
            oai_messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            continue

        if role == "user":
            text_and_img = []
            tool_results = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "tool_result":
                    tc_id = blk.get("tool_use_id", "")
                    rc = blk.get("content", "")
                    if isinstance(rc, list):
                        rc = "\n".join(
                            x.get("text", "") for x in rc if isinstance(x, dict) and x.get("type") == "text"
                        )
                    tool_results.append({"role": "tool", "tool_call_id": tc_id, "content": str(rc)})
                elif btype == "text":
                    text_and_img.append({"type": "text", "text": blk.get("text", "")})
                elif btype == "image":
                    src = blk.get("source") or {}
                    if src.get("type") == "base64":
                        mt = src.get("media_type", "image/png")
                        data = src.get("data", "")
                        text_and_img.append({"type": "image_url", "image_url": {"url": f"data:{mt};base64,{data}"}})
                    elif src.get("type") == "url":
                        text_and_img.append({"type": "image_url", "image_url": {"url": src.get("url", "")}})
            for tr in tool_results:
                oai_messages.append(tr)
            if text_and_img:
                if all(x["type"] == "text" for x in text_and_img):
                    oai_messages.append({"role": "user", "content": "\n".join(x["text"] for x in text_and_img)})
                else:
                    oai_messages.append({"role": "user", "content": text_and_img})

        elif role == "assistant":
            texts = []
            tcs = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "text":
                    texts.append(blk.get("text", ""))
                elif btype == "tool_use":
                    tid = blk.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"
                    tname = blk.get("name", "")
                    raw_in = blk.get("input", {})
                    arg_str = json.dumps(raw_in, ensure_ascii=False) if not isinstance(raw_in, str) else raw_in
                    # Recall exact emitted parameter order for KV prefix cache identity!
                    arg_str, _ = RECALL_CACHE.recall_reordered(tid, tname, arg_str)
                    tcs.append({
                        "id": tid,
                        "type": "function",
                        "function": {"name": tname, "arguments": arg_str},
                    })
            amsg = {"role": "assistant", "content": "".join(texts) if texts else None}
            if tcs:
                amsg["tool_calls"] = tcs
            oai_messages.append(amsg)

    oai: dict = {
        "model": req.get("model") or default_model,
        "messages": oai_messages,
        "max_tokens": req.get("max_tokens", 4096),
        "stream": bool(req.get("stream", False)),
    }
    if oai["stream"]:
        oai["stream_options"] = {"include_usage": True}
    if "temperature" in req:
        oai["temperature"] = req["temperature"]
    if "top_p" in req:
        oai["top_p"] = req["top_p"]
    if "stop_sequences" in req and req["stop_sequences"]:
        oai["stop"] = req["stop_sequences"]

    # Tools (including KTV Anthropic hosted tool families: bash_*, text_editor_*, web_search_*)
    if req.get("tools"):
        mapped_tools = []
        for t in req["tools"]:
            if not isinstance(t, dict):
                continue
            tname = t.get("name", "")
            ttype = str(t.get("type", ""))
            schema = t.get("input_schema")
            if not schema and ttype and ttype != "custom":
                inc_stat("hosted_tools_mapped")
                if ttype.startswith("bash"):
                    tname = tname or "bash"
                    schema = {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}
                elif ttype.startswith("text_editor") or "str_replace" in ttype:
                    tname = tname or "str_replace_editor"
                    schema = {"type": "object", "properties": {"command": {"type": "string"}, "path": {"type": "string"}}, "required": ["command", "path"]}
                elif ttype.startswith("web_search"):
                    tname = tname or "web_search"
                    schema = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
                elif ttype.startswith("web_fetch"):
                    tname = tname or "web_fetch"
                    schema = {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}
                elif ttype.startswith("code_execution"):
                    tname = tname or "code_execution"
                    schema = {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}
                elif ttype.startswith("computer"):
                    tname = tname or "computer"
                    schema = {"type": "object", "properties": {"action": {"type": "string"}}, "required": ["action"]}
                else:
                    tname = tname or ttype
                    schema = {"type": "object", "properties": {}}
            if tname:
                mapped_tools.append({
                    "type": "function",
                    "function": {
                        "name": tname,
                        "description": t.get("description", f"Hosted tool {ttype}" if ttype else ""),
                        "parameters": schema or {"type": "object", "properties": {}},
                    },
                })
        if mapped_tools:
            oai["tools"] = mapped_tools
    tc = req.get("tool_choice")
    if isinstance(tc, dict):
        ttype = tc.get("type")
        if ttype == "auto":
            oai["tool_choice"] = "auto"
        elif ttype == "any":
            oai["tool_choice"] = "required"
        elif ttype == "none":
            oai["tool_choice"] = "none"
        elif ttype == "tool" and tc.get("name"):
            oai["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}

    # Thinking control (Anthropic Messages API: thinking is opt-in unless enabled or reasoning_effort given)
    tcfg = req.get("thinking")
    if tcfg is False or (isinstance(tcfg, dict) and tcfg.get("type") == "disabled"):
        oai["reasoning_effort"] = "none"
    elif isinstance(tcfg, dict) and str(tcfg.get("type", "")).lower() in ("enabled", "adaptive"):
        oai["reasoning_effort"] = req.get("reasoning_effort", "high")
        if isinstance(tcfg.get("budget_tokens"), (int, float)):
            oai["max_thinking_tokens"] = max(0, int(tcfg["budget_tokens"]))
        normalize_thinking_openai(oai)
    elif "reasoning_effort" in req:
        oai["reasoning_effort"] = req["reasoning_effort"]
        normalize_thinking_openai(oai)
    else:
        oai["reasoning_effort"] = "none"

    return oai


def map_stop_reason(finish_reason: str | None, has_tools: bool) -> str:
    if has_tools or finish_reason == "tool_calls":
        return "tool_use"
    if finish_reason == "length":
        return "max_tokens"
    return "end_turn"


class KtvGatewayServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 512

    def __init__(self, server_address, handler_cls, backend_host: str, backend_port: int, default_model: str):
        self.backend_host = backend_host
        self.backend_port = backend_port
        self.default_model = default_model
        super().__init__(server_address, handler_cls)

    def process_request(self, request, client_address):
        try:
            request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass
        return super().process_request(request, client_address)


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        # Quiet high-throughput access logging (errors still logged)
        pass

    def _backend_conn(self, timeout: int = 600) -> http.client.HTTPConnection:
        conn = http.client.HTTPConnection(self.server.backend_host, self.server.backend_port, timeout=timeout)
        conn.connect()
        if conn.sock:
            try:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except Exception:
                pass
        return conn

    def _read_body(self) -> bytes:
        max_bytes = 64 * 1024 * 1024  # 64 MiB hard cap (supports 1M-char + multi-image payloads safely)
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            chunks = []
            total = 0
            while True:
                line = self.rfile.readline()
                if not line:
                    break
                size_str = line.split(b";", 1)[0].strip()
                if not size_str:
                    continue
                try:
                    size = int(size_str, 16)
                except ValueError:
                    break
                if size <= 0:
                    while True:
                        trailer = self.rfile.readline()
                        if not trailer or trailer in (b"\r\n", b"\n"):
                            break
                    break
                total += size
                if total > max_bytes:
                    raise ValueError("Payload exceeds 64 MiB limit")
                chunks.append(self.rfile.read(size))
                self.rfile.readline()
            raw = b"".join(chunks)
        else:
            try:
                cl = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                cl = 0
            if cl > max_bytes:
                raise ValueError("Payload exceeds 64 MiB limit")
            raw = self.rfile.read(cl) if cl > 0 else b""
        # KTV v9.30: Transparent bounded Content-Encoding: gzip decompression (cuts WAN/frpc multi-image upload 3-5x!)
        ce = (self.headers.get("Content-Encoding") or "").lower()
        if "gzip" in ce and raw:
            import io as _io
            with gzip.GzipFile(fileobj=_io.BytesIO(raw)) as gz:
                dec = gz.read(max_bytes + 1)
            if len(dec) > max_bytes:
                raise ValueError("Decompressed payload exceeds 64 MiB limit")
            return dec
        return raw

    def _send_json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _start_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

    def _write_sse_raw(self, data: bytes, flush: bool = True) -> None:
        self.wfile.write(data)
        if flush:
            self.wfile.flush()

    def _write_anthropic_event(self, event: str, data: dict) -> None:
        line = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")
        self.wfile.write(line)
        self.wfile.flush()

    def _proxy_passthrough(self, method: str) -> None:
        t0 = time.perf_counter()
        body = self._read_body() if method in ("POST", "PUT", "PATCH") else None
        fwd_headers = {}
        for k, v in self.headers.items():
            if k.lower() in ("host", "connection", "content-length", "transfer-encoding"):
                continue
            fwd_headers[k] = v
        if body is not None:
            fwd_headers["Content-Length"] = str(len(body))
        try:
            conn = self._backend_conn()
        except Exception as exc:
            _log_backend_err("backend connect err", exc)
            self._send_json(503, {"error": {"message": "Inference backend unavailable", "type": "server_error"}})
            return
        headers_sent = False
        try:
            conn.request(method, self.path, body=body, headers=fwd_headers)
            resp = conn.getresponse()
            ctype = resp.getheader("Content-Type", "")
            if "text/event-stream" in ctype.lower():
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() in ("transfer-encoding", "connection", "content-length"):
                        continue
                    self.send_header(k, v)
                self.send_header("Connection", "close")
                self.end_headers()
                headers_sent = True
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    # Coalesce flush onto SSE event-boundary newline (2x fewer TCP send() syscalls, 0 added latency).
                    self._write_sse_raw(line, flush=(line in (b"\n", b"\r\n")))
                self.wfile.flush()
                if method == "POST":
                    _log_access(self.client_address[0], urlsplit(self.path).path, resp.status, 1, t0=t0, extra="passthrough=1")
                return
            data = resp.read()
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() in ("transfer-encoding", "connection", "content-length"):
                    continue
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            headers_sent = True
            if method != "HEAD":
                self.wfile.write(data)
            if method == "POST":
                _log_access(self.client_address[0], urlsplit(self.path).path, resp.status, 0, t0=t0, extra="passthrough=1")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            _log_backend_err("passthrough err", exc)
            if not headers_sent:
                self._send_json(502, {"error": {"message": "Inference backend error", "type": "server_error"}})
            _log_access(self.client_address[0], urlsplit(self.path).path, 502, 0, t0=t0, err=type(exc).__name__)
        finally:
            conn.close()

    def _fetch_backend_health(self) -> tuple[bool, dict]:
        try:
            conn = self._backend_conn(timeout=2)
            try:
                conn.request("GET", "/health")
                resp = conn.getresponse()
                raw = resp.read().decode("utf-8", "replace")
                if resp.status == 200:
                    try:
                        data = json.loads(raw)
                        if isinstance(data, dict):
                            return True, data
                    except Exception:
                        pass
                    return True, {}
                return False, {}
            finally:
                conn.close()
        except Exception:
            return False, {}

    def _check_backend_alive(self) -> bool:
        alive, _ = self._fetch_backend_health()
        return alive

    def do_HEAD(self):
        if self.path == "/health":
            alive = self._check_backend_alive()
            self.send_response(200 if alive else 503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Connection", "close")
            self.end_headers()
            return
        self._proxy_passthrough("HEAD")

    def do_GET(self):
        if self.path in ("/ktv/stats", "/gateway/stats"):
            with STATS_LOCK:
                snap = dict(STATS)
            snap["tool_recall_cache"] = RECALL_CACHE.stats()
            self._send_json(200, snap)
            return
        if self.path == "/health":
            alive, bhealth = self._fetch_backend_health()
            out = dict(bhealth)
            out["status"] = "ok" if alive else "degraded"
            out["backend_alive"] = alive
            out["gateway"] = "ktv-gateway"
            self._send_json(200 if alive else 503, out)
            return
        self._proxy_passthrough("GET")

    def do_POST(self):
        path = urlsplit(self.path).path
        try:
            if path == "/v1/chat/completions":
                self._handle_openai_chat()
            elif path == "/v1/messages":
                self._handle_anthropic_messages()
            elif path == "/v1/messages/count_tokens":
                self._handle_anthropic_count_tokens()
            else:
                self._proxy_passthrough("POST")
        except ValueError as exc:
            self._send_json(413, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            _log_access(self.client_address[0], path, 413, 0, err="PayloadTooLarge")

    def _handle_openai_chat(self):
        t_rx0 = time.perf_counter()
        cip = self.client_address[0]
        inc_stat("requests_openai")
        raw = self._read_body()
        t0 = time.perf_counter()
        rx_ms = (t0 - t_rx0) * 1000.0
        rx_tag = f"rx={rx_ms:.0f}ms kb={len(raw)//1024}" if (rx_ms >= 50.0 or len(raw) >= 262144) else ""
        try:
            payload = json.loads(raw)
        except Exception as exc:
            self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}", "type": "invalid_request_error"}})
            _log_access(cip, "/v1/chat/completions", 400, 0, t0=t0, err="InvalidJSON")
            return

        lg_tag = ""
        if isinstance(payload.get("messages"), list):
            media_err = check_media_budget_openai(payload["messages"])
            if media_err:
                self._send_json(413, {"error": {"message": media_err, "type": "invalid_request_error"}})
                _log_access(cip, "/v1/chat/completions", 413, 0, t0=t0, err="MediaBudget")
                return
            strip_system_billing_openai(payload["messages"])
            recall_tool_calls_openai(payload["messages"])
            reorder_tool_results_openai(payload["messages"])
            if len(payload["messages"]) >= 3:
                lg_tag = apply_cross_turn_loop_guard(payload["messages"], payload)
        tc_err = validate_tool_choice_openai(payload)
        if tc_err:
            self._send_json(400, {"error": {"message": tc_err, "type": "invalid_request_error"}})
            _log_access(cip, "/v1/chat/completions", 400, 0, t0=t0, err="InvalidToolChoice")
            return
        normalize_thinking_openai(payload)

        ntools = len(payload.get("tools") or []) if isinstance(payload.get("tools"), list) else 0
        th_tag = str(payload.get("reasoning_effort", "unset"))
        is_stream = bool(payload.get("stream", False))
        out_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Content-Length": str(len(out_body))}
        if "Authorization" in self.headers:
            headers["Authorization"] = self.headers["Authorization"]

        try:
            conn = self._backend_conn()
        except Exception as exc:
            _log_backend_err("openai backend err", exc)
            self._send_json(503, {"error": {"message": "Inference backend unavailable", "type": "server_error"}})
            _log_access(cip, "/v1/chat/completions", 503, int(is_stream), t0=t0, err="BackendUnavailable")
            return
        headers_sent = False
        ttft_ms = None
        pt = cached = ct = rtok = 0
        fin = ""
        try:
            conn.request("POST", "/v1/chat/completions", body=out_body, headers=headers)
            resp = conn.getresponse()
            if resp.status != 200 or not is_stream:
                data = resp.read()
                ns_tc = 0
                ns_cc = 0
                ns_rc = 0
                ns_sc = ""
                if resp.status == 200:
                    try:
                        obj = json.loads(data)
                        usage = obj.get("usage") or {}
                        pt = usage.get("prompt_tokens", 0)
                        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                        ct = usage.get("completion_tokens", 0)
                        rtok = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
                        if isinstance(obj.get("ktv_stats"), dict) and obj["ktv_stats"].get("stop_cause"):
                            ns_sc = str(obj["ktv_stats"]["stop_cause"])
                        for ch in obj.get("choices") or []:
                            if not fin and ch.get("finish_reason"):
                                fin = str(ch["finish_reason"])
                            msg = ch.get("message") or {}
                            if isinstance(msg.get("content"), str):
                                msg["content"] = sanitize_dsml(msg["content"])
                                ns_cc += len(msg["content"])
                            if isinstance(msg.get("reasoning_content"), str):
                                msg["reasoning_content"] = sanitize_dsml(msg["reasoning_content"])
                                ns_rc += len(msg["reasoning_content"])
                            for tc in msg.get("tool_calls") or []:
                                ns_tc += 1
                                fn = tc.get("function") or {}
                                RECALL_CACHE.record(tc.get("id", ""), fn.get("name", ""), fn.get("arguments", ""))
                        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                    except Exception:
                        pass
                self.send_response(resp.status)
                self.send_header("Content-Type", resp.getheader("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                headers_sent = True
                self.wfile.write(data)
                diag = f"ntools={ntools} th={th_tag} tc={ns_tc} cc={ns_cc} rc={ns_rc}" + (f" sc={ns_sc}" if ns_sc else "") + (f" {lg_tag}" if lg_tag else "")
                _log_access(cip, "/v1/chat/completions", resp.status, int(is_stream), pt=pt, cached=cached, ct=ct, rtok=rtok, fin=fin, t0=t0, extra=diag)
                return

            # Streaming SSE passthrough with cross-chunk zero-DSML guard + ToolCallRecallCache capture
            self._start_sse()
            headers_sent = True
            tc_acc: dict[int, dict] = {}
            c_guard = DsmlStreamGuard()
            r_guard = DsmlStreamGuard()
            cc_len = 0
            rc_len = 0
            has_think_tag = 0
            sc_val = ""
            with STATS_LOCK:
                dsml_before = STATS.get("dsml_sanitized", 0)
            while True:
                line = resp.readline()
                if not line:
                    break
                if line.startswith(b"data: "):
                    payload_bytes = line[6:].strip()
                    if payload_bytes == b"[DONE]":
                        self._write_sse_raw(b"data: [DONE]\n\n")
                        break
                    if ttft_ms is None and (b'"content":"' in payload_bytes or b'"reasoning_content":"' in payload_bytes or b'"tool_calls":' in payload_bytes):
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    # KTV v9.21 True Zero-Copy SSE Fast Path: bypass Python json.loads() on 99%+ normal
                    # token chunks (including continuous_usage_stats per-token usage chunks!) while
                    # preserving 100% DSML zero-leak safety and final summary usage parsing.
                    need_parse = (
                        b"tool_calls" in payload_bytes
                        or b"DSML" in payload_bytes
                        or b"<" in payload_bytes
                        or (b'"usage":' in payload_bytes and b'"choices":[]' in payload_bytes)
                        or b'"finish_reason":"' in payload_bytes
                        or b'"ktv_stats":' in payload_bytes
                        or bool(c_guard._buf)
                        or bool(r_guard._buf)
                    )
                    if not need_parse:
                        ci = payload_bytes.find(b'"content":"')
                        if ci >= 0:
                            ce = payload_bytes.find(b'"', ci + 11)
                            if ce > ci + 11:
                                cc_len += ce - (ci + 11)
                        ri = payload_bytes.find(b'"reasoning_content":"')
                        if ri >= 0:
                            re_pos = payload_bytes.find(b'"', ri + 21)
                            if re_pos > ri + 21:
                                rc_len += re_pos - (ri + 21)
                    if need_parse:
                        try:
                            obj = json.loads(payload_bytes)
                            if obj.get("usage"):
                                u = obj["usage"]
                                pt = u.get("prompt_tokens", pt)
                                cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", cached)
                                ct = u.get("completion_tokens", ct)
                                rtok = (u.get("completion_tokens_details") or {}).get("reasoning_tokens", rtok)
                            if isinstance(obj.get("ktv_stats"), dict) and obj["ktv_stats"].get("stop_cause"):
                                sc_val = str(obj["ktv_stats"]["stop_cause"])
                            modified = False
                            for ch in obj.get("choices") or []:
                                delta = ch.get("delta") or {}
                                if isinstance(delta.get("content"), str):
                                    new_c = c_guard.feed(delta["content"])
                                    if new_c != delta["content"]:
                                        delta["content"] = new_c
                                        modified = True
                                    if new_c:
                                        cc_len += len(new_c)
                                        if "<think>" in new_c or "</think>" in new_c:
                                            has_think_tag = 1
                                if isinstance(delta.get("reasoning_content"), str):
                                    new_r = r_guard.feed(delta["reasoning_content"])
                                    if new_r != delta["reasoning_content"]:
                                        delta["reasoning_content"] = new_r
                                        modified = True
                                    if new_r:
                                        rc_len += len(new_r)
                                if ch.get("finish_reason") is not None:
                                    fin = str(ch["finish_reason"])
                                    rem_c = c_guard.flush()
                                    if rem_c:
                                        delta["content"] = (delta.get("content") or "") + rem_c
                                        cc_len += len(rem_c)
                                        modified = True
                                    rem_r = r_guard.flush()
                                    if rem_r:
                                        delta["reasoning_content"] = (delta.get("reasoning_content") or "") + rem_r
                                        rc_len += len(rem_r)
                                        modified = True
                                for tc in delta.get("tool_calls") or []:
                                    idx = tc.get("index", 0)
                                    slot = tc_acc.setdefault(idx, {"id": "", "name": "", "args": []})
                                    if tc.get("id"):
                                        slot["id"] = tc["id"]
                                    fn = tc.get("function") or {}
                                    if fn.get("name"):
                                        slot["name"] += fn["name"]
                                    if fn.get("arguments"):
                                        slot["args"].append(fn["arguments"])
                            if modified:
                                line = b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n"
                        except Exception:
                            pass
                # Coalesce flush onto SSE event-boundary newline (2x fewer TCP send() syscalls, 0 added latency).
                self._write_sse_raw(line, flush=(line in (b"\n", b"\r\n")))

            for slot in tc_acc.values():
                if slot["id"] and slot["name"]:
                    RECALL_CACHE.record(slot["id"], slot["name"], "".join(slot["args"]))
            with STATS_LOCK:
                dsml_delta = STATS.get("dsml_sanitized", 0) - dsml_before
            diag = f"ntools={ntools} th={th_tag} tc={len(tc_acc)} cc={cc_len} rc={rc_len}"
            if sc_val:
                diag += f" sc={sc_val}"
            if dsml_delta:
                diag += f" dsml={dsml_delta}"
            if lg_tag:
                diag += f" {lg_tag}"
            if rx_tag:
                diag += f" {rx_tag}"
            if has_think_tag:
                diag += " ttag=1"
            _log_access(cip, "/v1/chat/completions", 200, 1, pt=pt, cached=cached, ct=ct, rtok=rtok, fin=fin or "eof", ttft_ms=ttft_ms, t0=t0, extra=diag)
        except (BrokenPipeError, ConnectionResetError):
            _log_access(cip, "/v1/chat/completions", 499, int(is_stream), pt=pt, cached=cached, ct=ct, rtok=rtok, fin="client_abort", ttft_ms=ttft_ms, t0=t0)
        except (http.client.HTTPException, OSError, TimeoutError) as exc:
            _log_backend_err("openai backend io err", exc)
            if not headers_sent:
                self._send_json(502, {"error": {"message": f"Backend connection lost: {type(exc).__name__}", "type": "server_error"}})
            _log_access(cip, "/v1/chat/completions", 502, int(is_stream), pt=pt, cached=cached, ct=ct, rtok=rtok, ttft_ms=ttft_ms, t0=t0, err=type(exc).__name__)
        finally:
            conn.close()

    def _handle_anthropic_count_tokens(self):
        raw = self._read_body()
        try:
            req = json.loads(raw)
        except Exception as exc:
            self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}})
            return
        verr = validate_anthropic_request(req, require_max_tokens=False)
        if verr:
            self._send_json(verr[0], {"type": "error", "error": {"type": "invalid_request_error", "message": verr[1]}})
            return
        serialized = json.dumps(req.get("messages", []), ensure_ascii=False) + json.dumps(req.get("system", ""), ensure_ascii=False) + json.dumps(req.get("tools", []), ensure_ascii=False)
        est = max(1, int(len(serialized) / 3.5))
        self._send_json(200, {"input_tokens": est})

    def _handle_anthropic_messages(self):
        t_rx0 = time.perf_counter()
        cip = self.client_address[0]
        inc_stat("requests_anthropic")
        raw = self._read_body()
        t0 = time.perf_counter()
        rx_ms = (t0 - t_rx0) * 1000.0
        rx_tag = f"rx={rx_ms:.0f}ms kb={len(raw)//1024}" if (rx_ms >= 50.0 or len(raw) >= 262144) else ""
        try:
            req = json.loads(raw)
        except Exception as exc:
            self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}})
            _log_access(cip, "/v1/messages", 400, 0, t0=t0, err="InvalidJSON")
            return
        verr = validate_anthropic_request(req, require_max_tokens=True)
        if verr:
            self._send_json(verr[0], {"type": "error", "error": {"type": "invalid_request_error", "message": verr[1]}})
            _log_access(cip, "/v1/messages", verr[0], 0, t0=t0, err="Validation")
            return

        req_model = req.get("model") or self.server.default_model
        oai_req = anthropic_to_openai(req, self.server.default_model)
        reorder_tool_results_openai(oai_req["messages"])
        lg_tag = apply_cross_turn_loop_guard(oai_req["messages"], oai_req) if len(oai_req["messages"]) >= 3 else ""
        tc_err = validate_tool_choice_openai(oai_req)
        if tc_err:
            self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": tc_err}})
            _log_access(cip, "/v1/messages", 400, 0, t0=t0, err="InvalidToolChoice")
            return
        # Always route backend model to KTV's served model name
        oai_req["model"] = self.server.default_model
        is_stream = bool(oai_req.get("stream", False))

        out_body = json.dumps(oai_req, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Content-Length": str(len(out_body))}
        try:
            conn = self._backend_conn()
        except Exception as exc:
            _log_backend_err("anthropic backend err", exc)
            self._send_json(503, {"type": "error", "error": {"type": "api_error", "message": "Inference backend unavailable"}})
            _log_access(cip, "/v1/messages", 503, int(is_stream), t0=t0, err="BackendUnavailable")
            return
        headers_sent = False
        ttft_ms = None
        pt = cached = ct = rtok = 0
        try:
            conn.request("POST", "/v1/chat/completions", body=out_body, headers=headers)
            resp = conn.getresponse()
            if resp.status != 200:
                err_txt = resp.read().decode("utf-8", errors="replace")
                err_msg = err_txt
                try:
                    parsed_err = json.loads(err_txt)
                    if isinstance(parsed_err, dict):
                        inner = parsed_err.get("error")
                        if isinstance(inner, dict) and isinstance(inner.get("message"), str):
                            err_msg = inner["message"]
                        elif isinstance(inner, str):
                            err_msg = inner
                except Exception:
                    pass
                err_type = "invalid_request_error" if 400 <= resp.status < 500 else "api_error"
                self._send_json(resp.status, {"type": "error", "error": {"type": err_type, "message": err_msg}})
                _log_access(cip, "/v1/messages", resp.status, int(is_stream), t0=t0, err="BackendHTTP")
                return

            msg_id = f"msg_{uuid.uuid4().hex[:24]}"

            if not is_stream:
                oai_resp = json.loads(resp.read().decode("utf-8"))
                ch = (oai_resp.get("choices") or [{}])[0]
                msg = ch.get("message") or {}
                blocks = []
                reasoning = sanitize_dsml(msg.get("reasoning_content") or msg.get("reasoning") or "")
                if reasoning:
                    blocks.append({"type": "thinking", "thinking": reasoning, "signature": deterministic_thinking_sig(reasoning)})
                text = sanitize_dsml(msg.get("content") or "")
                stop_seqs = req.get("stop_sequences") or []
                matched_stop = ch.get("matched_stop") or ch.get("stop_reason_detail")
                if not matched_stop and stop_seqs and ch.get("finish_reason") == "stop":
                    for sseq in stop_seqs:
                        if isinstance(sseq, str) and sseq and sseq in text:
                            text = text.split(sseq, 1)[0]
                            matched_stop = sseq
                            break
                    if not matched_stop and isinstance(stop_seqs, list) and len(stop_seqs) == 1 and isinstance(stop_seqs[0], str):
                        if ch.get("stop_reason") == stop_seqs[0] or (text and text[-1] in (" ", "\t", "\n", ":", "=")):
                            matched_stop = stop_seqs[0]
                if text:
                    blocks.append({"type": "text", "text": text})
                tcs = msg.get("tool_calls") or []
                for tc in tcs:
                    fn = tc.get("function") or {}
                    tid = tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"
                    tname = fn.get("name", "")
                    targs = fn.get("arguments", "{}")
                    RECALL_CACHE.record(tid, tname, targs)
                    try:
                        parsed_in = json.loads(targs) if isinstance(targs, str) else targs
                    except Exception:
                        parsed_in = {}
                    blocks.append({"type": "tool_use", "id": tid, "name": tname, "input": parsed_in})
                usage = oai_resp.get("usage") or {}
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                ptok = usage.get("prompt_tokens", 0)
                stop_reason_out = "stop_sequence" if matched_stop else map_stop_reason(ch.get("finish_reason"), bool(tcs))
                anth_usage = {
                    "input_tokens": max(0, ptok - cached),
                    "cache_read_input_tokens": cached,
                    "cache_creation_input_tokens": 0,
                    "output_tokens": usage.get("completion_tokens", 0),
                }
                rtok = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
                if rtok:
                    anth_usage["output_tokens_details"] = {"thinking_tokens": rtok}
                anth = {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": req_model,
                    "content": blocks,
                    "stop_reason": stop_reason_out,
                    "stop_sequence": matched_stop if matched_stop else None,
                    "usage": anth_usage,
                }
                self._send_json(200, anth)
                _log_access(cip, "/v1/messages", 200, 0, pt=ptok, cached=cached, ct=usage.get("completion_tokens", 0), rtok=rtok, fin=stop_reason_out, t0=t0)
                return

            # Strict Anthropic SSE State Machine
            self._start_sse()
            headers_sent = True
            self._write_anthropic_event("message_start", {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": req_model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0},
                },
            })

            next_block_idx = 0
            cur_kind: str | None = None
            cur_idx: int = -1
            thinking_buf: list[str] = []
            tool_blocks: dict[int, dict] = {}
            finish_reason = None
            final_usage = {}
            c_guard = DsmlStreamGuard()
            r_guard = DsmlStreamGuard()

            def close_current_block():
                nonlocal cur_kind, cur_idx
                if cur_kind is None:
                    return
                if cur_kind == "thinking":
                    sig = deterministic_thinking_sig("".join(thinking_buf))
                    self._write_anthropic_event("content_block_delta", {
                        "type": "content_block_delta",
                        "index": cur_idx,
                        "delta": {"type": "signature_delta", "signature": sig},
                    })
                self._write_anthropic_event("content_block_stop", {"type": "content_block_stop", "index": cur_idx})
                cur_kind = None
                cur_idx = -1

            while True:
                line = resp.readline()
                if not line:
                    break
                if line.startswith(b":"):
                    self._write_anthropic_event("ping", {"type": "ping"})
                    continue
                if not line.startswith(b"data:"):
                    continue
                ds = line[5:].strip()
                if ds == b"[DONE]":
                    break
                try:
                    obj = json.loads(ds)
                except Exception:
                    continue
                if obj.get("usage"):
                    final_usage = obj["usage"]
                choices = obj.get("choices") or []
                if not choices:
                    continue
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    finish_reason = ch0["finish_reason"]
                delta = ch0.get("delta") or {}

                r_tok = delta.get("reasoning_content") or delta.get("reasoning")
                if r_tok:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    r_tok = r_guard.feed(r_tok)
                    if r_tok:
                        if cur_kind != "thinking":
                            close_current_block()
                            cur_kind = "thinking"
                            cur_idx = next_block_idx
                            next_block_idx += 1
                            thinking_buf = []
                            self._write_anthropic_event("content_block_start", {
                                "type": "content_block_start",
                                "index": cur_idx,
                                "content_block": {"type": "thinking", "thinking": ""},
                            })
                        thinking_buf.append(r_tok)
                        self._write_anthropic_event("content_block_delta", {
                            "type": "content_block_delta",
                            "index": cur_idx,
                            "delta": {"type": "thinking_delta", "thinking": r_tok},
                        })

                c_tok = delta.get("content")
                if c_tok:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    c_tok = c_guard.feed(c_tok)
                    if c_tok:
                        if cur_kind != "text":
                            close_current_block()
                            cur_kind = "text"
                            cur_idx = next_block_idx
                            next_block_idx += 1
                            self._write_anthropic_event("content_block_start", {
                                "type": "content_block_start",
                                "index": cur_idx,
                                "content_block": {"type": "text", "text": ""},
                            })
                        self._write_anthropic_event("content_block_delta", {
                            "type": "content_block_delta",
                            "index": cur_idx,
                            "delta": {"type": "text_delta", "text": c_tok},
                        })

                for tc in delta.get("tool_calls") or []:
                    t_i = tc.get("index", 0)
                    fn = tc.get("function") or {}
                    if t_i not in tool_blocks:
                        close_current_block()
                        b_idx = next_block_idx
                        next_block_idx += 1
                        tid = tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"
                        tname = fn.get("name", "")
                        tool_blocks[t_i] = {"block_idx": b_idx, "id": tid, "name": tname, "args": []}
                        cur_kind = f"tool_{t_i}"
                        cur_idx = b_idx
                        self._write_anthropic_event("content_block_start", {
                            "type": "content_block_start",
                            "index": b_idx,
                            "content_block": {"type": "tool_use", "id": tid, "name": tname, "input": {}},
                        })
                    else:
                        slot = tool_blocks[t_i]
                        if fn.get("name"):
                            slot["name"] += fn["name"]
                    arg_part = fn.get("arguments")
                    if arg_part:
                        slot = tool_blocks[t_i]
                        slot["args"].append(arg_part)
                        self._write_anthropic_event("content_block_delta", {
                            "type": "content_block_delta",
                            "index": slot["block_idx"],
                            "delta": {"type": "input_json_delta", "partial_json": arg_part},
                        })

            rem_r = r_guard.flush()
            if rem_r:
                if cur_kind != "thinking":
                    close_current_block()
                    cur_kind = "thinking"
                    cur_idx = next_block_idx
                    next_block_idx += 1
                    thinking_buf = []
                    self._write_anthropic_event("content_block_start", {
                        "type": "content_block_start",
                        "index": cur_idx,
                        "content_block": {"type": "thinking", "thinking": ""},
                    })
                thinking_buf.append(rem_r)
                self._write_anthropic_event("content_block_delta", {
                    "type": "content_block_delta",
                    "index": cur_idx,
                    "delta": {"type": "thinking_delta", "thinking": rem_r},
                })
            rem_c = c_guard.flush()
            if rem_c:
                if cur_kind != "text":
                    close_current_block()
                    cur_kind = "text"
                    cur_idx = next_block_idx
                    next_block_idx += 1
                    self._write_anthropic_event("content_block_start", {
                        "type": "content_block_start",
                        "index": cur_idx,
                        "content_block": {"type": "text", "text": ""},
                    })
                self._write_anthropic_event("content_block_delta", {
                    "type": "content_block_delta",
                    "index": cur_idx,
                    "delta": {"type": "text_delta", "text": rem_c},
                })
            close_current_block()
            for slot in tool_blocks.values():
                if slot["id"] and slot["name"]:
                    RECALL_CACHE.record(slot["id"], slot["name"], "".join(slot["args"]))

            cached = (final_usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            ptok = final_usage.get("prompt_tokens", 0)
            ct = final_usage.get("completion_tokens", 0)
            rtok = (final_usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
            sr_out = map_stop_reason(finish_reason, bool(tool_blocks))
            delta_usage = {
                "input_tokens": max(0, ptok - cached),
                "cache_read_input_tokens": cached,
                "output_tokens": ct,
            }
            if rtok:
                delta_usage["output_tokens_details"] = {"thinking_tokens": rtok}
            self._write_anthropic_event("message_delta", {
                "type": "message_delta",
                "delta": {"stop_reason": sr_out, "stop_sequence": None},
                "usage": delta_usage,
            })
            self._write_anthropic_event("message_stop", {"type": "message_stop"})
            anth_extra = " ".join(x for x in (lg_tag, rx_tag) if x)
            _log_access(cip, "/v1/messages", 200, 1, pt=ptok, cached=cached, ct=ct, rtok=rtok, fin=sr_out, ttft_ms=ttft_ms, t0=t0, extra=anth_extra)
        except (BrokenPipeError, ConnectionResetError):
            _log_access(cip, "/v1/messages", 499, int(is_stream), pt=pt, cached=cached, ct=ct, rtok=rtok, fin="client_abort", ttft_ms=ttft_ms, t0=t0)
        except (http.client.HTTPException, OSError, TimeoutError) as exc:
            _log_backend_err("anthropic backend io err", exc)
            if not headers_sent:
                self._send_json(502, {"type": "error", "error": {"type": "api_error", "message": f"Backend connection lost: {type(exc).__name__}"}})
            _log_access(cip, "/v1/messages", 502, int(is_stream), pt=pt, cached=cached, ct=ct, rtok=rtok, ttft_ms=ttft_ms, t0=t0, err=type(exc).__name__)
        finally:
            conn.close()


def _hold_cpu_dma_latency(target_us: int = 15):
    """Hold Linux PM QoS /dev/cpu_dma_latency open (zero extra daemon) to eliminate deep-sleep jitter."""
    if sys.platform != "linux":
        return None
    try:
        fd = os.open("/dev/cpu_dma_latency", os.O_WRONLY)
        os.write(fd, struct.pack("<i", target_us))
        return fd
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description="KTV Production Inference Gateway")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8008)
    ap.add_argument("--backend-host", default="127.0.0.1")
    ap.add_argument("--backend-port", type=int, default=8009)
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214")
    args = ap.parse_args()

    qos_fd = _hold_cpu_dma_latency(15)
    srv = KtvGatewayServer((args.host, args.port), GatewayHandler, args.backend_host, args.backend_port, args.model)

    def _stop(_sig, _frame):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    print(f"[ktv-gateway] Listening on http://{args.host}:{args.port} -> backend http://{args.backend_host}:{args.backend_port} (model={args.model}, dma_qos={'15us' if qos_fd is not None else 'off'})", flush=True)
    try:
        srv.serve_forever()
    finally:
        if qos_fd is not None:
            try:
                os.close(qos_fd)
            except Exception:
                pass


if __name__ == "__main__":
    main()
