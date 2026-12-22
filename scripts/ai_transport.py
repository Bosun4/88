"""GPT transport and endpoint diagnostics. The production panel never retries."""
from __future__ import annotations

import asyncio
import copy
import json
import os
import re
import socket
import ssl
import time
from typing import Any, Dict, List, Optional, Tuple

if __package__:
    from .ai_response import (
        _extract_response_text, _json_loads_best_effort_object, _mock_ai_response,
        _single_pass_sse_payload, _strict_response_json,
    )
    from .prediction_utils import (
        _ensure_dir, prediction_engine,
    )
else:
    from ai_response import (
        _extract_response_text, _json_loads_best_effort_object, _mock_ai_response,
        _single_pass_sse_payload, _strict_response_json,
    )
    from prediction_utils import (
        _ensure_dir, prediction_engine,
    )


def _clean_env_key(*names: str) -> str:
    for name in names:
        v = str(os.environ.get(name, "")).strip(" \t\n\r\"'")
        if v:
            return v
    return ""


def _clean_env_url(*names: str) -> str:
    for name in names:
        v = str(os.environ.get(name, "")).strip(" \t\n\r\"'")
        if not v:
            continue
        m = re.search(r"(https?://[^\s'\"]+)", v)
        return m.group(1) if m else v
    return ""


def get_key_for_ai(ai_name: str) -> str:
    """Get model-specific API key. Each model now has its own dedicated key."""
    engine = prediction_engine()
    ep = engine._endpoint_candidates_for_ai(ai_name)
    return ep[0]["key"] if ep else ""


def get_url_for_ai(ai_name: str) -> str:
    """Get model-specific API URL. Each model now has its own dedicated URL."""
    engine = prediction_engine()
    ep = engine._endpoint_candidates_for_ai(ai_name)
    return ep[0]["url"] if ep else ""


def _model_for(ai_name: str) -> str:
    engine = prediction_engine()
    return engine.get_model_for(ai_name)


def _endpoint_candidates_for_ai(ai_name: str) -> List[Dict[str, Any]]:
    """Use only this provider's unnumbered URL/key and its single model."""
    name = str(ai_name or "").strip().lower()
    model = _model_for(name)
    if not model:
        return []
    prefix = name.upper()
    url = _clean_env_url(f"{prefix}_API_URL")
    key = _clean_env_key(f"{prefix}_API_KEY")
    if not url or not key:
        return []
    # Retain slot=1 in diagnostic records for existing history consumers.
    return [{"name": name, "ai_name": name, "slot": 1,
             "url": url, "key": key, "model": model}]


def _chat_url(base_url: str) -> str:
    u = (base_url or "").rstrip("/")
    if not u:
        return ""
    if u.endswith("/chat/completions") or "/chat/completions" in u:
        return u
    return u + "/chat/completions"


def debug_ai_config() -> None:
    engine = prediction_engine()
    print(f"[AI CONFIG] mode={engine.AI_RESEARCH_MODE} run_mode={engine.AI_RUN_MODE} mock={engine.AI_MOCK_MODE} native_web={engine.AI_NATIVE_WEB} chunk_size={engine.AI_CHUNK_SIZE} chunk_concurrency={engine.AI_CHUNK_CONCURRENCY} model_concurrency={engine.AI_MODEL_CONCURRENCY} phase1_parallel={engine.AI_PHASE1_PARALLEL} cross_exam={engine.AI_ENABLE_CROSS_EXAM} consistency_judge={engine.AI_ENABLE_CONSISTENCY_JUDGE} endpoint_policy=one_per_provider")
    for n in engine.AI_NAMES:
        eps = engine._endpoint_candidates_for_ai(n)
        if not eps:
            print(f"[AI CONFIG] {n.upper()} endpoints=<missing>")
            continue
        for ep in eps:
            print(f"[AI CONFIG] {n.upper()} model={ep['model']} credentials_configured=True endpoint_configured=True")


def _is_retryable_ai_status(status: Dict[str, Any]) -> bool:
    """Transient failures worth retrying for the final referee.

    Retryable: HTTP 429/5xx (channel saturation), timeouts, transport errors,
    and empty/parse_failed completions (provider returned 0 completion tokens
    under load). Non-retryable: no_key/no_url/aiohttp_missing/http_4xx (except 429).
    """
    st = str(status.get("status", "")).lower()
    if st in {"timeout", "error", "parse_failed"}:
        return True
    if st.startswith("http_"):
        code = st.replace("http_", "")
        if code == "429":
            return True
        if code.startswith("5"):
            return True
    return False


async def async_call_ai_json_with_retry(session: Optional[Any], ai_name: str, system_text: str, prompt: str, phase: str, expected_matches: List[int], max_retries: int = 0) -> Tuple[str, Any, Dict[str, Any]]:
    """Wrap async_call_ai_json with bounded exponential-backoff retry on transient errors.

    Only used for final/fallback referee phases. The first OK result wins; on
    repeated transient failure the last status is returned so the caller can
    fall through to the fallback referee or abstain.
    """
    engine = prediction_engine()
    attempts = max(0, int(max_retries)) + 1
    last: Tuple[str, Any, Dict[str, Any]] = (ai_name, {}, {"ok": False, "status": "not_called"})
    for attempt in range(attempts):
        name, obj, st = await engine.async_call_ai_json(session, ai_name, system_text, prompt, phase, expected_matches)
        last = (name, obj, st)
        if st.get("ok"):
            if attempt > 0:
                st["retry_succeeded_on_attempt"] = attempt + 1
            return last
        if attempt < attempts - 1 and _is_retryable_ai_status(st):
            delay = (engine.AI_FINAL_RETRY_BASE_DELAY / 1000.0) * (2 ** attempt)
            print(f"  [RETRY] {ai_name.upper()} {phase} attempt {attempt + 1}/{attempts} failed status={st.get('status')}; retrying in {delay:.1f}s")
            try:
                await asyncio.sleep(delay)
            except Exception:
                pass
            continue
        break
    return last


def transport_failure(exc):
    """Classify connection failures without recording URLs or credentials."""
    causes, current = [], exc
    while current is not None and all(current is not c for c in causes):
        causes.append(current)
        current = getattr(current, 'os_error', None) or current.__cause__
    def has_type(*names):
        return any(any(cls.__name__ in names for cls in type(c).__mro__) for c in causes)
    if any(isinstance(c, ssl.SSLCertVerificationError) for c in causes) or has_type('ClientConnectorCertificateError'):
        kind, message = 'tls_certificate_error', 'TLS certificate verification failed before model inference.'
    elif any(isinstance(c, ssl.SSLError) for c in causes) or has_type('ClientConnectorSSLError'):
        kind, message = 'tls_handshake_error', 'TLS handshake failed before model inference.'
    elif any(isinstance(c, socket.gaierror) for c in causes) or has_type('ClientConnectorDNSError'):
        kind, message = 'dns_error', 'Endpoint name resolution failed before model inference.'
    elif has_type('ClientConnectorError') or any(isinstance(c, ConnectionError) for c in causes):
        kind, message = 'connect_error', 'Endpoint connection failed before model inference.'
    else:
        kind, message = 'error', 'Request failed; inspect the error type and stage.'
    return {'status': kind, 'error_type': type(exc).__name__, 'error': message}


async def async_call_ai_json(session: Optional[Any], ai_name: str, system_text: str, prompt: str, phase: str, expected_matches: List[int]) -> Tuple[str, Any, Dict[str, Any]]:
    engine = prediction_engine()
    t0 = time.time()
    if ai_name != 'gpt':
        return ai_name, {}, {'ok': False, 'status': 'unsupported_provider', 'ai_name': ai_name}
    bounded = phase == 'single_pass' or phase.startswith('panel_')
    endpoints = engine._endpoint_candidates_for_ai(ai_name)[:1]
    model = endpoints[0]["model"] if endpoints else _model_for(ai_name)
    status = {"ok": False, "ai_name": ai_name, "model": model, "phase": phase, "elapsed": 0.0}

    if engine.AI_MOCK_MODE:
        raw_obj = _mock_ai_response(ai_name, phase, prompt, expected_matches)
        status.update({"ok": True, "status": "mock_ok", "elapsed": round(time.time() - t0, 3)})
        _update_call_status(ai_name, phase, status)
        return ai_name, raw_obj, status

    if engine.aiohttp is None:
        status.update({"status": "aiohttp_missing"})
        _update_call_status(ai_name, phase, status)
        return ai_name, {}, status

    if not endpoints:
        # Backward-compatible escape hatch for tests or callers that monkeypatch
        # the legacy get_key_for_ai/get_url_for_ai helpers directly.
        legacy_key = engine.get_key_for_ai(ai_name)
        legacy_url = engine.get_url_for_ai(ai_name)
        if legacy_key and legacy_url:
            endpoints = [{
                "name": f"{str(ai_name).lower()}_legacy",
                "ai_name": str(ai_name).lower(),
                "slot": 1,
                "url": legacy_url,
                "key": legacy_key,
                "model": _model_for(ai_name),
            }]
        else:
            status.update({"status": "no_key", "endpoint_count": 0})
            _update_call_status(ai_name, phase, status)
            return ai_name, {}, status

    temperature = engine.AI_TEMPERATURE_FINAL if phase in ("final", "panel_final", "fallback_referee", "family_debate_referee") else engine.AI_TEMPERATURE_CRITIC if phase == "critic" else engine.AI_TEMPERATURE_PHASE1
    endpoint = endpoints[0]
    ep_t0 = time.time()
    model = endpoint["model"]
    url = _chat_url(endpoint["url"])
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {endpoint['key']}"}
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "system", "content": system_text}, {"role": "user", "content": prompt}],
        "temperature": temperature,
        "stream": bounded and engine._env_bool("AI_STREAM", phase.startswith("panel_")),
    }
    if engine.AI_USE_RESPONSE_FORMAT:
        payload["response_format"] = {"type": "json_object"}
    if engine.AI_MAX_OUTPUT_TOKENS > 0:
        payload["max_tokens"] = engine.AI_MAX_OUTPUT_TOKENS
    status = {
        "ok": False,
        "ai_name": ai_name,
        "model": model,
        "phase": phase,
        "match_ids": list(expected_matches),
        "elapsed": 0.0,
        "endpoint_name": endpoint["name"],
        "endpoint_slot": endpoint["slot"],
        "endpoint_attempt": 1,
        "endpoint_total": 1,
        "prompt_chars": len(prompt),
        "output_limit": payload.get('max_tokens'),
    }
    try:
        read_timeout = engine.AI_FINAL_READ_TIMEOUT if phase in ("final", "panel_final", "fallback_referee", "family_debate_referee") else engine.AI_READ_TIMEOUT
        total_timeout = (min(180, max(1, engine.AI_HTTP_TOTAL_TIMEOUT)) if bounded
                         else None if engine.AI_HTTP_TOTAL_TIMEOUT <= 0 else engine.AI_HTTP_TOTAL_TIMEOUT)
        timeout = engine.aiohttp.ClientTimeout(
            total=total_timeout,
            connect=None if engine.AI_CONNECT_TIMEOUT <= 0 else engine.AI_CONNECT_TIMEOUT,
            sock_connect=None if engine.AI_CONNECT_TIMEOUT <= 0 else engine.AI_CONNECT_TIMEOUT,
            sock_read=None if read_timeout <= 0 else read_timeout,
        )
        assert session is not None
        async with session.post(url, headers=headers, json=payload, timeout=timeout, allow_redirects=False) as r:
            text = await r.text()
            if r.status < 200 or r.status >= 300:
                status.update({"status": f"http_{r.status}", "http_error": "Provider rejected request; response body withheld", "elapsed": round(time.time() - ep_t0, 1)})
                _update_call_status(ai_name, phase, status)
                return ai_name, {}, status
            status['response_chars'] = len(text)
            try:
                data = json.loads(text)
            except ValueError:
                data = {"raw": text}
            choices = data.get("choices") if isinstance(data, dict) else None
            if not isinstance(choices, list):
                choices = []
            if bounded and any(
                c.get("finish_reason") == "length" for c in choices if isinstance(c, dict)
            ):
                status.update(ok=False, status="output_truncated", elapsed=round(time.time()-ep_t0, 1))
                _update_call_status(ai_name, phase, status)
                return ai_name, {}, status
            if bounded and isinstance(data, dict) and isinstance(data.get('raw'), str) and 'data:' in data['raw'][:2000]:
                try:
                    data = _single_pass_sse_payload(data['raw'])
                except ValueError as exc:
                    # A small allowlist, never echo provider text, event values or URLs.
                    kind = {'stream_incomplete_length': 'output_truncated',
                            'stream_incomplete_or_truncated': 'stream_incomplete',
                            'stream_incomplete_finish': 'stream_incomplete',
                            'stream_content_filter': 'content_filtered',
                            'stream_invalid_event': 'stream_invalid_event',
                            'stream_provider_error': 'stream_provider_error',
                            'inconsistent_stream_model': 'inconsistent_stream_model'}.get(str(exc), 'stream_invalid_event')
                    status.update(status=kind, error_type=type(exc).__name__, elapsed=round(time.time()-ep_t0, 1))
                    _update_call_status(ai_name, phase, status)
                    return ai_name, {}, status
            returned_model = data.get('model') if isinstance(data, dict) else None
            if isinstance(returned_model, str) and re.fullmatch(r'gpt-[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}', returned_model):
                status['response_model'] = returned_model
            raw_text = _extract_response_text(data)
            status['answer_chars'] = len(raw_text)
            if engine.AI_SAVE_RAW_RESPONSE:
                _save_debug_dump(ai_name, phase, data, raw_text)
            if bounded:
                try:
                    obj = _strict_response_json(raw_text)
                except (TypeError, ValueError):
                    obj = {}
            else:
                obj = _json_loads_best_effort_object(raw_text)
            if not isinstance(obj, (dict, list)) or not obj:
                status.update({
                    "ok": False,
                    "status": "parse_failed",
                    "parse_error": "empty_or_invalid_json_object",
                    "raw_excerpt": "Invalid provider output withheld",
                    "elapsed": round(time.time() - ep_t0, 1),
                })
                _update_call_status(ai_name, phase, status)
                return ai_name, {}, status
            status.update({"ok": True, "status": "ok", "elapsed": round(time.time() - ep_t0, 1), "total_elapsed": round(time.time() - t0, 1)})
            _update_call_status(ai_name, phase, status)
            return ai_name, obj, status
    except asyncio.TimeoutError:
        status.update({"status": "timeout", "elapsed": round(time.time() - ep_t0, 1)})
    except Exception as e:
        status.update({**transport_failure(e), "elapsed": round(time.time() - ep_t0, 1)})
    _update_call_status(ai_name, phase, status)
    return ai_name, {}, status


def _update_call_status(ai_name: str, phase: str, status: Dict[str, Any]) -> None:
    engine = prediction_engine()
    cur = engine.AI_CALL_STATUS.setdefault(ai_name, {})
    cur[phase] = copy.deepcopy(status)
    cur["last_status"] = status.get("status")
    cur["model"] = status.get("model")


def _save_debug_dump(ai_name: str, phase: str, data: Any, raw_text: str = "") -> None:
    try:
        _ensure_dir("data/debug_v20")
        ts = time.time_ns()
        with open(f"data/debug_v20/{ai_name}_{phase}_{ts}.json", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        if raw_text:
            with open(f"data/debug_v20/{ai_name}_{phase}_{ts}.txt", "w", encoding="utf-8") as f:
                f.write(raw_text)
    except Exception:
        pass
