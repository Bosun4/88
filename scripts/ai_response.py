"""Response parsing, shape validation and legacy mock fixtures."""
from __future__ import annotations

import ast
import json
import re
from typing import Any, Dict, List, Optional, Tuple

if __package__:
    from .prediction_utils import (
        EXTERNAL_FACT_FIELDS, FULL_SPECTRUM_AUDIT_FIELDS, VALID_DIRS, _clip, _dir_from_any, _f, _i,
        _normalize_direction_probs, _normalize_top3, _parse_score, _score_btts, _score_direction,
        _score_from_candidate, _score_goal_band, prediction_engine,
    )
else:
    from prediction_utils import (
        EXTERNAL_FACT_FIELDS, FULL_SPECTRUM_AUDIT_FIELDS, VALID_DIRS, _clip, _dir_from_any, _f, _i,
        _normalize_direction_probs, _normalize_top3, _parse_score, _score_btts, _score_direction,
        _score_from_candidate, _score_goal_band, prediction_engine,
    )


def _single_pass_sse_payload(raw: str) -> Dict[str, Any]:
    """Only final assistant content is prediction JSON; never merge reasoning."""
    parts, finish = [], None
    returned_models = set()
    for line in raw.removeprefix(chr(0xfeff)).splitlines():
        if not line.startswith("data:"):
            continue
        value = line[5:].strip()
        if not value or value == "[DONE]":
            continue
        event = json.loads(value)
        if not isinstance(event, dict) or not isinstance(event.get('choices', []), list):
            raise ValueError('stream_invalid_event')
        if event.get('error'):
            raise ValueError('stream_provider_error')
        if isinstance(event.get('model'), str) and event['model']:
            returned_models.add(event['model'])
        for choice in event.get("choices", []):
            if not isinstance(choice, dict) or choice.get('index', 0) != 0:
                raise ValueError('stream_invalid_event')
            payload = choice.get('delta') or choice.get('message') or {}
            if not isinstance(payload, dict):
                raise ValueError('stream_invalid_event')
            content = payload.get('content')
            if finish and content:
                raise ValueError('stream_invalid_event')
            if isinstance(content, str):
                parts.append(content)
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
                if finish == 'length':
                    raise ValueError('stream_incomplete_length')
                if finish == 'content_filter':
                    raise ValueError('stream_content_filter')
                if finish != 'stop':
                    raise ValueError('stream_incomplete_finish')
    if finish != "stop":
        raise ValueError("stream_incomplete_or_truncated")
    if len(returned_models) > 1:
        raise ValueError('inconsistent_stream_model')
    return {'choices': [{'message': {'content': ''.join(parts)}, 'finish_reason': finish}],
            'model': next(iter(returned_models), None)}


def _extract_sse_response_text(raw: str) -> str:
    """Extract assistant text from OpenAI-compatible SSE streams.

    Some proxy providers return `text/event-stream` bodies even when the request
    did not ask for streaming. Treating the whole `data: {...}` stream as JSON
    makes every call look like `empty_or_invalid_json_object`; this then lets
    lower-authority phase1 rows leak into final predictions.
    """
    if not isinstance(raw, str) or "data:" not in raw[:2000]:
        return ""
    parts: List[str] = []
    best_objects: List[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            obj = json.loads(payload)
        except Exception:
            continue
        # Full JSON object may itself be carried as a text event.
        txt = _extract_response_text(obj) if not (isinstance(obj, dict) and "choices" in obj) else ""
        if txt and ("predictions" in txt or "critic_reports" in txt or "repairs" in txt):
            best_objects.append(txt)
        if isinstance(obj, dict):
            for ch in obj.get("choices", []) or []:
                if not isinstance(ch, dict):
                    continue
                delta = ch.get("delta") if isinstance(ch.get("delta"), dict) else {}
                msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
                for v in [delta.get("content"), delta.get("reasoning_content"), msg.get("content"), ch.get("text")]:
                    if isinstance(v, str) and v:
                        parts.append(v)
    joined = "".join(parts).strip()
    if joined:
        return joined
    if best_objects:
        best_objects.sort(key=len, reverse=True)
        return best_objects[0]
    return ""


def _extract_response_text(data: Any) -> str:
    candidates: List[Tuple[int, str]] = []

    def add(v: Any, bonus: int = 0) -> None:
        if isinstance(v, str):
            t = v.strip()
            if t:
                score = bonus
                if "predictions" in t or "critic_reports" in t or "repairs" in t:
                    score += 10
                if "final_direction" in t or "predicted_score" in t:
                    score += 5
                candidates.append((score, t))

    def walk(obj: Any, depth: int = 0) -> None:
        if depth > 8:
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k).lower() in {"reasoning", "reasoning_content", "thinking", "chain_of_thought", "thoughts"}:
                    continue
                if str(k).lower() in {"content", "text", "output_text", "answer", "result", "response"}:
                    add(v, 3)
                walk(v, depth + 1)
        elif isinstance(obj, list):
            for x in obj[:100]:
                walk(x, depth + 1)
        else:
            add(obj, 0)

    if isinstance(data, dict):
        for ch in data.get("choices", []) or []:
            if isinstance(ch, dict):
                msg = ch.get("message", {})
                if isinstance(msg, dict):
                    content = msg.get("content")
                    if isinstance(content, str):
                        add(content, 10)
                    elif isinstance(content, list):
                        for it in content:
                            if isinstance(it, dict):
                                add(it.get("text"), 10)
                                add(it.get("content"), 8)
                add(ch.get("text"), 5)
        add(data.get("output_text"), 10)
        add(data.get("text"), 5)
        walk(data)
    elif isinstance(data, str):
        sse_text = _extract_sse_response_text(data)
        if sse_text:
            add(sse_text, 20)
        add(data, 5)

    # Provider fallback: json.loads(raw_text) failed and async_call_ai_json wrapped
    # the body as {"raw": text}. Parse SSE before considering the raw envelope.
    if isinstance(data, dict) and isinstance(data.get("raw"), str):
        sse_text = _extract_sse_response_text(data.get("raw", ""))
        if sse_text:
            add(sse_text, 20)

    if not candidates:
        return ""
    candidates.sort(key=lambda x: (x[0], len(x[1])), reverse=True)
    return candidates[0][1]


def _strict_response_json(text: str) -> Any:
    """Preserve JSON contents; only tolerate a BOM and a complete outer fence."""
    try:
        return json.loads(text)
    except ValueError:
        clean = text.strip().removeprefix("\ufeff").strip()
        fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", clean,
                             flags=re.DOTALL | re.IGNORECASE)
        if fence:
            clean = fence.group(1)
        return json.loads(clean)


def _preclean_text(text: str) -> str:
    clean = text or ""
    clean = clean.replace("\ufeff", "").replace("\x00", "")
    clean = re.sub(r"<think(?:ing)?>.*?</think(?:ing)?>", "", clean, flags=re.DOTALL | re.IGNORECASE)
    clean = re.sub(r"```(?:json|JSON|javascript|js|python|txt)?", "", clean)
    clean = clean.replace("```", "")
    clean = clean.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    clean = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f]", "", clean)
    return clean.strip()


def _repair_truncated_json(text: str) -> str:
    """
    Attempts to repair a truncated JSON string by closing unclosed brackets, braces,
    and quotes. Handles trailing commas gracefully.
    """
    text = text.strip()
    if not text:
        return ""

    in_str = False
    quote_char = None
    esc = False

    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == quote_char:
                in_str = False
                quote_char = None
        else:
            if ch in ('"', "'"):
                in_str = True
                quote_char = ch

    if in_str:
        text += '"' if quote_char == '"' else "'"

    stack = []
    in_str = False
    esc = False
    quote_char = None

    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == quote_char:
                in_str = False
                quote_char = None
        else:
            if ch in ('"', "'"):
                in_str = True
                quote_char = ch
            elif ch in ('[', '{'):
                stack.append(ch)
            elif ch in (']', '}'):
                if stack:
                    last = stack[-1]
                    if (last == '[' and ch == ']') or (last == '{' and ch == '}'):
                        stack.pop()

    text = re.sub(r',\s*$', '', text)
    text = re.sub(r':\s*$', ': null', text)

    while stack:
        last = stack.pop()
        if last == '[':
            text += ']'
        elif last == '{':
            text += '}'

    return text


def _trim_to_parseable_prefix(text: str) -> str:
    """Last-resort repair for hard-truncated JSON (e.g. provider max-token cut).

    Walks backwards to the nearest structural safe point (after a comma, or a
    closing bracket/brace, or an opening bracket) dropping the trailing broken
    fragment (half-written key, dangling colon, mid-escape string), then closes
    all open brackets via _repair_truncated_json. Keeps every complete item
    that arrived before the cut. 2026-07-02: GPT critic/phase1 responses were
    valid-JSON prefixes cut mid-key, which the string/bracket closer alone
    could not fix.
    """
    s = (text or "").rstrip()
    if not s:
        return ""
    # Try progressively shorter prefixes ending at structural boundaries.
    for cut in range(len(s), max(0, len(s) - 20000), -1):
        ch = s[cut - 1]
        if ch not in ",{}[]":
            continue
        prefix = s[:cut].rstrip()
        # Drop a trailing comma so closing brackets stay valid.
        if prefix.endswith(","):
            prefix = prefix[:-1]
        candidate = _repair_truncated_json(prefix)
        try:
            json.loads(candidate)
            return candidate
        except Exception:
            continue
    return ""


def _json_loads_best_effort_object(text: str) -> Any:
    clean = _preclean_text(text)
    if not clean:
        return {}
    variants = [
        clean,
        re.sub(r",\s*([}\]])", r"\1", clean),
        _repair_truncated_json(clean),
        re.sub(r",\s*([}\]])", r"\1", _repair_truncated_json(clean))
    ]
    for cand in variants:
        try:
            return json.loads(cand)
        except Exception:
            pass
    for cand in variants:
        try:
            return ast.literal_eval(cand)
        except Exception:
            pass
    for frag in _balanced_fragments(clean):
        for cand in [frag, re.sub(r",\s*([}\]])", r"\1", frag), _repair_truncated_json(frag)]:
            try:
                return json.loads(cand)
            except Exception:
                try:
                    return ast.literal_eval(cand)
                except Exception:
                    continue
    trimmed = _trim_to_parseable_prefix(clean)
    if trimmed:
        try:
            obj = json.loads(trimmed)
            if isinstance(obj, (dict, list)) and obj:
                return obj
        except Exception:
            pass
    return {}


def _balanced_fragments(text: str) -> List[str]:
    frags: List[str] = []
    clean = _preclean_text(text)
    for start in [m.start() for m in re.finditer(r"[\[{]", clean)]:
        stack: List[str] = []
        in_str = False
        quote = ""
        esc = False
        end = -1
        for i in range(start, len(clean)):
            ch = clean[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == quote:
                    in_str = False
                continue
            if ch in ('"', "'"):
                in_str = True
                quote = ch
                continue
            if ch in "[{":
                stack.append(ch)
            elif ch in "]}":
                if not stack:
                    break
                last = stack.pop()
                if (last == "[" and ch != "]") or (last == "{" and ch != "}"):
                    break
                if not stack:
                    end = i + 1
                    break
        if end > start:
            frag = clean[start:end]
            if any(k in frag for k in ["predictions", "critic_reports", "repairs", "final_direction", "predicted_score"]):
                frags.append(frag)
    frags.sort(key=len, reverse=True)
    return frags[:20]


def _unwrap_predictions(obj: Any) -> List[Any]:
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for k in ["predictions", "results", "matches", "data", "items", "output"]:
            if isinstance(obj.get(k), list):
                return obj[k]
        if "match" in obj and ("predicted_score" in obj or "top3" in obj or "final_direction" in obj):
            return [obj]
    return []


def _normalize_web_research(item: Dict[str, Any]) -> Dict[str, Any]:
    engine = prediction_engine()
    web = item.get("web_research")
    if not isinstance(web, dict):
        audit = item.get("audit") if isinstance(item.get("audit"), dict) else {}
        web = audit.get("web_research") if isinstance(audit.get("web_research"), dict) else {}
    sources = web.get("sources", []) if isinstance(web, dict) else []
    if not isinstance(sources, list):
        sources = []
    if engine.AI_WEB_MAX_SOURCES_PER_MATCH > 0:
        sources = sources[:engine.AI_WEB_MAX_SOURCES_PER_MATCH]
    warnings = []
    used = bool(web.get("used", False)) if isinstance(web, dict) else False
    if used and not sources:
        warnings.append("web_used_but_no_sources")
    for i, src in enumerate(sources):
        if not isinstance(src, dict):
            warnings.append(f"source_{i}_not_object")
            continue
        if not src.get("title") and not src.get("url"):
            warnings.append(f"source_{i}_missing_title_url")
        if not src.get("claim"):
            warnings.append(f"source_{i}_missing_claim")
        if not src.get("published_at") and engine.AI_WARN_MISSING_PUBLISHED_AT:
            warnings.append(f"source_{i}_missing_published_at")
    return {
        "used": used,
        "failure_reason": str(web.get("failure_reason", "")) if isinstance(web, dict) else "web_research_missing",
        "search_queries": web.get("search_queries", []) if isinstance(web.get("search_queries", []), list) else [],
        "sources": sources,
        "freshness_grade": str(web.get("freshness_grade", "missing")) if isinstance(web, dict) else "missing",
        "key_findings": web.get("key_findings", []) if isinstance(web.get("key_findings", []), list) else [],
        "source_conflicts": web.get("source_conflicts", []) if isinstance(web.get("source_conflicts", []), list) else [],
        "validation_warnings": warnings,
    }


def _normalize_recommendation(item: Dict[str, Any]) -> Dict[str, Any]:
    rec = item.get("recommendation") if isinstance(item.get("recommendation"), dict) else {}
    tier = str(rec.get("tier", item.get("recommendation_tier", "D"))).strip().upper()
    if tier not in {"S", "A", "B", "C", "D"}:
        tier = "D"
    risk_tags = rec.get("risk_tags", [])
    if not isinstance(risk_tags, list):
        risk_tags = [str(risk_tags)] if risk_tags else []
    return {
        "tier": tier,
        "is_recommended": bool(rec.get("is_recommended", tier in {"S", "A", "B"})),
        "top4_priority": _i(rec.get("top4_priority", 99), 99),
        "bet_confidence": int(_clip(_f(rec.get("bet_confidence", item.get("ai_confidence", 0)), 0), 0, 100)),
        "direction_stability": str(rec.get("direction_stability", "unknown")),
        "score_stability": str(rec.get("score_stability", "unknown")),
        "risk_level": str(rec.get("risk_level", item.get("risk_level", "medium"))),
        "risk_tags": risk_tags[:12],
        "bet_action": str(rec.get("bet_action", "")),
        "why_this_can_fail": rec.get("why_this_can_fail", []) if isinstance(rec.get("why_this_can_fail", []), list) else [],
        "minimum_evidence_needed": rec.get("minimum_evidence_needed", []) if isinstance(rec.get("minimum_evidence_needed", []), list) else [],
        "why_recommended": str(rec.get("why_recommended", item.get("reason", "")))[:1500],
    }


def _copy_external_fact_fields_from_item(item: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in EXTERNAL_FACT_FIELDS:
        value = item.get(key)
        if value in (None, {}, []):
            audit = item.get("final_web_audit") if isinstance(item.get("final_web_audit"), dict) else {}
            value = audit.get(key)
        if key == "evidence_quality_score":
            if value not in (None, ""):
                out[key] = int(_clip(_f(value, 0), 0, 100))
        elif isinstance(value, (dict, list)):
            out[key] = value
    return out


def _copy_full_spectrum_audit_fields_from_item(item: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    final_audit = item.get("final_web_audit") if isinstance(item.get("final_web_audit"), dict) else {}
    for key in FULL_SPECTRUM_AUDIT_FIELDS:
        value = item.get(key)
        if value in (None, {}, []):
            value = final_audit.get(key)
        if isinstance(value, (dict, list)):
            out[key] = value
    return out


def _match_index_from_item(item: Dict[str, Any], fallback_idx: int, expected_set: set) -> Optional[int]:
    raw = item.get("match", item.get("index", item.get("match_index", item.get("id", item.get("序号")))))
    if isinstance(raw, int):
        return raw if raw in expected_set else None
    if raw is not None:
        s = str(raw).strip()
        m = re.match(r"^\s*(\d+)\s*$", s) or re.match(r"^\s*\[(\d+)\]", s) or re.search(r"(?:match|场次|第)\s*(\d+)", s, re.I)
        if m:
            idx = int(m.group(1))
            return idx if idx in expected_set else None
    return fallback_idx if fallback_idx in expected_set else None


def _normalize_base_predictions(obj: Any, expected_matches: List[int], source_model: str, phase: str) -> Dict[int, Dict[str, Any]]:
    items = _unwrap_predictions(obj)
    expected_set = set(expected_matches)
    out: Dict[int, Dict[str, Any]] = {}
    for pos, item in enumerate(items, 1):
        if not isinstance(item, dict):
            continue
        idx = _match_index_from_item(item, pos if pos in expected_set else expected_matches[min(pos - 1, len(expected_matches) - 1)], expected_set)
        if idx is None:
            continue
        predicted_score = _score_from_candidate(item.get("predicted_score", item.get("score", item.get("ai_score", ""))))
        if _parse_score(predicted_score)[0] is None:
            top3_raw = item.get("top3")
            if isinstance(top3_raw, list) and top3_raw:
                predicted_score = _score_from_candidate(top3_raw[0])
        if _parse_score(predicted_score)[0] is None:
            continue
        score_dir = _score_direction(predicted_score)
        raw_direction_value = item.get("final_direction", item.get("direction", ""))
        parsed_raw_dir = _dir_from_any(raw_direction_value)
        raw_dir = parsed_raw_dir or score_dir or "draw"
        final_direction = score_dir or raw_dir
        direction_conflict = bool(score_dir in VALID_DIRS and raw_dir in VALID_DIRS and score_dir != raw_dir)
        top3 = _normalize_top3(item, predicted_score)
        direction_probs = _normalize_direction_probs(item)
        web = _normalize_web_research(item)
        rec = _normalize_recommendation(item)
        external_facts = _copy_external_fact_fields_from_item(item)
        full_spectrum_audits = _copy_full_spectrum_audit_fields_from_item(item)
        warnings = []
        if direction_conflict:
            warnings.append(f"dir_score_conflict_protocol_fixed:{raw_dir}->{score_dir}")
        if raw_direction_value not in (None, "") and parsed_raw_dir is None:
            warnings.append(f"invalid_final_direction_protocol_fixed:{str(raw_direction_value)[:40]}->{final_direction}")
        if direction_probs.get("_synthetic_probs"):
            warnings.append("direction_probs_missing_unavailable")
        warnings.extend(web.get("validation_warnings", []))
        if not isinstance(item.get("anchor_audit"), dict):
            warnings.append("anchor_audit_missing_or_invalid")
        out[idx] = {
            "match": idx,
            "source_model": source_model,
            "source_phase": phase,
            "final_direction": final_direction,
            "raw_ai_direction": raw_dir,
            "predicted_score": predicted_score,
            "direction_probs": direction_probs,
            "goal_band": _score_goal_band(predicted_score),
            "btts": _score_btts(predicted_score),
            "top3": top3,
            "anchor_audit": item.get("anchor_audit", {}) if isinstance(item.get("anchor_audit"), dict) else {},
            "market_interpretation": item.get("market_interpretation", {}) if isinstance(item.get("market_interpretation"), dict) else {},
            "money_flow": item.get("money_flow", {}) if isinstance(item.get("money_flow"), dict) else {},
            "contextual_logic": item.get("contextual_logic", {}) if isinstance(item.get("contextual_logic"), dict) else {},
            "rejected_cases": item.get("rejected_cases", {}) if isinstance(item.get("rejected_cases"), dict) else {},
            "web_research": web,
            "final_web_audit": item.get("final_web_audit", {}) if isinstance(item.get("final_web_audit"), dict) else {},
            **external_facts,
            **full_spectrum_audits,
            "recommendation": rec,
            "data_quality": item.get("data_quality", {}) if isinstance(item.get("data_quality"), dict) else {},
            "reason": str(item.get("reason", item.get("analysis", item.get("explanation", ""))))[:5000],
            "validation_warnings": list(dict.fromkeys(warnings)),
            "raw_item": item,
        }
    return out


def parse_critic_reports(obj: Any) -> List[Dict[str, Any]]:
    if isinstance(obj, dict):
        rows = obj.get("critic_reports", obj.get("reports", []))
    elif isinstance(obj, list):
        rows = obj
    else:
        rows = []
    if not isinstance(rows, list):
        return []
    return [r for r in rows if isinstance(r, dict)]


def parse_repairs(obj: Any) -> List[Dict[str, Any]]:
    if isinstance(obj, dict):
        rows = obj.get("repairs", [])
    else:
        rows = []
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def _extract_json_lines_from_prompt(prompt: str) -> List[Dict[str, Any]]:
    rows = []
    for line in prompt.splitlines():
        line = line.strip()
        if not line.startswith("{") or not line.endswith("}"):
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and "match" in obj and "identity" in obj:
                rows.append(obj)
        except Exception:
            continue
    return rows


def _mock_score_from_anchors(e: Dict[str, Any], best: str, idx: int) -> str:
    anchor = e.get("ai_anchor_facts_no_judgement", {})
    score_f = anchor.get("score_anchor_facts", {}) if isinstance(anchor, dict) else {}
    total_f = anchor.get("total_goal_anchor_facts", {}) if isinstance(anchor, dict) else {}
    spec = score_f.get("specific_odds", {}) if isinstance(score_f, dict) else {}
    mode_g = total_f.get("mode_goals") if isinstance(total_f, dict) else None
    s00 = _f(spec.get("0-0"), 0)
    s11 = _f(spec.get("1-1"), 0)
    a4 = _f(total_f.get("specific_odds", {}).get("4"), 0) if isinstance(total_f, dict) else 0

    if 0 < s00 <= 11 and mode_g in (0, 1, 2):
        return "0-0" if idx % 2 else "1-0" if best == "home" else "0-1" if best == "away" else "0-0"
    if 0 < s11 <= 7.5 and mode_g in (1, 2, 3, None):
        return "1-1" if best == "draw" or idx % 2 == 0 else "2-1" if best == "home" else "1-2"
    if a4 > 6 and mode_g in (0, 1, 2, 3):
        if best == "home":
            return "1-0" if idx % 2 else "2-0"
        if best == "away":
            return "0-1" if idx % 2 else "0-2"
        return "0-0" if idx % 2 else "1-1"
    if mode_g in (4, 5, 6, 7):
        return "3-2" if best == "home" else "2-3" if best == "away" else "2-2"
    return {"home": "2-1" if idx % 3 == 0 else "1-0", "draw": "1-1" if idx % 2 == 0 else "0-0", "away": "1-2" if idx % 3 == 0 else "0-1"}.get(best, "1-1")


def _mock_ai_response(ai_name: str, phase: str, prompt: str, expected_matches: List[int]) -> Dict[str, Any]:
    if phase == "critic":
        return {"critic_reports": [{"match": idx, "critic_model": ai_name, "target_findings": [], "own_revision_hint": "mock critic: 未发现结构性硬冲突"} for idx in expected_matches]}
    if phase == "consistency":
        return {"repairs": [{"match": idx, "valid": True, "warnings": [], "repair": {}} for idx in expected_matches]}

    evs = _extract_json_lines_from_prompt(prompt)
    if not evs:
        evs = [{"match": idx, "identity": {"home_team": "Home", "away_team": "Away", "league": ""}, "lottery_market_1x2": {}, "derived_market_facts_no_judgement": {}, "ai_anchor_facts_no_judgement": {}} for idx in expected_matches]

    preds = []
    for e in evs:
        idx = int(e.get("match"))
        one = e.get("lottery_market_1x2", {})
        sp_h, sp_d, sp_a = _f(one.get("home"), 2.3), _f(one.get("draw"), 3.2), _f(one.get("away"), 3.1)
        implied = {"home": 1 / max(sp_h, 1.01), "draw": 1 / max(sp_d, 1.01), "away": 1 / max(sp_a, 1.01)}
        if ai_name == "grok" and idx % 5 == 0:
            best = "draw"
        elif ai_name == "gemini" and idx % 7 == 0:
            best = "away" if sp_a < sp_h else "home"
        else:
            best = max(implied.items(), key=lambda kv: kv[1])[0]
        if phase in ("final", "fallback_referee"):
            best = max(implied.items(), key=lambda kv: kv[1])[0]
        score = _mock_score_from_anchors(e, best, idx)
        probs_raw = implied.copy()
        s = sum(probs_raw.values()) or 1
        probs = {k: round(v / s * 100, 1) for k, v in probs_raw.items()}
        if probs[best] < max(probs.values()):
            probs[best] = max(probs.values())
        rec_tier = "A" if phase == "final" and max(probs.values()) >= 42 else "B" if max(probs.values()) >= 37 else "C"
        preds.append({
            "match": idx,
            "final_direction": _score_direction(score) or best,
            "predicted_score": score,
            "direction_probs": probs,
            "goal_band": _score_goal_band(score),
            "btts": _score_btts(score),
            "top3": [{"score": score, "prob": 15, "logic": f"mock {ai_name}/{phase}: 锚点闭环主比分"}, {"score": "1-1" if score != "1-1" else "1-0", "prob": 10, "logic": "mock secondary"}],
            "anchor_audit": {
                "answered_cross_anchor_questions": e.get("ai_anchor_facts_no_judgement", {}).get("mandatory_cross_anchor_questions", []),
                "zero_zero_case": "mock: 已审计0-0赔率与总进球模态",
                "one_one_case": "mock: 已审计1-1赔率与BTTS",
                "one_goal_margin_case": "mock: 已审计一球边际候选",
                "four_plus_case": "mock: 已审计4+尾部",
                "handicap_score_shape_case": "mock: 已审计让球盘比分形态",
                "league_style_case": "mock: 已审计联赛风格",
                "final_score_vs_anchor_summary": "mock: 仅用于工程测试，不代表真实命中率",
            },
            "market_interpretation": {"one_x_two": "mock", "handicap": "mock", "correct_score": "mock", "total_goals": "mock", "half_full_time": "mock", "external_market": "mock"},
            "money_flow": {"public_money_direction": "unclear", "sharp_money_direction": "unclear", "sharp_confidence": 0, "reverse_line_movement": False, "steam_move": "unclear", "evidence": "mock no real web"},
            "contextual_logic": {"league_style": "mock", "team_style": "mock", "tempo": "medium", "score_shape": "mock", "btts_likelihood": _score_btts(score), "rotation_risk": "unclear"},
            "rejected_cases": {"home": "mock", "draw": "mock", "away": "mock"},
            "web_research": {"used": False, "failure_reason": "AI_MOCK_MODE_no_real_web", "search_queries": [], "sources": [], "freshness_grade": "missing", "key_findings": [], "source_conflicts": []},
            "recommendation": {"tier": rec_tier, "is_recommended": rec_tier in {"S", "A", "B"}, "top4_priority": idx, "bet_confidence": int(max(probs.values())), "direction_stability": "medium", "score_stability": "medium", "risk_level": "medium", "risk_tags": ["mock_mode"], "why_recommended": "mock 用于工程测试，不代表真实命中率"},
            "data_quality": {"missing": ["real_web", "real_ai_reasoning"], "raw_packet_quality": "mock"},
            "reason": f"mock {ai_name}/{phase} response for engineering test",
            "final_web_audit": {"web_used_by_final": False, "decisive_web_evidence": [], "ignored_web_evidence": [], "web_confidence": 0},
        })
    return {"predictions": preds}


def _protocol_enforce_prediction(r: Dict[str, Any]) -> Dict[str, Any]:
    score = _score_from_candidate(r.get("predicted_score", ""))
    if _parse_score(score)[0] is None:
        return r
    score_dir = _score_direction(score)
    raw_dir = _dir_from_any(r.get("final_direction"))
    warnings = list(r.get("validation_warnings", []))
    if score_dir in VALID_DIRS and raw_dir in VALID_DIRS and score_dir != raw_dir:
        warnings.append(f"protocol_score_direction_conflict_preserved:{raw_dir}!={score_dir}")
        r["score_direction_conflict"] = True
    elif score_dir in VALID_DIRS and raw_dir not in VALID_DIRS:
        warnings.append(f"protocol_direction_filled_from_score:{score_dir}")
        r["final_direction"] = score_dir
    r["predicted_score"] = score
    r["goal_band"] = _score_goal_band(score)
    r["btts"] = _score_btts(score)
    r["top3"] = _normalize_top3(r, score)
    if not isinstance(r.get("anchor_audit"), dict):
        warnings.append("anchor_audit_missing_or_invalid")
        r["anchor_audit"] = {}
    r["validation_warnings"] = list(dict.fromkeys(warnings))
    return r


def normalize_ai_predictions(obj: Any, expected_matches: List[int], source_model: str, phase: str) -> Dict[int, Dict[str, Any]]:
    engine = prediction_engine()
    out = _normalize_base_predictions(obj, expected_matches, source_model, phase)
    for idx, row in out.items():
        raw_item = row.get("raw_item", {}) if isinstance(row.get("raw_item"), dict) else {}
        for k in [
            "score_cluster_audit", "sharp_money_audit", "recommendation_components",
            "risk_score_candidates", "tail_risk_flags", "confidence_downgrade_reason",
            "market_audit", "score_cluster_audit", "goal_market_audit", "market_conflicts", "candidate_scores",
            "public_heat_audit", "packet_news_risk_audit", "trap_candidates", "final_score_audit",
            "family_debate", *EXTERNAL_FACT_FIELDS, *FULL_SPECTRUM_AUDIT_FIELDS,
        ]:
            if k == "evidence_quality_score" and raw_item.get(k) not in (None, ""):
                row[k] = int(_clip(_f(raw_item.get(k), 0), 0, 100))
            elif isinstance(raw_item.get(k), (dict, list)):
                row[k] = raw_item.get(k)
        warnings = list(row.get("validation_warnings", []))
        if not isinstance(raw_item.get("score_cluster_audit"), dict):
            warnings.append("score_cluster_audit_missing_or_invalid")
        if not phase.startswith('panel_') and not isinstance(raw_item.get("sharp_money_audit"), dict):
            warnings.append("sharp_money_audit_missing_or_invalid")
        if not phase.startswith('panel_') and not isinstance(raw_item.get("recommendation_components"), dict):
            warnings.append("recommendation_components_missing_or_invalid")
        row["validation_warnings"] = list(dict.fromkeys(warnings))
        if not phase.startswith('panel_'):
            engine.apply_weak_home_tail_risk_protection(row)
    return out
