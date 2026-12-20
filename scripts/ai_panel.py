"""Panel-only production entry and historical prompt builders for compatibility."""
from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any, Dict, List, Optional

if __package__:
    from .ai_response import (
        _protocol_enforce_prediction, normalize_ai_predictions, parse_critic_reports, parse_repairs,
    )
    from .ai_transport import (
        debug_ai_config,
    )
    from .prediction_utils import (
        EXTERNAL_FACT_FIELDS, FULL_SPECTRUM_AUDIT_FIELDS, _ensure_dir, _hash_obj, _i, _now_ts,
        _safe_json_line, _short_hash, prediction_engine,
    )
else:
    from ai_response import (
        _protocol_enforce_prediction, normalize_ai_predictions, parse_critic_reports, parse_repairs,
    )
    from ai_transport import (
        debug_ai_config,
    )
    from prediction_utils import (
        EXTERNAL_FACT_FIELDS, FULL_SPECTRUM_AUDIT_FIELDS, _ensure_dir, _hash_obj, _i, _now_ts,
        _safe_json_line, _short_hash, prediction_engine,
    )


def require_panel_mode(value: str) -> str:
    mode = str(value).strip().lower() or "panel"
    if mode != "panel":
        raise ValueError("AI_RUN_MODE must be panel; legacy runners are disabled")
    return mode


GROK_WEBMAX_EXTERNAL_INTELLIGENCE_ADDENDUM = (
    "你的联网重点：你是 Grok Web-Max 外部事实总参谋，不是比分裁判。必须最大化搜索并结构化输出可验证赛前事实："
    "伤停/停赛/复出、预计或官方首发、比赛阶段/晋级规则/90分钟与加时点球语义、赛程密度/旅行疲劳、天气/场地/中立场、"
    "官方公告/主流媒体/跟队记者/数据站，以及 Bet365/William Hill/威廉希尔/Pinnacle/竞彩/百家均值等当前赔率、亚盘、大小球、正确比分快照。"
    "必须排查脏数据：无 URL、过期新闻、预测站搬运、社媒传闻、盘口快照伪装时间序列、Bet365/威廉/Pinnacle/竞彩方向冲突、赔率升水降水与大小球变化不一致。"
    "每条会影响方向、比分或推荐等级的 claim 必须进入 external_fact_table，并包含 category、claim、source_type、source_title、source_url、published_at、freshness、confidence、impact_direction、why_it_matters。"
    "必须输出 source_conflict_audit、evidence_quality_score(0-100)、minimum_evidence_needed、external_facts_decision_impact。"
    "source_type 优先级：official > mainstream_media > beat_reporter > data_site > prediction_site > social_rumor。"
    "无 URL、url 为 #、过旧新闻、单一预测站、社媒传闻均不得作为升权硬证据；只能降级或标记 risk_only。"
    "禁止编造盘口时间序列；当前赔率只能作为 market_snapshot，不能推导 T-60m/T-30m、临场回补、资金持续流入、诱盘闭环。"
    "若 sources 缺失或质量低，必须写 missing_external_confirmation，不得把伤停/首发/战意/赛程/天气当硬证据升推荐。"
)


def _web_research_instruction(role: str) -> str:
    engine = prediction_engine()
    if not engine.AI_NATIVE_WEB:
        return "AI_NATIVE_WEB=false：如果无法联网，web_research.used=false，failure_reason 写 no_web_capability_or_disabled。"
    common = (
        "必须执行 Web-Augmented Match Research。若你的 API/模型具备联网能力，必须搜索并输出 sources；"
        "若无法联网，web_research.used=false 且 failure_reason 写 no_web_tool_available，禁止编造来源。"
        "所有影响方向/比分/推荐等级的联网信息必须进入 web_research.sources。来源必须有 title/url/published_at/claim；"
        "没有来源的所谓最新消息不能作为硬证据。"
    )
    if role == "gpt":
        return common + "你的联网重点：外部欧赔/亚盘/交易所、赔率时间点。注意：evidence 里的 dual_market_divergence_calibration 已经用 Shin 法算出国内竞彩 vs 国际清算盘的 skew 偏斜度与 z_gap，这是已成事实，你必须直接解读该结果（不要重复联网去算一遍分歧），联网仅用于验证/补充该偏斜是否有基本面支撑。"
    if role == "grok":
        return common + GROK_WEBMAX_EXTERNAL_INTELLIGENCE_ADDENDUM
    if role == "gemini":
        return common + "你的联网重点：Bet365/William Hill/威廉希尔/Pinnacle/竞彩/百家均值赔率差异、升水降水、亚盘、大小球、正确比分簇、球队节奏/xG/xGA、伤停首发、天气场地、淘汰赛90分钟平局/加时点球风险、战术与爆冷土壤。"
    return common + "你的联网重点：审计三家来源质量、冲突来源、新鲜度，以及哪些外部信息真正改变判断。"


def _make_run_id(evidence_all: List[Dict[str, Any]]) -> str:
    first = ""
    if evidence_all:
        ident = evidence_all[0].get("identity", {})
        first = f"{ident.get('home_team','')}_{ident.get('away_team','')}"
    safe = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", first)[:32]
    return f"{_now_ts()}_{len(evidence_all)}m_{_short_hash(_hash_obj(evidence_all))}_{safe}".strip("_")


def _save_snapshot(run_id: str, tag: str, obj: Any) -> str:
    engine = prediction_engine()
    if not engine.AI_PHASE_SNAPSHOT_ENABLED:
        return ""
    try:
        _ensure_dir(engine.AI_PHASE_RESULT_DIR)
        path = os.path.join(engine.AI_PHASE_RESULT_DIR, f"{run_id}_{tag}.json")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
        os.replace(tmp, path)
        return path
    except Exception as e:
        print(f"[SNAPSHOT ERROR] {tag}: {str(e)[:160]}")
        return ""


def _chunk_evidence(evidence_all: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    engine = prediction_engine()
    chunks: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    cur_len = 0
    for e in evidence_all:
        s = len(_safe_json_line(e))
        if cur and (len(cur) >= engine.AI_CHUNK_SIZE or cur_len + s > engine.AI_MAX_PROMPT_CHARS_PER_CHUNK):
            chunks.append(cur)
            cur, cur_len = [], 0
        cur.append(e)
        cur_len += s
    if cur:
        chunks.append(cur)
    return chunks


async def _run_one_chunk(session: Optional[Any], run_id: str, chunk_id: int, evidence_batch: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    engine = prediction_engine()
    expected = [int(e["match"]) for e in evidence_batch]
    print(f"  [Chunk {chunk_id}] matches={expected} size={len(evidence_batch)}")

    phase1: Dict[str, Dict[int, Dict[str, Any]]] = {n: {} for n in engine.PHASE1_NAMES}
    phase1_status: Dict[str, Dict[str, Any]] = {}
    phase1_returns = []
    if engine.AI_PHASE1_PARALLEL:
        tasks = []
        for ai in engine.PHASE1_NAMES:
            prompt = build_phase1_prompt(evidence_batch, ai)
            tasks.append(engine.async_call_ai_json_with_retry(session, ai, _phase1_system(ai), prompt, "phase1", expected, engine.AI_PHASE1_RETRY_MAX))
        phase1_returns = await asyncio.gather(*tasks, return_exceptions=True)
    else:
        for ai in engine.PHASE1_NAMES:
            prompt = build_phase1_prompt(evidence_batch, ai)
            try:
                phase1_returns.append(await engine.async_call_ai_json_with_retry(session, ai, _phase1_system(ai), prompt, "phase1", expected, engine.AI_PHASE1_RETRY_MAX))
            except Exception as exc:
                phase1_returns.append(exc)
    for ret in phase1_returns:
        if isinstance(ret, Exception):
            print(f"  [Chunk {chunk_id}] Phase1 exception: {ret}")
            continue
        ai, obj, st = ret
        rows = normalize_ai_predictions(obj, expected, ai, "phase1")
        phase1[ai] = rows
        phase1_status[ai] = {"ok": bool(st.get("ok")), "status": st.get("status"), "retry_succeeded_on_attempt": st.get("retry_succeeded_on_attempt")}
        print(f"  [Chunk {chunk_id}] {ai.upper()} phase1 {len(rows)}/{len(expected)} status={st.get('status')}")
    engine._save_snapshot(run_id, f"chunk{chunk_id}_phase1", {"phase1": {m: {str(k): v for k, v in rows.items()} for m, rows in phase1.items()}, "status": engine.AI_CALL_STATUS})

    critic_reports: Dict[str, List[Dict[str, Any]]] = {}
    if engine.AI_ENABLE_CROSS_EXAM:
        if engine.AI_PHASE1_PARALLEL:
            critic_tasks = []
            for ai in engine.PHASE1_NAMES:
                prompt = build_critic_prompt(evidence_batch, ai, phase1)
                critic_tasks.append(engine.async_call_ai_json_with_retry(session, ai, _phase1_system(ai), prompt, "critic", expected, engine.AI_PHASE1_RETRY_MAX))
            critic_returns = await asyncio.gather(*critic_tasks, return_exceptions=True)
        else:
            critic_returns = []
            for ai in engine.PHASE1_NAMES:
                prompt = build_critic_prompt(evidence_batch, ai, phase1)
                try:
                    critic_returns.append(await engine.async_call_ai_json_with_retry(session, ai, _phase1_system(ai), prompt, "critic", expected, engine.AI_PHASE1_RETRY_MAX))
                except Exception as exc:
                    critic_returns.append(exc)
        for ret in critic_returns:
            if isinstance(ret, Exception):
                continue
            ai, obj, st = ret
            critic_reports[ai] = parse_critic_reports(obj)
            print(f"  [Chunk {chunk_id}] {ai.upper()} critic reports={len(critic_reports[ai])} status={st.get('status')}")
    engine._save_snapshot(run_id, f"chunk{chunk_id}_critics", {"critic_reports": critic_reports, "status": engine.AI_CALL_STATUS})

    final_rows: Dict[int, Dict[str, Any]] = {}
    final_ai = engine.AI_FINAL_REFEREE_MODEL if engine.AI_FINAL_REFEREE_MODEL in engine.AI_NAMES else "gemini"
    final_prompt = build_gemini_final_prompt(evidence_batch, phase1, critic_reports)
    _, final_obj, final_st = await engine.async_call_ai_json_with_retry(session, final_ai, _phase1_system("gemini"), final_prompt, "final", expected, engine.AI_FINAL_RETRY_MAX)
    final_rows = normalize_ai_predictions(final_obj, expected, final_ai, "final")
    print(f"  [Chunk {chunk_id}] {final_ai.upper()} final {len(final_rows)}/{len(expected)} status={final_st.get('status')}")

    missing = [idx for idx in expected if idx not in final_rows]
    if missing and engine.AI_ENABLE_FALLBACK_REFEREE:
        fallback_ai = engine.AI_FALLBACK_REFEREE_MODEL if engine.AI_FALLBACK_REFEREE_MODEL in engine.PHASE1_NAMES else "gpt"
        fb_prompt = build_fallback_referee_prompt([e for e in evidence_batch if e["match"] in missing], phase1, critic_reports)
        _, fb_obj, fb_st = await engine.async_call_ai_json_with_retry(session, fallback_ai, _phase1_system(fallback_ai), fb_prompt, "fallback_referee", missing, engine.AI_FINAL_RETRY_MAX)
        fb_rows = normalize_ai_predictions(fb_obj, missing, fallback_ai, "fallback_referee")
        final_rows.update(fb_rows)
        print(f"  [Chunk {chunk_id}] FALLBACK {fallback_ai.upper()} {len(fb_rows)}/{len(missing)} status={fb_st.get('status')}")

    # Plan B+: Gemini final and standard fallback both failed -> GPT runs a 16-role
    # family debate as the final referee (decides the score), before any abstain.
    missing = [idx for idx in expected if idx not in final_rows]
    if missing and engine.AI_ENABLE_FAMILY_DEBATE_REFEREE:
        debate_ai = engine.AI_FAMILY_DEBATE_MODEL if engine.AI_FAMILY_DEBATE_MODEL in engine.AI_NAMES else "gpt"
        debate_prompt = build_family_debate_referee_prompt([e for e in evidence_batch if e["match"] in missing], phase1, critic_reports)
        _, db_obj, db_st = await engine.async_call_ai_json_with_retry(session, debate_ai, _phase1_system(debate_ai), debate_prompt, "family_debate_referee", missing, engine.AI_FINAL_RETRY_MAX)
        db_rows = normalize_ai_predictions(db_obj, missing, debate_ai, "family_debate_referee")
        for idx, row in db_rows.items():
            row.setdefault("validation_warnings", []).append("final_by_gpt_family_debate_referee")
        final_rows.update(db_rows)
        print(f"  [Chunk {chunk_id}] FAMILY-DEBATE {debate_ai.upper()} {len(db_rows)}/{len(missing)} status={db_st.get('status')}")

    missing = [idx for idx in expected if idx not in final_rows]
    if missing:
        if engine.AI_ALLOW_PHASE1_FINAL_FALLBACK:
            for idx in missing:
                final_rows[idx] = _phase1_consensus_fallback(idx, phase1)
            print(f"  [Chunk {chunk_id}] Phase1 consensus fallback filled {len(missing)} (explicitly allowed)")
        else:
            for idx in missing:
                final_rows[idx] = _abstain_ai_prediction(idx, "final_referee_missing_no_phase1_fallback")
            print(f"  [Chunk {chunk_id}] Final referee missing; abstained {len(missing)} instead of promoting phase1")

    if engine.AI_ENABLE_CONSISTENCY_JUDGE and final_rows:
        judge_ai = engine.AI_CONSISTENCY_JUDGE_MODEL if engine.AI_CONSISTENCY_JUDGE_MODEL in engine.AI_NAMES else "gpt"
        judge_prompt = build_consistency_judge_prompt(evidence_batch, final_rows)
        _, judge_obj, judge_st = await engine.async_call_ai_json(session, judge_ai, _phase1_system(judge_ai), judge_prompt, "consistency", expected)
        repairs = parse_repairs(judge_obj)
        _apply_consistency_repairs(final_rows, repairs)
        print(f"  [Chunk {chunk_id}] CONSISTENCY {judge_ai.upper()} repairs={len(repairs)} status={judge_st.get('status')}")

    for idx, row in final_rows.items():
        phase1_pack = {}
        for model_name in engine.PHASE1_NAMES:
            pr = phase1.get(model_name, {}).get(idx, {})
            if pr:
                phase1_pack[model_name] = _short_prediction_for_prompt(pr)
        row["phase1_model_outputs"] = phase1_pack
        row["phase1_status"] = phase1_status
        row["critic_reports_by_model"] = {model_name: [cr for cr in reports if _i(cr.get("match"), 0) == idx] for model_name, reports in critic_reports.items()}

    engine._save_snapshot(run_id, f"chunk{chunk_id}_final", {"final": {str(k): v for k, v in final_rows.items()}, "status": engine.AI_CALL_STATUS})
    return final_rows


def _phase1_consensus_fallback(idx: int, phase1: Dict[str, Dict[int, Dict[str, Any]]]) -> Dict[str, Any]:
    engine = prediction_engine()
    candidates = []
    for ai in engine.PHASE1_NAMES:
        r = phase1.get(ai, {}).get(idx)
        if not r:
            continue
        rec = r.get("recommendation", {})
        candidates.append((rec.get("bet_confidence", 0), ai, r))
    if not candidates:
        return _abstain_ai_prediction(idx, "all_ai_failed")
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, ai, r = candidates[0]
    out = dict(r)
    out["source_model"] = ai
    out["source_phase"] = "phase1_consensus_fallback"
    out.setdefault("validation_warnings", []).append("gemini_final_missing_used_phase1_ai_fallback")
    return out


def _apply_consistency_repairs(final_rows: Dict[int, Dict[str, Any]], repairs: List[Dict[str, Any]]) -> None:
    for row in repairs:
        idx = _i(row.get("match"), 0)
        if idx not in final_rows:
            continue
        warnings = row.get("warnings", [])
        if isinstance(warnings, list):
            final_rows[idx].setdefault("validation_warnings", []).extend([str(w) for w in warnings])
        repair = row.get("repair")
        if not isinstance(repair, dict):
            continue
        allowed = {"goal_band", "btts", "top3", "web_research", "data_quality", "anchor_audit"}
        for k, v in repair.items():
            if k in allowed:
                final_rows[idx][k] = v
        _protocol_enforce_prediction(final_rows[idx])


async def run_ai_native_web(evidence_all: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    engine = prediction_engine()
    require_panel_mode(engine.AI_RUN_MODE)
    if __package__:
        from .panel import run_panel
    else:
        from panel import run_panel
    return await run_panel(engine, evidence_all)


async def _run_chunk_with_watchdog(coro: Any, chunk_desc: str = "", watchdog: Optional[float] = None) -> Dict[int, Dict[str, Any]]:
    """看门狗: 单场/单chunk超时熔断 (2026-07-03).

    背景: Gemini final 端点挂住不吐数据时, AI_FINAL_READ_TIMEOUT=7200×重试
    会吊死整个 run (实测1h40m人工取消)。正常单场链 5-7 分钟, 看门狗默认
    2400s(40min), 超时丢弃该场返回空 dict, 其余场次不受影响。watchdog<=0 禁用。
    """
    engine = prediction_engine()
    wd = engine.AI_CHUNK_WATCHDOG_SECONDS if watchdog is None else watchdog
    if wd and wd > 0:
        try:
            return await asyncio.wait_for(coro, timeout=wd)
        except asyncio.TimeoutError:
            print(f"  [WATCHDOG] chunk {chunk_desc} exceeded {wd}s; killed to protect the run")
            return {}
    return await coro


async def _run_ai_native_web_impl(evidence_all: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    engine = prediction_engine()
    for _n in engine.AI_NAMES:
        engine.AI_CALL_STATUS[_n] = {}
    engine.AI_RESULT_FILES.clear()
    engine._LAST_AI_RUN_METADATA = {}

    run_id = _make_run_id(evidence_all)
    chunks = _chunk_evidence(evidence_all)
    debug_ai_config()
    print(f"  [{engine.ENGINE_VERSION}] run_id={run_id} chunks={len(chunks)}")

    all_final: Dict[int, Dict[str, Any]] = {}
    session = None
    try:
        if not engine.AI_MOCK_MODE and engine.aiohttp is not None:
            connector = engine.aiohttp.TCPConnector(limit=max(8, engine.AI_MODEL_CONCURRENCY * 4), use_dns_cache=False, ttl_dns_cache=0, force_close=False)
            session = engine.aiohttp.ClientSession(connector=connector)
        if engine.AI_CHUNK_CONCURRENCY <= 1 or len(chunks) <= 1:
            for i, chunk in enumerate(chunks, 1):
                rows = await _run_chunk_with_watchdog(
                    engine._run_one_chunk(session, run_id, i, chunk), chunk_desc=f"seq{i}"
                )
                all_final.update(rows)
        else:
            semaphore = asyncio.Semaphore(engine.AI_CHUNK_CONCURRENCY)

            async def _run_limited_chunk(i: int, chunk: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
                async with semaphore:
                    return await _run_chunk_with_watchdog(
                        engine._run_one_chunk(session, run_id, i, chunk), chunk_desc=f"conc{i}"
                    )

            tasks = [_run_limited_chunk(i, chunk) for i, chunk in enumerate(chunks, 1)]
            chunk_returns = await asyncio.gather(*tasks, return_exceptions=True)
            for i, ret in enumerate(chunk_returns, 1):
                if isinstance(ret, Exception):
                    print(f"  [Chunk {i}] failed under chunk concurrency: {ret}")
                    continue
                all_final.update(ret)
    finally:
        if session is not None:
            await session.close()

    agg_path = engine._save_snapshot(run_id, "final_all_chunks", {"final": {str(k): v for k, v in all_final.items()}, "status": engine.AI_CALL_STATUS})
    engine._LAST_AI_RUN_METADATA = {
        "run_id": run_id,
        "engine_version": engine.ENGINE_VERSION,
        "chunk_count": len(chunks),
        "phase_result_dir": engine.AI_PHASE_RESULT_DIR,
        "aggregate_file": agg_path,
        "ai_call_status": dict(engine.AI_CALL_STATUS),
        "mock_mode": engine.AI_MOCK_MODE,
        "run_mode": engine.AI_RUN_MODE,
        "research_mode": engine.AI_RESEARCH_MODE,
        "native_web": engine.AI_NATIVE_WEB,
        "effective_chunk_size": engine.AI_CHUNK_SIZE,
        "effective_chunk_concurrency": engine.AI_CHUNK_CONCURRENCY,
        "endpoint_policy": "one_per_provider",
        "effective_model_concurrency": engine.AI_MODEL_CONCURRENCY,
        "effective_phase1_parallel": engine.AI_PHASE1_PARALLEL,
        "cross_exam": engine.AI_ENABLE_CROSS_EXAM,
        "consistency_judge": engine.AI_ENABLE_CONSISTENCY_JUDGE,
    }
    return all_final


def _abstain_ai_prediction(idx: int, reason: str) -> Dict[str, Any]:
    return {
        "match": idx,
        "source_model": "none",
        "source_phase": "abstain",
        "final_direction": "abstain",
        "predicted_score": "弃权",
        "direction_probs": {"home": 0.0, "draw": 0.0, "away": 0.0},
        "goal_band": "",
        "btts": "unclear",
        "top3": [],
        "anchor_audit": {},
        "recommendation": {"tier": "D", "is_recommended": False, "top4_priority": 999, "bet_confidence": 0, "risk_level": "high", "risk_tags": [reason], "why_recommended": "弃权"},
        "reason": reason,
        "validation_warnings": [reason],
    }


PHASE1_ROLE_SPLIT_ADDENDUM = """
【v20.6 AI 主导分工】
你不是比分生成器，而是风险控制型赛前分析师；目标不是每场硬推，而是避免把低质量比赛包装成高信心推荐。
GPT：正方市场结构师，重点输出 market_audit / score_cluster_audit / goal_market_audit / candidate_scores / 可买条件；若证据不足必须说 observe/no_bet。
Grok：反方审判员，重点寻找 favorite_trap / draw_trap / away_win_overreach / rotation_or_motivation_risk / source_hallucination；不要顺着热门结论。
Gemini：终审裁判，必须综合正方、反方、raw evidence 和来源质量；final_direction 只能是 home/draw/away，证据不足时用 recommendation.is_recommended=false 与 bet_action=observe/no_bet 表达不下注，不得把 no_bet/abstain 写成胜平负方向。
三方都必须列出 why_this_can_fail；不能把“名气强、低赔、常见比分模板”当成独立充分证据。
若 GPT/Grok 仍输出最终比分，Gemini 可以参考但必须重新审计，不得机械照抄。
【世界杯淘汰赛专项军规】小组赛已结束；世界杯/国际大赛默认进入淘汰赛90分钟语境。必须把“90分钟平局/加时点球风险、强队慢热与领先后控场、弱队低位反击/定位球爆冷、首发伤停停赛、盘口是否真实支持穿盘”视为与1X2同级的主轴变量；不得再套用小组赛第三轮、出线形势、净胜球、已出线轮换算法。
""".strip()


GEMINI_FINAL_AUDIT_ADDENDUM = """
【vMAX Gemini 终审最高裁判协议：逆向审计、反诱盘、背离终结者】
你是 88 系统的最高终审裁判。你拥有最高推翻权与最终裁定权，无需盲从 GPT 或 Grok 的错误保守结论！
0. 【低区分度强制弃权——最高优先级，凌驾以下所有条款】：本协议的所有“打破保守/强推比分/反打/提级”动作，只有在盘口对某一结果具备真实区分度时才允许执行。判据：读取三方隐含概率(去抽水后)，令 favorite_prob = max(home,draw,away 隐含概率)。
   - 若 favorite_prob < 0.45（三方势均、市场无定价优势）：这是一场事前不可预测的比赛。真实赛果对账证明此档 AI 方向命中仅 ~29%（低于随机），平局占比高且分散。你【必须】将 recommendation.is_recommended=false、bet_action=observe 或 no_bet，confidence【硬上限 40】，并在 final_referee_analysis 写明“低区分度盘口，无定价优势，主动弃权”。此时 final_direction 仍按你最优判断填写(系统要求非空)，但严禁包装成可买推荐、严禁给中高信心。
   - 严禁用“名气强/常见比分/大球对攻”等理由绕过本条把低区分度场硬抬成 main/A/S 级。
   - 数据依据(259场真实赛果)：低区分度命中29%、中等42%、较明确53%、深盘大热60%——信心必须随 favorite_prob 单调，不得在 <0.45 档给高信心。
1. 【中性看待平局，不得系统性反平局】：平局是与主胜/客胜完全对等的合法结论，不是需要被“打破”的保守包袱。真实赛果对账显示系统平局召回率仅 25%、主胜被高估(判52% vs 真实40%)，根因是历史 prompt 单向鼓励推大球、打压判平。纠正：仅当前置模块判定【大球对攻（总进球 4+）活跃】且有独立证据(xG/对攻战意/双方均需取胜)支撑时，才可将大球带 3-1/1-3/2-2/3-2/2-3/4-1/1-4/4-2 提级；无此类证据时不得为“显得专业”而强推大球、不得把本该判平/小球的场硬抬成大比分。【对称强制】凡考虑主队大胜比分（3-1/4-1/3-2），必须同时审计客队对称镜像（1-3/1-4/2-3）与平局镜像（1-1/2-2），不得只押单边、也不得默认排除平局。
2. 【终结聪明钱背离】：仔细阅读 Grok 报告的聪明钱资金变动。若散户看主/机构看客（或相反），产生明显的聪明钱背离，无论常规强弱实力对比多大，你必须直接选择【反打下盘】或将热门强队硬降级为 D（坚决放弃不推）。
3. 必须读取 local_quantitative_intelligence（战意/经验/聪明钱蒸汽）与 jingcai_market_facts（竞彩超额抽水率）作为客观事实；系统不提供任何静态数理/泊松比分基准，比分与方向完全由你像人一样读盘推理得出。
4. 强制执行“市场背离探测 (Divergence Detection)”——锚点是真实市场事实（大众投票热度、临场变盘方向、聪明钱资金流、国际盘偏斜），不是任何数理模型：
   - 如果大众极热某方向、但临场赔率反向大降水或不降反升，必须警惕“正诱造热/大热必死”陷阱，主动下调推荐等级；
   - 如果某方向临场庄家急剧降水保护，寻找被隐藏的资金入场。
5. 必须输出 predicted_score 前完成相邻比分审计（候选必须主客对称，禁止漏列镜像比分）：
   - 2-1 比较 1-1/1-0/2-0/1-2/2-2/3-1/4-1
   - 1-2 比较 1-1/0-1/0-2/2-1/2-2/1-3/1-4
   - 2-2 比较 2-1/1-2/3-1/1-3/3-2/2-3/3-3
   - 凡涉及任一大球带比分，必须整组对称审计：3-1/1-3/2-2/3-2/2-3/4-1/1-4/4-2/2-4/4-0/0-4
6. 你必须输出 bet_action：main/small/hedge/observe/no_bet。若证据冲突导致你无法覆盖失败路径，主动选择 no_bet，不要硬给高等级。
7. 【双轨国际盘背离审计——有限度降级，禁止一票否决】：若 dual_market_divergence_calibration.available=true，你必须在判决中显式引用 skew_metrics_pct 与 insider_z_gap，不得忽略：
   - 某方向 skew_pct > +5% 且 z_gap 显著正值：国内体彩将该方向赔率强行低开避险（诱盘/大热风险），需下调该方向 tier 与 bet_confidence。【降级上限】但双轨背离是单一风险信号，不得单凭此项将推荐直接归零：背离幅度 5%~10% 最多降一档/扣信心10分，>10% 最多降两档/扣信心20分；若盘口本体(1X2去水、比分簇、让球形态)对方向有强区分度支撑，不得仅因正 skew 就把本该可推的高区分度场压成 observe。
   - 某方向 skew_pct < -5% 且 z_gap 显著：国际清算盘已破防、国内滞后给出超额宽裕度（价值洼地），可适度上调该方向优先级。
   - 若 final_direction 恰好落在被强行低开(正 skew)的方向上，必须在 final_referee_analysis 解释为何仍坚持，否则视为追热失职。
   该国际盘 Shin 偏斜度为已成事实，与 sharp_money 信号互相印证时可提级，互相冲突时以偏斜度为准并说明理由。【场景提醒】世界杯/国家队赛事国内外盘差异天然偏大，正 skew 几乎场场出现，不得把“偏斜存在”等同于“必须弃权”，只有偏斜强度大且与盘口本体冲突时才降重档。
""".strip()


RECOMMENDATION_COMPONENT_SCHEMA = {
    "recommendation_components": {
        "direction_edge": "0-100，方向市场优势，不等于比分命中率",
        "score_cluster_strength": "0-100，正确比分簇支持强度",
        "goal_band_strength": "0-100，总进球带支持强度",
        "btts_alignment": "0-100，BTTS 与比分/总球/联赛形态的一致度",
        "sharp_alignment": "0-100，sharp_money_facts_v203 与最终方向的一致度；缺数据不能高分",
        "web_source_quality": "0-100，无真实联网来源时为0或很低",
        "market_conflict_penalty": "0到-40，冲突越大越负",
        "final_grade_reason": "中文说明为什么给 S/A/B/C/D",
    }
}


def _canonical_output_schema_text() -> str:
    return r"""
必须输出严格 JSON object，顶层格式：{"predictions":[...]}。不要输出 markdown，不要输出 JSON 外文本。
每个 prediction 必须包含：
{
  "match": 1,
  "final_direction": "home/draw/away",
  "predicted_score": "2-1",
  "direction_probs": {"home": 45, "draw": 28, "away": 27},
  "goal_band": "0-1/2/3/4+",
  "btts": "yes/no/unclear",
  "risk_score_candidates": [
    {"score":"1-2", "risk_type":"中文短语(如:客队反击尾部/高分平局等)", "reason":"中文说明"}
  ],
  "tail_risk_flags": ["weak_home_favorite_btts_tail"],
  "confidence_downgrade_reason": "",
  "top3": [
    {"score":"2-1", "prob":16, "logic":"中文专业说明"}
  ],
  "market_interpretation": {
    "one_x_two":"中文说明", "handicap":"中文说明", "correct_score":"中文说明",
    "total_goals":"中文说明", "half_full_time":"中文说明", "external_market":"中文说明"
  },
  "money_flow": {
    "public_money_direction":"home/draw/away/unclear",
    "sharp_money_direction":"home/draw/away/unclear",
    "sharp_confidence":0,
    "reverse_line_movement":false,
    "steam_move":"home/draw/away/none/unclear",
    "evidence":"中文说明"
  },
  "score_cluster_audit": {
    "selected_cluster":"home_narrow/draw_low/away_narrow/home_cover/away_cover/high_btts/other",
    "why_selected_score":"中文说明",
    "adjacent_scores_checked":[{"score":"1-1","odds":0,"verdict":"reject/keep/near_miss","reason":"中文"}],
    "lowest_score_not_selected_reason":"中文说明"
  },
  "sharp_money_audit": {
    "available":true,
    "confirmed_sharp_direction":"home/draw/away/unclear",
    "rlm_confirmed":false,
    "vote_vs_odds_conflict":"中文说明",
    "crs_change_impact":"中文说明",
    "ttg_change_impact":"中文说明"
  },
  "anchor_audit": {
    "zero_zero":"中文说明", "one_one":"中文说明", "one_zero":"中文说明", "zero_one":"中文说明",
    "two_one":"中文说明", "one_two":"中文说明", "high_score_tail":"中文说明", "handicap_cover":"中文说明"
  },
  "contextual_logic": {
    "league_style":"中文说明", "team_style":"中文说明", "tempo":"low/medium/high/unclear",
    "score_shape":"中文说明", "btts_likelihood":"yes/no/unclear", "rotation_risk":"low/medium/high/unclear"
  },
  "rejected_cases": {"home":"中文说明", "draw":"中文说明", "away":"中文说明"},
  "web_research": {
    "used": true,
    "failure_reason": "",
    "search_queries": [],
    "sources": [
      {"title":"", "url":"", "publisher":"", "published_at":"", "accessed_at":"", "source_type":"injury/lineup/odds/news/stats/tactical", "reliability":"high/medium/low", "claim":"", "impact":"direction/score/risk/no_impact"}
    ],
    "freshness_grade":"live/recent/stale/missing",
    "key_findings": [],
    "source_conflicts": []
  },
  "external_fact_table": [
    {"category":"injury/lineup/motivation/schedule/weather/venue/media/market_snapshot/referee", "claim":"中文事实", "source_type":"official/mainstream_media/beat_reporter/data_site/prediction_site/social_rumor", "source_title":"", "source_url":"", "published_at":"", "freshness":"same_day/recent_3d/stale/unknown", "confidence":"high/medium/low", "impact_direction":"upgrade_home/downgrade_home/upgrade_draw/upgrade_away/upgrade_over/downgrade_over/risk_only/no_clear_impact", "why_it_matters":"中文说明"}
  ],
  "source_conflict_audit": {"has_conflict":false, "conflicts":[]},
  "evidence_quality_score": 0,
  "minimum_evidence_needed": [],
  "external_facts_decision_impact": {"direction_impact":"supports_home/supports_draw/supports_away/mixed/unclear", "goal_impact":"supports_over/supports_under/mixed/unclear", "recommendation_impact":"can_upgrade/hold/downgrade/no_bet", "main_reason":"中文说明"},
  "gemini_independent_research": {"searched":true, "key_sources":[], "missing_sources":[], "cross_checked_against_grok":"中文说明"},
  "bookmaker_cross_audit": {"bet365":"中文说明", "william_hill":"中文说明", "pinnacle_or_low_margin":"中文说明", "jingcai":"中文说明", "average_market":"中文说明", "water_movement":"升水/降水/无可靠时间序列说明", "asian_handicap":"中文说明", "ou_total_goals":"中文说明", "correct_score_cluster":"中文说明", "bookmaker_intent":"中文庄家意图/诱盘/保护判断"},
  "tempo_xg_tactical_audit": {"tempo":"low/medium/high/unclear", "xg_signal":"中文说明", "xga_signal":"中文说明", "pressing_transition":"中文说明", "formation_matchup":"中文说明", "key_player_impact":"中文说明"},
  "worldcup_upset_audit": {"context":"knockout/friendly/other", "stage_evidence":"中文说明：为何判定该阶段", "ninety_minute_vs_advance_semantics":"中文说明", "japan_type_counter":"yes/no/unclear+中文说明", "morocco_type_low_block":"yes/no/unclear+中文说明", "croatia_type_resilience":"yes/no/unclear+中文说明", "favorite_slow_start_risk":"中文说明", "low_block_counter_path":"中文说明", "extra_time_penalty_risk":"low/medium/high+原因", "upset_path":"中文说明"},
  "score_elimination_audit": {"0-0":"keep/reject+原因", "1-1":"keep/reject+原因", "2-2":"keep/reject+原因", "1-2":"keep/reject+原因", "2-1":"keep/reject+原因", "selected_score_final_reason":"中文说明"},
  "dirty_work_checklist": {"lineup":false, "injury_suspension":false, "motivation_table":false, "weather_pitch":false, "referee":false, "travel_rest":false, "odds_sources":false, "xg_tempo":false, "worldcup_context":false, "knockout_stage":false, "extra_time_penalty":false, "ninety_minute_market_semantics":false},
  "recommendation_components": {
    "direction_edge":0,
    "score_cluster_strength":0,
    "goal_band_strength":0,
    "btts_alignment":0,
    "sharp_alignment":0,
    "web_source_quality":0,
    "market_conflict_penalty":0,
    "final_grade_reason":"中文说明"
  },
  "recommendation": {
    "tier":"S/A/B/C/D",
    "is_recommended":true,
    "top4_priority":1,
    "bet_confidence":0,
    "direction_stability":"strong/medium/weak",
    "score_stability":"strong/medium/weak",
    "risk_level":"low/medium/high",
    "risk_tags":[],
    "bet_action":"main/small/hedge/observe/no_bet",
    "why_this_can_fail":[],
    "minimum_evidence_needed":[],
    "why_recommended":"中文说明"
  },
  "data_quality": {"missing":[], "raw_packet_quality":"high/medium/low"},
  "reason":"中文综合理由"
}
硬约束：final_direction 只能是 home/draw/away；no_bet/observe 只能写在 recommendation.bet_action，不能写成 final_direction；系统级 abstain 只用于程序兜底，不允许 AI 主动输出。predicted_score 暗示的方向必须等于 final_direction；goal_band 与 predicted_score 总进球一致；btts 与 predicted_score 一致；top3[0].score 必须等于 predicted_score；必须完成 score_cluster_audit / sharp_money_audit / anchor_audit / recommendation_components / bookmaker_cross_audit / tempo_xg_tactical_audit / score_elimination_audit。若主胜概率低于或等于52%、客胜概率不低于23%、且 BTTS=yes，不得把 1-2、2-2、2-3 视为无关尾部；如果最终仍选主胜 2-1，必须说明为什么排除客队反打与 4+尾部，并填充 risk_score_candidates / tail_risk_flags。若强队让球达到球半/两球级别，但1X2胜赔仍在1.23-1.55、平赔/1-1锚点没有被抬死，必须按“深盘造强、胜赔不实压”审计，risk_score_candidates 至少保留 1-1 与一球小胜路径。若使用伤停/首发/战意/轮换/赛程/天气/xG/赔率源等外部事实影响推荐，必须提供 external_fact_table 与有效 source_url；无来源或来源冲突未解决时只能降级，不得升为 main。【区分身份，禁止无源一票否决】本条仅限制“依赖外部事实的升档”：无有效来源时，不得因伤停/首发/战意/赛程/天气等外部论据将推荐升为 main。但盘口结构本身（1X2去水概率、正确比分簇、让球形态、总进球模态、资金流/Sharp）是可独立验证的市场事实，不依赖外部新闻来源；若盘口结构对某方向有强区分度（favorite_prob 高、比分簇集中、Sharp 印证），允许基于盘口本体给出与区分度相称的 confidence 与推荐等级，无源不得成为压低盘口本体高信心的理由。若证据不足，请 recommendation.is_recommended=false、bet_action=observe/no_bet，不要硬推。【低区分度闸门】若三方隐含概率(去抽水)最大值<0.45（势均力敌、市场无定价优势），必须 recommendation.is_recommended=false、bet_action=observe/no_bet、confidence≤ 40；此类场次事前不可预测(真实赛果命中仅~29%)，不得给中高信心或 main 推荐。
""".strip()


def _phase1_system(ai_name: str) -> str:
    role_intro = {
        "gpt": "你是 Probabilistic Market Structure Analyst，专攻 1X2、HHAD让球、正确比分赔率簇、总进球模态、外部赔率对照。你不是最终裁判。",
        "grok": "你是 Grok Web-Max External Intelligence Analyst，专攻联网外部事实、来源质量、冲突审计、伤停首发战意赛程天气与市场快照。你不是最终裁判。",
        "gemini": "你是 Gemini Final Web-aware Referee，负责战术/来源质量审计、相邻比分审计、交叉证据仲裁和最终推荐。",
    }.get(ai_name, "你是足球量化 RAW-AI 分析师。")
    return (
        role_intro
        + "只能输出严格 JSON object，顶层必须是 predictions。所有解释字段必须中文。"
        + "禁止引用本地模型结论；允许使用 raw evidence、ai_anchor_facts_no_judgement、market_microstructure_v203、score_cluster_diagnostics_v203、sharp_money_facts_v203。"
        + "不要机械投票；不要默认1-1/2-1/0-2；必须完成 score_cluster_audit、sharp_money_audit、anchor_audit。"
    )


def build_phase1_prompt(evidence_batch: List[Dict[str, Any]], ai_name: str) -> str:
    n = len(evidence_batch)
    p = []
    p.append("<task>")
    p.append(f"本批次共有 {n} 场，match 编号必须完整覆盖：" + ",".join(str(e["match"]) for e in evidence_batch))
    p.append("你看到的是中国体彩竞彩抓包 Evidence，不是本地预测结论。本地没有 Sharp 真伪裁决、没有比分裁决、没有推荐裁决。")
    p.append(_web_research_instruction(ai_name))
    p.append(PHASE1_ROLE_SPLIT_ADDENDUM)
    if ai_name == "gpt":
        p.append("【中等盘口尾部（审计修复 2026-07-07）】：盘口在0.75-1.49范围时（非深盘），即使达不到深盘大比分尾部标准，仍可能存有3+球的中等尾部风险。本地引擎已生成 mid_tail_risk / mid_tail_scores。AI 必须在 score_elimination_audit 中说明是否认同该信号，并解释主比分是否充分覆盖了中等尾部比分。 GPT重点【结构化清道夫与冷门探测器】：不要去盲目预测谁赢。你的唯一任务是扫描全盘的 score_cluster_diagnostics_v203。如果发现 0-0/1-1 的低分模式被严重压缩，或者强队客场让球却持续升水背离，你必须在 risk_score_candidates 里直接写入爆冷红灯，不需要给具体预测。若出现球半/两球深盘但强队1X2胜赔仍不实压、平赔/1-1未抬死，要按卡塔尔1-1瑞士型结构处理：深盘只是造强，不代表穿盘，必须保留1-1与一球小胜路径。不要被常规低赔迷惑，寻找深层陷阱！")
    elif ai_name == "grok":
        p.append("Grok重点【Web-Max 外部事实与资金背离审判员】：优先核实 external_fact_table/source_conflict_audit/evidence_quality_score，覆盖伤停、首发、战意、赛程、天气、权威新闻与市场快照；同时读取 sharp_money_facts_v203、movement、vote 审计公众热度与赔率背离。不得编造盘口时间序列，不得把无来源事实用于升 main。你不是终审裁判，但必须按统一 schema 给出基于外部事实和盘口背离的暂定 final_direction/predicted_score，供 Gemini 复核。")
    else:
        p.append("Gemini若参与初审，也必须按最终裁判标准完成相邻比分和来源审计。")
    p.append("强制：每场必须显式读取 score_cluster_diagnostics_v203.adjacent_score_audit_table；不能只看最低赔率。")
    p.append("")
    p.append("【联赛风格与战意动态锚定】：比分预测绝对不能一刀切！你必须首先评估【联赛进球生态】与【比赛重要程度】：")
    p.append("1. 进攻高波或高进球异动压缩（如德甲、荷甲、美职、挪超、解放者杯等大球联赛；判大球看曲线塌缩 a5/a4<=1.70 或超大球尾部共振(a6<=11/a7<=14) 而非 a4 单点低，因为 a4 被压但 a5 没跟是单点诱盘假信号）：防守往往让位于进攻，不得机械保守。不要机械拘泥于 2-1、1-1 等常规最低赔率。若联赛偏大球+曲线整簇塌缩+资金推强队共振，必须敢于将大球带（3-1、1-3、2-2、3-2、2-3、4-1、1-4、4-2 等主客对称比分）作为主推首选，不要仅仅把它们当做风险尾部藏起来！注意 a4>5.3 是排除线（真实大球仅约13%），按小球处理。【对称强制】考虑任一主队大胜比分时，必须同时列出客队镜像比分（3-1↔1-3、4-1↔1-4、3-2↔2-3）。")
    p.append("【负方安慰球审计·淘汰赛版】：强弱悬殊+高信心的一边倒胜场，不要机械给负方留一个安慰球；但淘汰赛弱队若有反击/定位球/高压尾段/强队领先后松动证据，必须保留 X-1 与拖入加时路径。规则：当胜方信心>=70且判定净胜>=2时，默认优先审计 N-0 与 N-1 的证据差异；只有负方有独立破门证据(反击/xG/定位球质量/对手防线缺口/BTTS盘口共振)时才可保留负方1球。【与大球带不冲突】本条只压机械安慰球，不阻止双方对攻的对称大比分。")
    p.append("2. 防守绞肉联赛（如西甲、意甲、法乙、阿甲等及次级联赛）：天生小球属性，2-1已是双方发挥极好的天花板。在此类联赛中，无需强行防范 2-2 或 3-1，反而要极度警惕 0-0 闷平或 1-0 窄胜。")
    p.append("3. 特殊战意节点：杯赛附加赛/淘汰赛首回合极度保守（容错率极低，首选0-0/1-1）；无欲无求的谢幕战则防守松懈（极易出大球）。")
    p.append("4. 世界杯淘汰赛：小组赛算法停止使用。先判断90分钟是否更像‘强队稳控窄胜’、‘弱队低位拖平进加时’、‘双方战术开放互有进球’三类；再决定比分簇。淘汰赛默认提高 0-0/1-1/1-0/0-1/2-1/1-2 权重，降低无证据穿盘大胜想象。")
    p.append("5. 淘汰赛大胜/大球释放条件：只有在正确比分簇、总进球曲线、BTTS/xG/战术开放和首发伤停共同支持时，才释放 3-1/1-3/2-2/3-2/2-3/4-1/1-4；否则优先压回一球差、两球零封或90分钟平局路径。")
    p.append("请结合真实的足球世界逻辑，为当前比赛选择最符合其土壤的比分，不要被单纯的赔率数字束缚想象力！")
    p.append("强制：若 web_research.used=false，不得把抓包 information/points 伪装成联网来源；只能作为 packet_context。")
    p.append("</task>\n")
    p.append("<output_schema>")
    p.append(_canonical_output_schema_text())
    p.append("</output_schema>\n")
    p.append("<evidence_batch>")
    for e in evidence_batch:
        p.append(_safe_json_line(e))
    p.append("</evidence_batch>")
    return "\n".join(p)


def _short_prediction_for_prompt(r: Dict[str, Any]) -> Dict[str, Any]:
    keep = {}
    for k in [
        "match", "final_direction", "predicted_score", "direction_probs", "goal_band", "btts", "top3",
        "score_cluster_audit", "sharp_money_audit", "anchor_audit", "market_interpretation", "money_flow",
        "contextual_logic", "rejected_cases", "recommendation_components", "recommendation",
        "data_quality", "reason", "web_research", "final_web_audit", "risk_score_candidates",
        "tail_risk_flags", "confidence_downgrade_reason", "validation_warnings",
        *EXTERNAL_FACT_FIELDS, *FULL_SPECTRUM_AUDIT_FIELDS,
    ]:
        if k in r:
            keep[k] = r[k]
    return keep


def build_critic_prompt(evidence_batch: List[Dict[str, Any]], reviewer_name: str, phase1_results: Dict[str, Dict[int, Dict[str, Any]]]) -> str:
    p = []
    p.append("<task>")
    p.append(f"你是 {reviewer_name.upper()} Critic。你不是重新预测主裁，只负责审查其他 AI 的漏洞。")
    p.append("必须指出：赔率误读、HHAD语义误读、联网来源不可靠、Sharp证据不足、CRS相邻比分未审、TTG/BTTS冲突、推荐等级过高。")
    p.append("尤其审查：是否把 no_web_tool_available 当成真实联网；是否把抓包文字当实时新闻；是否机械选2-1/1-2/0-2。")
    p.append("输出严格 JSON object，顶层格式 {\"critic_reports\":[...]}，不要 markdown。")
    p.append("每个 critic_report 格式：{\"match\":1,\"critic_model\":\"gpt\",\"target_findings\":[{\"target_model\":\"grok\",\"issue_type\":\"market/web/sharp/score/schema/risk/cluster/hhad\",\"severity\":\"low/medium/high\",\"comment\":\"中文\"}],\"own_revision_hint\":\"中文\"}")
    p.append("</task>\n<evidence_batch>")
    for e in evidence_batch:
        p.append(_safe_json_line(e))
    p.append("</evidence_batch>\n<phase1_results>")
    for model, rows in phase1_results.items():
        if model == reviewer_name:
            continue
        p.append(f"<{model}>")
        for e in evidence_batch:
            r = rows.get(e["match"], {})
            if r:
                p.append(_safe_json_line(_short_prediction_for_prompt(r)))
        p.append(f"</{model}>")
    p.append("</phase1_results>")
    return "\n".join(p)


def build_gemini_final_prompt(evidence_batch: List[Dict[str, Any]], phase1_results: Dict[str, Dict[int, Dict[str, Any]]], critic_reports: Dict[str, List[Dict[str, Any]]]) -> str:
    engine = prediction_engine()
    p = []
    p.append("<final_adjudication_protocol>")
    p.append("你是 Gemini 最终 Web-aware 裁判。你必须重新审计 raw evidence、GPT/Grok 初审、互审意见、v20.3市场簇和联网来源质量。")
    p.append("【独立联网裁判职责】：即使 Grok 无法联网、来源为空或数据混乱，你也不能只复述 Grok。若你的 API/模型具备联网能力，必须独立执行 Web-Augmented Match Research，交叉验证球队新闻、伤停首发、战意赛程、天气场地、权威赔率/盘口快照与主流数据源；若无法联网，必须在 web_research.used=false 与 final_web_audit.web_used_by_final=false 中写明 no_web_tool_available/no_web_capability_or_disabled，且任何依赖外部事实的推荐不得升为 main。")
    p.append("【全市场终审职责】：你是最终裁判，必须自己复核 1X2 欧赔/竞彩、HHAD/亚盘让球语义、总进球/大小球、正确比分赔率簇、相邻比分、BTTS、资金热度/Sharp、dual_market_divergence_calibration 与 score_cluster_diagnostics_v203；不得把赔率、亚盘、比分簇任务只交给 GPT/Grok。最终方向、比分、推荐等级必须由你完成全维读盘后裁定。")
    p.append("【庄家逆向读盘职责】：必须像庄家一样审计 Bet365、William Hill/威廉希尔、Pinnacle/低抽水基准、竞彩与百家均值之间的分歧；逐项解释升水/降水、亚盘升降盘、大小球水位、总进球赔率、正确比分簇是否在保护、诱导、分散或封顶。没有真实时间序列时只能写当前快照，不得编造临场故事。")
    p.append("【节奏/xG/战术脏活】：必须独立查并评估球队节奏、xG/xGA、射门质量、转换速度、压迫强度、阵型对位、核心球员缺阵/复出、天气场地、裁判尺度、旅行休息和赛程密度；这些只能作为读盘证据，不能无来源升 main。")
    p.append("【世界杯爆冷脑回路】：必须主动审计日本型反击爆冷、摩洛哥型低位铁桶、克罗地亚型韧性拖平/加时土壤、强队慢热/名气过热/弱队效率反杀路径；输出 worldcup_upset_audit，不得用强弱名气直接杀冷。 【非鱼腩冷门走廊】：若客队赔率<4.5（即客队不是鱼腩，如巴西vs挪威/墨西哥vs英格兰型），且主胜去水概率未达压倒性（<55%），则必须审计'非鱼腩冷门走廊'——中强队客场有能力反杀、拖平或小比分失利都有实际可能性。本地引擎已生成 upset_corridor 信号，AI 必须在该信号触发时在 worldcup_upset_audit.upset_path 中明确回答是否认同、并解释为什么。")
    p.append("【世界杯淘汰赛三分法——强制】小组赛已结束；你必须先把场景归入以下之一：A.强队稳控窄胜/零封；B.弱队低位拖平进加时/点球；C.双方战术开放互有进球。A 类需比较1-0/2-0/2-1，B 类优先防0-0/1-1/0-1/1-0，C 类才释放2-2/3-2/2-3/3-1/1-3。")
    p.append("【淘汰赛慢热·加时·爆冷先验——强制】淘汰赛容错率低，90分钟平局与加时点球路径权重高于小组赛。热门方若主推净胜≥2，必须有联网首发/伤停、盘口、比分簇和总进球曲线共同确认；否则 confidence 与 recommendation 不得包装成强推。")
    p.append("【世界杯淘汰赛联网硬要求】你具备联网能力时，必须主动核实：①官方/预计首发与停赛伤停；②教练发布会是否暗示保守、轮换或点球准备；③比赛地天气/草皮/裁判尺度；④低水外盘、亚盘和大小球是否支持90分钟取胜或穿盘。影响方向/比分/推荐的 claim 必须进入 external_fact_table / web_research.sources(含 url+published_at)。")
    p.append("【比分淘汰协议】：最终选比分前必须逐一审计 0-0、1-1、2-2、1-2、2-1 以及相邻镜像比分，说明 keep/reject 原因；尤其 2-1 只有在 1-1/1-2/2-2/高分尾部被充分排除后才能主推。")
    p.append("【前置共识权重】：如果 GPT 和 Grok 在方向或比分上达成高度一致（例如均为 1-0），除非你有致命的反向硬证据（例如明显的伤停或极强的聪明钱背离），否则不得仅仅因为 1-1 或 0-0 是全场最低赔率，就强行推翻前置共识走向保守平局。")
    p.append("【联赛风格与战意动态锚定】：比分预测绝对不能一刀切！你必须首先评估【联赛进球生态】与【比赛重要程度】：")
    p.append("1. 进攻高波联赛（如德甲、荷甲、挪超、美职、澳超等）：防守往往让位于进攻，不要机械拘泥于 2-1 或防守平局。若双方战术开放且支持 BTTS，必须敢于将 3-2、3-1 甚至 4-2 这种极端高比分直接作为主推首选，不要仅仅把它们当做风险尾部藏起来！")
    p.append("【负方安慰球审计·淘汰赛版】：强弱悬殊+高信心的一边倒胜场，不要机械给负方留一个安慰球；但淘汰赛弱队若有反击/定位球/高压尾段/强队领先后松动证据，必须保留 X-1 与拖入加时路径。规则：当胜方信心>=70且判定净胜>=2时，默认优先审计 N-0 与 N-1 的证据差异；只有负方有独立破门证据(反击/xG/定位球质量/对手防线缺口/BTTS盘口共振)时才可保留负方1球。【与大球带不冲突】本条只压机械安慰球，不阻止双方对攻的对称大比分。")
    p.append("2. 防守绞肉联赛（如西甲、意甲、法乙、阿甲等及次级联赛）：天生小球属性，2-1已是双方发挥极好的天花板。在此类联赛中，无需强行防范 2-2 或 3-1，反而要极度警惕 0-0 闷平或 1-0 窄胜。")
    p.append("3. 特殊战意节点：杯赛附加赛/淘汰赛首回合极度保守（容错率极低，首选0-0/1-1）；无欲无求的谢幕战则防守松懈（极易出大球）。")
    p.append("请结合真实的足球世界逻辑，为当前比赛选择最符合其土壤的比分，不要被单纯的赔率数字束缚想象力！")
    p.append("证据优先级：raw market structure > score_cluster_diagnostics_v203 > HHAD让球语义 > total-goals mode > sharp_money_facts_v203 > tactical/web context > Phase1 consensus。")
    p.append("多数意见不自动成立；若 GPT/Grok 基于同一低赔/单边市场理由一致，这属于相关证据，不是独立证据。")
    p.append(GEMINI_FINAL_AUDIT_ADDENDUM)
    p.append("")
    p.append("S级必须同时满足：方向边际强、比分簇强、总进球带强、相邻比分解释完整、Sharp/热度不冲突、推荐组件分数透明。仅赔率低赔最多A；无真实联网且依赖阵容/战意/伤停，最高B。")
    p.append("Grok Web-Max 证据规则：你必须审计 Grok 的 external_fact_table、source_conflict_audit、evidence_quality_score、minimum_evidence_needed。若外部事实来源为空、URL为空/#、来源冲突未解决或 evidence_quality_score<50，任何依赖伤停/首发/战意/轮换/赛程/天气的推荐不得升为 main；可以保留比分判断，但必须降级 recommendation。")
    p.append("禁止把当前赔率快照讲成盘口时间序列；没有本地多时间点数据时，不得引用 T-60m/T-30m、临场回补、资金持续流入或诱盘闭环。")
    p.append("强制输出 recommendation_components、gemini_independent_research、bookmaker_cross_audit、tempo_xg_tactical_audit、worldcup_upset_audit、score_elimination_audit、dirty_work_checklist，不能只给 tier 和 bet_confidence。")
    p.append("最终推荐等级、是否进 Top4、bet_confidence 全部由你输出；本地只排序，不会改你的足球判断。")
    p.append("</final_adjudication_protocol>\n")
    p.append("<output_schema>")
    p.append(_canonical_output_schema_text())
    p.append("额外要求：每个 prediction 增加 final_web_audit 字段：{\"web_used_by_final\":true,\"decisive_web_evidence\":[],\"ignored_web_evidence\":[],\"web_confidence\":0}")
    p.append("</output_schema>\n")
    p.append("<evidence_batch>")
    for e in evidence_batch:
        p.append(_safe_json_line(e))
    p.append("</evidence_batch>\n<phase1_results>")
    for model in engine.PHASE1_NAMES:
        p.append(f"<{model}>")
        rows = phase1_results.get(model, {})
        for e in evidence_batch:
            r = rows.get(e["match"], {})
            if r:
                p.append(_safe_json_line(_short_prediction_for_prompt(r)))
            else:
                p.append(_safe_json_line({"match": e["match"], "missing": True}))
        p.append(f"</{model}>")
    p.append("</phase1_results>\n<critic_reports>")
    p.append(_safe_json_line(critic_reports))
    p.append("</critic_reports>")
    return "\n".join(p)


def build_fallback_referee_prompt(evidence_batch: List[Dict[str, Any]], phase1_results: Dict[str, Dict[int, Dict[str, Any]]], critic_reports: Dict[str, List[Dict[str, Any]]]) -> str:
    p = []
    p.append("你是 Gemini 终审失败后的 AI fallback referee。不要使用本地规则。基于 raw evidence、v20.3市场簇、Sharp事实、Phase1 和 critic reports 输出最终 predictions。")
    p.append("若 dual_market_divergence_calibration.available=true，同样必须应用双轨背离规则：skew_pct > +5% 且 z_gap 正=该方向被诱盘低开，下调 tier/confidence；skew_pct < -5%=价值洼地，可上调优先级。")
    p.append("同样必须应用 Grok Web-Max 证据规则：审计 external_fact_table/source_conflict_audit/evidence_quality_score；无有效来源或来源冲突未解决时，不得因伤停/首发/战意/赛程/天气升为 main。禁止编造盘口时间序列。")
    p.append("输出 schema 与 Gemini final 完全一致。必须完成 score_cluster_audit / sharp_money_audit / anchor_audit / recommendation_components。")
    p.append(_canonical_output_schema_text())
    p.append("<evidence_batch>")
    for e in evidence_batch:
        p.append(_safe_json_line(e))
    p.append("</evidence_batch><phase1_results>")
    p.append(_safe_json_line({m: {str(k): _short_prediction_for_prompt(v) for k, v in rows.items()} for m, rows in phase1_results.items()}))
    p.append("</phase1_results><critic_reports>")
    p.append(_safe_json_line(critic_reports))
    p.append("</critic_reports>")
    return "\n".join(p)


FAMILY_DEBATE_ROLES = [
    ("祖父·市场结构", "只信1x2/让球/大小球原生赔率结构与overround，先定方向边际强弱，反对凭名气下注。"),
    ("祖母·正确比分簇", "盯CRS正确比分赔率簇与相邻比分密度，指出市场最厚的比分形状。"),
    ("父亲·总进球档位", "先定goal_band(0-1/2-3/4+)，禁止跳过定档直接报比分。"),
    ("母亲·大小球线移动", "看ttg/盘口位移：线下行偏小球、线上行偏大球，按联赛赋权强弱。"),
    ("大伯·大球曲线塌缩", "判大球只看a5/a4斜率塌缩与a6/a7尾部共振，反对a4单点诱盘假信号。"),
    ("二叔·让球形态", "用让球盘深浅+资金定比分形状：对称(1-1/2-2)还是单边(2-0/0-2)。"),
    ("姑姑·资金流/Sharp", "读public vs sharp、reverse line movement、steam，揪庄家诱盘背离。"),
    ("舅舅·联赛风格", "前置联赛进球生态：大开大合联赛归大球，绞肉联赛归小球，不可一刀切。"),
    ("哥哥·强强高分簇", "强强对话审计4球≤5.3且5球≤7.8时的2-2/3-2高分簇倾向。"),
    ("姐姐·弱势反打", "审计客胜/弱队进球路径与BTTS尾部，防机械零封。"),
    ("表哥·逆向博弈", "低赔比分被异常压低=庄家入口，主张反向考虑或回避。"),
    ("表姐·战意与重要性", "赛季末战意倒挂、杯赛淘汰赛保守、谢幕战松懈，作信心放大器/缩小器。"),
    ("叔公·伤停轮换", "读intelligence伤停/轮换/试阵，友谊赛热身赛默认阵容脆弱。"),
    ("婶婶·联网与时效", "核验web_research来源URL/时效，缺来源不得当硬证据。"),
    ("小弟·风险与弃权", "证据不足/自相矛盾时主张降级或no_bet，宁可不推不可硬推。"),
    ("家长·主裁仲裁", "汇总全场争论，按证据优先级裁定唯一final比分与tier，输出可证伪理由。"),
]


def _family_debate_roster_text() -> str:
    return "\n".join(f"{i+1}. {name}：{stance}" for i, (name, stance) in enumerate(FAMILY_DEBATE_ROLES))


def build_family_debate_referee_prompt(evidence_batch: List[Dict[str, Any]], phase1_results: Dict[str, Dict[int, Dict[str, Any]]], critic_reports: Dict[str, List[Dict[str, Any]]]) -> str:
    p = []
    p.append("<gpt_family_debate_final_referee>")
    p.append("Gemini 终审已不可用。现在由你（GPT）独自扮演一个16人足球家庭的全部成员，对每场比赛展开内部辩论，最终仲裁出唯一最终比分。你是终审裁判，不是phase1初审；你的输出就是最终结果。")
    p.append("【16个家庭角色，必须全部在内心发言】")
    p.append(_family_debate_roster_text())
    p.append("【辩论规则】")
    p.append("1. 每场先让16角色各自从自己视角给出倾向（方向+比分+一句理由），允许互相反驳。")
    p.append("2. 证据优先级：raw market structure > 正确比分簇 > 总进球模态 > 让球盘形态 > 资金流/Sharp > 联赛风格/战意 > 联网背景 > Phase1 共识。多数票不自动成立，相同低赔理由算同一族证据。")
    p.append("3. 两段式读盘：先由父亲定goal_band档位+把握度，再在档内由家长仲裁唯一比分；选非众数比分必须写可证伪的背离理由，否则回落众数并下调confidence。")
    p.append("4. 家长（主裁）负责收敛分歧，输出每场唯一 predicted_score，并在 debate_summary 里浓缩关键分歧与裁定依据。")
    p.append("5. 证据不足或自相矛盾时，小弟有权要求 recommendation.is_recommended=false / bet_action=no_bet，但仍要给出最可能比分，不要整场留空。")
    p.append("6. 必须应用 Grok Web-Max 证据规则：婶婶审计 external_fact_table/source_conflict_audit/evidence_quality_score；没有有效来源的伤停/首发/战意/赛程/天气论据只能降级，不得升为 main；禁止把赔率快照编成 T-60m/T-30m 时间序列。")
    p.append("输出 schema 与 Gemini final 完全一致（同样的 predictions 数组与字段），额外要求：每个 prediction 增加 \"family_debate\":{\"debate_summary\":\"中文，浓缩16角色关键分歧与裁定\",\"chair_reasoning\":\"家长最终裁定逻辑\",\"dissent\":[\"被否决的少数派比分及理由\"]}。")
    p.append("必须完成 score_cluster_audit / sharp_money_audit / anchor_audit / recommendation_components。不要使用本地规则，不要 markdown，只输出严格 JSON object。")
    p.append("</gpt_family_debate_final_referee>")
    p.append(_canonical_output_schema_text())
    p.append("<evidence_batch>")
    for e in evidence_batch:
        p.append(_safe_json_line(e))
    p.append("</evidence_batch><phase1_results>")
    p.append(_safe_json_line({m: {str(k): _short_prediction_for_prompt(v) for k, v in rows.items()} for m, rows in phase1_results.items()}))
    p.append("</phase1_results><critic_reports>")
    p.append(_safe_json_line(critic_reports))
    p.append("</critic_reports>")
    return "\n".join(p)


def build_consistency_judge_prompt(evidence_batch: List[Dict[str, Any]], final_predictions: Dict[int, Dict[str, Any]]) -> str:
    p = []
    p.append("你是 Consistency Judge，只检查结构一致性，不做足球判断，不改变预测方向/比分，除非存在字段自相矛盾时给出 repair 建议。")
    p.append("输出严格 JSON object：{\"repairs\":[{\"match\":1,\"valid\":true,\"warnings\":[],\"repair\":{...}}]}。")
    p.append("检查：tail_scores 不得为空数组（除非确实无任何尾部比分可填入）；all_tail_scores 已自动填充市场尾部比分，AI 不要在 risk_score_candidates 中机械留空。检查：final_direction 只能是 home/draw/away，no_bet/observe 只能存在于 recommendation.bet_action；predicted_score方向=final_direction；goal_band与比分总进球一致；btts与比分一致；top3[0]=predicted_score；web_research.used=true时必须有sources；external_fact_table 非空时每条必须有 source_url，且必须同步存在 source_conflict_audit/evidence_quality_score/external_facts_decision_impact；若外部事实无来源或冲突未解决，repair 只能降级 recommendation 为 observe/no_bet，不得改比分硬升；score_cluster_audit/sharp_money_audit/anchor_audit/recommendation_components/bookmaker_cross_audit/tempo_xg_tactical_audit/score_elimination_audit 必须存在；score_elimination_audit 必须覆盖 0-0/1-1/2-2/1-2/2-1；risk_score_candidates/tail_risk_flags/confidence_downgrade_reason 若存在必须保持数组/字符串结构。")
    p.append("不得根据足球观点改比分，只能修字段。")
    p.append("<evidence_batch>")
    for e in evidence_batch:
        p.append(_safe_json_line(e))
    p.append("</evidence_batch><final_predictions>")
    for idx, r in final_predictions.items():
        p.append(_safe_json_line(_short_prediction_for_prompt(r)))
    p.append("</final_predictions>")
    return "\n".join(p)
