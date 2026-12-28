#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
import sys
import subprocess
import traceback
import asyncio
import time
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

# ============================================================
# 自动安装依赖
# ============================================================

REQUIRED_PACKAGES = [
    "aiohttp>=3.14.4",
    "Requests>=2.32.0",
    "numpy>=1.26.0",
    "pandas>=2.2.0",

]


def env_bool(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return str(v).strip().lower() in ("1", "true", "yes", "y", "on")


def env_int(name: str, default: int = 0) -> int:
    try:
        return int(float(str(os.environ.get(name, default)).strip()))
    except Exception:
        return default


def _json_safe(value):
    """Convert non-standard JSON values (NaN/Inf) to browser-parseable JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def write_json_atomic(path: str, payload: dict):
    """Write valid JSON atomically: temp file -> validate -> os.replace."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    safe_payload = _json_safe(payload)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(safe_payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    with open(tmp_path, "r", encoding="utf-8") as f:
        json.load(f)
    os.replace(tmp_path, path)


def write_run_diagnostics(data_dir: str, metadata: dict):
    write_json_atomic(os.path.join(data_dir, 'ai_phase_results', 'last_run.json'), metadata)
    failures = metadata.get('failure_summary', {})
    for kind, count in sorted(failures.items()):
        print(f'  [AI FAILURE] {kind}: {count}')
    summary_path = os.environ.get('GITHUB_STEP_SUMMARY')
    if not summary_path:
        return
    lines = ['## Football AI 运行诊断', '',
             f"有效终审：{metadata.get('successful_matches', 0)} / {metadata.get('total_matches', 0)}；"
             f"实际请求：{metadata.get('request_count', 0)}；缓存：{metadata.get('cache_hits', 0)}。", '',
             '| 状态 | 次数 |', '| --- | ---: |']
    lines.extend(f'| {kind} | {count} |' for kind, count in sorted(failures.items()))
    if any(kind in failures for kind in ('tls_handshake_error', 'tls_certificate_error')):
        lines += ['', 'TLS 连接在模型推理前失败；已停止本轮对相同接口地址的后续请求。证书验证保持启用，原接口与模型保持不变。']
    if 'output_truncated' in failures:
        lines += ['', '接口报告输出达到长度上限，已舍弃未完成的回答。']
    if any(kind.startswith('stream_') for kind in failures):
        lines += ['', '流式响应未正常结束、格式无效或服务端返回错误；详见状态分类。']
    if metadata.get('run_status') == 'failed':
        lines += ['', '本轮没有有效终审，保留上一份线上数据。完整记录见 prediction artifact 中的 ai_phase_results/last_run.json。']
    with open(summary_path, 'a', encoding='utf-8') as handle:
        handle.write('\n'.join(lines) + '\n')


def publish_prediction_outputs(data_dir: str, target_date: str, session: str, payload: dict, now_time: datetime) -> dict:
    """Publish live JSON plus immutable audit snapshots."""
    repo_dir = os.path.dirname(data_dir)
    target_path = os.path.join(data_dir, "predictions.json")
    history_path = os.path.join(data_dir, f"history_{target_date}_today_{session}.json")
    snapshot_base = os.path.join(
        data_dir,
        "snapshots",
        f"{target_date}_today_{session}_{now_time.strftime('%Y%m%d_%H%M%S')}.json",
    )
    snapshot_path = snapshot_base
    suffix = 2
    while os.path.exists(snapshot_path):
        snapshot_path = snapshot_base[:-5] + f"_{suffix}.json"
        suffix += 1

    try:
        from .prematch_guard import enforce_publication_gate
    except ImportError:
        from prematch_guard import enforce_publication_gate
    if now_time.tzinfo is None:
        raise ValueError("Publication requires timezone-aware time")
    rows = payload.get("matches", {}).get("today", [])
    for row in rows:
        enforce_publication_gate(row, now_time)
    from scripts.score_watch import audit_round
    audit = audit_round(rows)
    from scripts.gates import finalize_gate_trace
    from scripts.display_policy import apply_display_policy
    for row in rows:
        apply_display_policy(finalize_gate_trace(row['prediction']))
    if audit:
        payload.setdefault('runtime', {})['score_distribution'] = audit
    # Top4 is serialized separately upstream. Use the final gated match by identity.
    try:
        from .fixture_identity import fixture_key
    except ImportError:
        from fixture_identity import fixture_key
    eligible = {fixture_key(row): row for row in rows if
                row['prediction']['prematch_status'] == 'eligible' and
                row['prediction'].get('recommend_gate_pass') and fixture_key(row)}
    selected = []
    for candidate in payload.get("top4", []):
        current = eligible.pop(fixture_key(candidate), None)
        if current is not None:
            selected.append({**candidate, **current})
    payload["top4"] = selected
    # Analysts receive the common review in memory, never duplicate it in each lock.
    for item in [*rows, *selected]:
        item.pop('adaptive_history', None)
        item.pop('known_form', None)  # publish only the checked, non-overlapping fragments on prediction
        common = item.pop('forward_score_review', None)
        if common:
            if payload.setdefault('forward_score_review', common) != common:
                raise ValueError('conflicting forward reviews')
    payload["published_at"] = now_time.isoformat()
    payload["target_date"] = target_date
    runtime = payload.setdefault("runtime", {})
    runtime["history_path"] = os.path.relpath(history_path, repo_dir).replace(os.sep, "/")
    runtime["snapshot_path"] = os.path.relpath(snapshot_path, repo_dir).replace(os.sep, "/")

    write_json_atomic(target_path, payload)
    write_json_atomic(history_path, payload)
    write_json_atomic(snapshot_path, payload)
    if rows:
        from pathlib import Path
        project_root = str(Path(__file__).resolve().parents[1])
        if project_root not in sys.path:
            sys.path.insert(0, project_root)
        from forward_ledger.ledger import create_ledger_from_prediction
        ledger = os.path.join(data_dir, "forward_ledger.jsonl")
        create_ledger_from_prediction(snapshot_path, ledger, on_conflict="keep")
    return {"live": target_path, "history": history_path, "snapshot": snapshot_path}


def auto_install():
    # 默认不在运行时自动安装/升级依赖（CI 用 pip install -r requirements.txt，本地用 .venv）。
    # 运行时 pip 会污染系统环境且结果不确定；仅在显式 opt-in 时才执行。
    if not env_bool("VMAX_ALLOW_AUTO_INSTALL", False):
        return

    missing = []

    try:
        import pkg_resources

        for pkg in REQUIRED_PACKAGES:
            try:
                pkg_resources.require(pkg)
            except (pkg_resources.DistributionNotFound, pkg_resources.VersionConflict):
                missing.append(pkg)
    except ImportError:
        missing = REQUIRED_PACKAGES

    if missing:
        print("📦 正在同步并升级核心量化依赖 (严格校验版本):")
        print("   " + ", ".join(missing))

        try:
            subprocess.check_call([
                sys.executable,
                "-m",
                "pip",
                "install",
                *missing,
                "-q",
            ])
            print("  ✅ 所有依赖环境已同步至最新/指定版本")
        except subprocess.CalledProcessError:
            print("  ⚠️ 部分依赖安装或升级失败，系统将尝试降级运行")

        print()


auto_install()

# ============================================================
# 运行锁：防止 GitHub Actions / 手动重复触发导致重复扣费
# ============================================================

class RunLock:
    """Exclusive run marker, held by the OS even if a full run exceeds its TTL."""
    def __init__(self, lock_path: str, stale_seconds: int = 7200):
        self.lock_path = lock_path
        self.stale_seconds = stale_seconds
        self.fd = None

    @staticmethod
    def _claim(fd):
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def acquire(self) -> bool:
        if self.fd is not None:
            return False
        Path(self.lock_path).parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            created = True
        except FileExistsError:
            try:
                fd = os.open(self.lock_path, os.O_RDWR)
            except (FileNotFoundError, PermissionError):
                return False
            created = False
        try:
            try:
                self._claim(fd)
            except (BlockingIOError, PermissionError):
                return False
            current = os.fstat(fd)
            if not os.path.samestat(current, os.stat(self.lock_path)):
                return False
            if not created:
                age = time.time() - current.st_mtime
                if age <= self.stale_seconds:
                    return False
                print(f'  [LOCK] 回收无人持有的过期锁，age={age:.0f}s')
            os.ftruncate(fd, 0)
            os.write(fd, str(os.getpid()).encode('ascii'))
            self.fd = fd
            return True
        except FileNotFoundError:
            return False
        finally:
            if self.fd is None:
                os.close(fd)

    def release(self):
        if self.fd is None:
            return
        fd, self.fd = self.fd, None
        try:
            current = os.fstat(fd)
            if os.name == 'nt':
                # Windows does not allow unlinking an open CRT handle.
                os.close(fd)
                fd = None
            if os.path.samestat(current, os.stat(self.lock_path)):
                os.unlink(self.lock_path)
        except FileNotFoundError:
            pass
        finally:
            if fd is not None:
                os.close(fd)


# ============================================================
# 日期逻辑
# ============================================================

def get_target_date(offset=0):
    """
    竞彩业务日逻辑。

    默认 VMAX_DATE_SHIFT_HOURS=11：
    北京时间凌晨 00:00 - 10:59 仍归入前一个竞彩业务日。

    例如北京时间 2026-05-06 04:00：
      自然日是 2026-05-06
      减 11 小时后是 2026-05-05 17:00
      程序 today = 2026-05-05

    如果以后想按自然日跑，设置：
      VMAX_DATE_SHIFT_HOURS=0
    """
    explicit = os.environ.get('VMAX_TARGET_DATE', '').strip()
    if explicit:
        parsed = datetime.strptime(explicit, '%Y-%m-%d')
        if parsed.strftime('%Y-%m-%d') != explicit:
            raise ValueError('VMAX_TARGET_DATE must use YYYY-MM-DD')
        return (parsed + timedelta(days=offset)).strftime('%Y-%m-%d')
    beijing_tz = timezone(timedelta(hours=8))
    shift_hours = env_int("VMAX_DATE_SHIFT_HOURS", 11)
    now = datetime.now(beijing_tz) - timedelta(hours=shift_hours)
    return (now + timedelta(days=offset)).strftime("%Y-%m-%d")


def configure_ai_defaults():
    """Production defaults: independent analysts followed by a bounded referee."""
    defaults = {
        "AI_RUN_DAYS": "today", "VMAX_RUN_DAYS": "today",
        "AI_RUN_MODE": "panel", "AI_PRIMARY_MODEL": "gpt",
        "AI_PANEL_MAX_CALLS": "180", "AI_STREAM": "true",
        "AI_PANEL_MAX_SECONDS": "5400",
        "AI_FINAL_READ_TIMEOUT": "180", "VMAX_FETCH_DAYS_AHEAD": "0",
        "AI_BATCH_SIZE": "1", "AI_CHUNK_CONCURRENCY": "2",
        "AI_MODEL_CONCURRENCY": "4",
        "AI_HTTP_TOTAL_TIMEOUT": "180", "AI_CONNECT_TIMEOUT": "20",
        "AI_READ_TIMEOUT": "180", "AI_PERSISTENT_CACHE_ENABLED": "true",
        "AI_CACHE_DIR": "data/ai_cache", "AI_DECISION_CACHE_TTL": "1800",
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, value)


def print_runtime_config():
    print("AI运行配置（次数为每次运行的实际硬上限）:")
    for key in ("AI_RUN_MODE", "AI_PRIMARY_MODEL", "AI_BATCH_SIZE",
                "AI_CHUNK_CONCURRENCY", "AI_MODEL_CONCURRENCY",
                "AI_PANEL_MAX_CALLS", "AI_PANEL_MAX_SECONDS", "AI_HTTP_TOTAL_TIMEOUT",
                "AI_PERSISTENT_CACHE_ENABLED", "AI_DECISION_CACHE_TTL"):
        print(f"   {key}={os.environ.get(key, '')}")


# ============================================================
# 主流程：只跑 today
# ============================================================

def main():
    beijing_tz = timezone(timedelta(hours=8))
    now_time = datetime.now(beijing_tz)
    session = "morning" if now_time.hour < 15 else "evening"

    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_dir = os.path.dirname(script_dir)
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    data_dir = os.path.join(repo_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    lock_path = os.path.join(data_dir, ".vmax_main_today.lock")
    lock = RunLock(
        lock_path,
        stale_seconds=env_int("VMAX_MAIN_LOCK_STALE_SECONDS", 7200),
    )

    if not lock.acquire():
        print("=" * 80)
        print("⚠️ 检测到 main.py 已有运行锁，本次退出，避免重复触发 AI 扣费。")
        print(f"LOCK: {lock_path}")
        print("=" * 80)
        return

    try:
        configure_ai_defaults()

        print("=" * 80)
        print("⚽ 量化足球投研终端 vMAX 终极版（只跑今日竞彩业务日）")
        print(f"📅 运行时间: {now_time.strftime('%Y-%m-%d %H:%M:%S')} | 时段: {session}")
        print("🔧 核心升级：仅 today + 防重复运行锁 + 持久化缓存 + AI失败不本地兜底")
        print("=" * 80)

        print_runtime_config()

        # ============================================================
        # 自学习/复盘模块
        # ============================================================

        try:
            import verify
            verify.verify_and_learn()
        except Exception as e:
            print(f"  [WARN] 自学习模块跳过或未找到数据: {e}")

        # ============================================================
        # 输出文件骨架：前端只保留 today
        # ============================================================

        final_output = {
            "update_time": now_time.strftime("%Y-%m-%d %H:%M:%S"),
            "version": "MAX-v37-GPT-RESEARCH",
            "scope": "today_only",
            "top4": [],
            "matches": {
                "today": []
            },
            "runtime": {
                "session": session,
                "target_mode": "today_only",
                "date_shift_hours": os.environ.get("VMAX_DATE_SHIFT_HOURS", "11"),
                "ai_run_mode": os.environ.get("AI_RUN_MODE", ""),
                "ai_batch_size": os.environ.get("AI_BATCH_SIZE", ""),
                "ai_chunk_concurrency": os.environ.get("AI_CHUNK_CONCURRENCY", ""),
                "ai_model_concurrency": os.environ.get("AI_MODEL_CONCURRENCY", ""),
                "ai_phase1_parallel": os.environ.get("AI_PHASE1_PARALLEL", ""),
                "ai_panel_max_calls": os.environ.get("AI_PANEL_MAX_CALLS", "180"),
                "ai_panel_max_seconds": os.environ.get("AI_PANEL_MAX_SECONDS", "5400"),
                "ai_cache_ttl": os.environ.get("AI_DECISION_CACHE_TTL", "1800"),
            },
        }

        # ============================================================
        # 只抓 today
        # ============================================================

        day_key = "today"
        target_date = get_target_date(0)

        print("\n" + "=" * 80)
        print("🕵️‍♂️ [INTEL NETWORK] Koudai 情报源已移除，跳过 91bixin 接口。")
        print("ℹ️ 当前仅使用主数据源、赔率数据、模型特征与 AI 融合逻辑。")
        print("=" * 80)

        print(f"\n{'=' * 20} 正在并发抓取并清洗 {day_key} ({target_date}) {'=' * 20}")

        try:
            from fetch_data import async_collect_all
            from predict import run_predictions
        except Exception as e:
            print("\n" + "!" * 80)
            print(f"🚨 模块导入失败: {type(e).__name__}: {e}")
            traceback.print_exc()
            raise

        raw_data = asyncio.run(async_collect_all(target_date, official_schedule=True))
        schedule = (raw_data or {}).get('schedule', {})
        target_date = (raw_data or {}).get('date', target_date)
        final_output['runtime']['schedule'] = schedule
        write_json_atomic(os.path.join(data_dir, 'ai_phase_results', 'schedule.json'), schedule)
        summary_path = os.environ.get('GITHUB_STEP_SUMMARY')
        if summary_path:
            with open(summary_path, 'a', encoding='utf-8') as handle:
                handle.write(f"## 赛程选择\n\n请求业务日：{schedule.get('requested_date', target_date)}；"
                             f"实际业务日：{target_date}；数据源状态：{schedule.get('source_status', 'unknown')}；"
                             f"可用比赛：{len((raw_data or {}).get('matches', []))}。\n\n"
                             "逐场日期与筛选原因见 artifact 中的 ai_phase_results/schedule.json。\n\n")

        if not raw_data or not raw_data.get("matches"):
            print(f"  [SKIP] {target_date} 暂无比赛数据，跳过 AI 推理。")

            if not env_bool("VMAX_ALLOW_EMPTY_PUBLISH", False):
                raise RuntimeError(
                    f"业务日 {target_date} 没有可用的未开赛比赛（源状态："
                    f"{schedule.get('source_status', 'unknown')}）。保留上一份 predictions.json；"
                    "具体日期与筛选原因见 ai_phase_results/schedule.json。"
                )

            final_output["matches"]["today"] = []
            final_output["update_time"] = datetime.now(beijing_tz).strftime("%Y-%m-%d %H:%M:%S")

            paths = publish_prediction_outputs(data_dir, target_date, session, final_output, datetime.now(beijing_tz))

            print(f"✅ 已落盘空 today 结构，快照: {paths['snapshot']}")
            return

        from forward_ledger.scenarios import collect as review_locked_scenarios
        review = review_locked_scenarios(data_dir)
        final_output['runtime']['scenario_review'] = review
        for match in raw_data['matches']:
            match['forward_score_review'] = {key: review[key] for key in
                ('policy', 'scope', 'as_of', 'samples', 'hits', 'settled', 'pending', 'unpaired', 'channels', 'direction_changes', 'matrix_to_draw', 'published_one_one', 'high_goals', 'tail_review', 'historical_price_review', 'secondary_comparison')}
            match['forward_score_review']['v37_first_locks'] = review.get('v37_first_locks', {})
            match['forward_score_review']['v36_first_locks'] = review.get('v36_first_locks', {})
            match['forward_score_review']['rank_comparison'] = review.get('rank_comparison', {})
            match['forward_score_review']['price_groups_review'] = review.get('price_groups_review', {})
            match['forward_score_review']['balance_settlement'] = review.get('balance_settlement', {})
        from scripts.adaptive_lines import rolling
        from scripts.espn_context import fill_missing_context
        from scripts.linked_markets import prior_quotes, compare_quotes, verified_observations
        from scripts.league_patterns import league_rows, attach_league_review
        from forward_ledger.ledger import read_verified_entries
        fill_missing_context(raw_data['matches'], standings=True, summaries=True)
        from scripts.titan007 import attach_titan
        attach_titan(raw_data['matches'])
        entries = read_verified_entries(Path(data_dir) / 'forward_ledger.jsonl')
        history = prior_quotes(entries)
        backfill = [g for file in sorted((Path(repo_dir) / 'reports').glob('market-comparison-*.json'))
                    for g in json.loads(file.read_bytes())]
        observations = verified_observations(entries, backfill + review['games'])
        cutoff = datetime.now(timezone.utc)
        from scripts.known_form import form_index, known_form
        prior_form = form_index(entries, observations)
        league_sample = league_rows(entries, history, observations, cutoff)
        for match in raw_data['matches']:
            match['league_quote_comparison'] = compare_quotes(match, history, cutoff, observations)
            attach_league_review(match, league_sample, cutoff)
            match['adaptive_history'] = rolling(match, history, observations, cutoff)
            match['known_form'] = known_form(match, prior_form, cutoff)
        from research_data import attach_research
        final_output['runtime']['history_coverage'] = attach_research(raw_data['matches'], data_dir)

        # 保留下游兼容字段 information
        for match in raw_data.get("matches", []):
            match["information"] = match.get("information") or {}

        use_ai = True
        print(f"  [AI ENABLED] today 将启用 AI 推理 | 比赛数={len(raw_data.get('matches', []))}")

        results, top4 = run_predictions(raw_data, use_ai=use_ai)
        from predict import _LAST_AI_RUN_METADATA
        final_output["runtime"]["ai_run"] = dict(_LAST_AI_RUN_METADATA)
        write_run_diagnostics(data_dir, final_output["runtime"]["ai_run"])
        if _LAST_AI_RUN_METADATA.get("run_status") == "failed":
            raise RuntimeError("本轮没有有效终审预测，保留上一份线上数据；详见 last_run.json")

        final_output["matches"]["today"] = json.loads(
            json.dumps(results, ensure_ascii=False, default=str)
        )

        if top4:
            final_output["top4"] = [
                {
                    "rank": i + 1,
                    **t,
                    "fusion_summary": "vMAX-Dynamic-Hybrid",
                }
                for i, t in enumerate(
                    json.loads(json.dumps(top4, ensure_ascii=False, default=str))
                )
            ]

        final_output["update_time"] = datetime.now(beijing_tz).strftime("%Y-%m-%d %H:%M:%S")

        paths = publish_prediction_outputs(data_dir, target_date, session, final_output, datetime.now(beijing_tz))

        print(f"  ✅ today 任务完成，数据已同步至 predictions.json")
        print(f"  🧾 不可变审计快照: {paths['snapshot']}")

        print(f"\n{'=' * 80}")
        print("✅ 全链路执行成功！今日竞彩业务日预测任务完成。")
        print(f"{'=' * 80}")

    except Exception as e:
        print("\n" + "!" * 80)
        print(f"🚨 致命崩溃: {type(e).__name__}: {e}")
        traceback.print_exc()
        sys.exit(1)

    finally:
        lock.release()


if __name__ == "__main__":
    main()
