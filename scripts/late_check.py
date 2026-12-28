"""Capture one independent late observation per published match. No AI calls."""
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

from scripts.fixture_identity import kickoff_time, parse_time, fixture_key
from scripts.goal_peaks import curve
from scripts.research_data import sourced_evidence, markets, handicap_value, valid_url

ROOT = Path(__file__).resolve().parents[1]


def due(row, now):
    start = kickoff_time(row)
    capture = parse_time(row.get('captured_at'))
    return bool(start and capture and capture < now < start and 35 <= (start-now).total_seconds()/60 <= 70
                and row.get('source') in ('wencai','sporttery') and row.get('match_id') and fixture_key(row))


def names(row, side):
    details = row.get('fixture_details') or {}
    if not details.get('confirmed_lineup'):
        return []
    if details.get('espn_lineups'):
        return [p['name'] for p in details['espn_lineups'][side]['players']]
    if not row.get(side+'_id'):
        return []
    entries = [team for team in details['lineups']['records'] if team.get('team',{}).get('id') == row[side+'_id']]
    if len(entries) != 1:
        return []
    players = [x.get('player') or {} for x in entries[0].get('startXI') or [] if isinstance(x,dict)]
    if len({p.get('id') for p in players if p.get('id') and p.get('name')}) != 11:
        return []
    return [p['name'] for p in players]


def compare(early, late, now):
    start = kickoff_time(early)
    capture = parse_time(late.get('captured_at'))
    if (not due(early, now) or not capture or not parse_time(early['captured_at']) < capture <= now < start
            or not due(early, capture) or kickoff_time(late)!=start or not valid_url(late.get('source_url'))
            or any(not early.get(k) or late.get(k)!=early.get(k) for k in ('home_team','away_team','league','source','match_id'))
            or any(early.get(k) and late.get(k) and early[k]!=late[k] for k in
                   ('home_id','away_id','api_football_fixture_id','espn_ids','espn_event_id'))):
        return None
    early = sourced_evidence({**early,'analysis_cutoff':early.get('analysis_cutoff') or early['captured_at']})
    late = sourced_evidence({**late,'analysis_cutoff':now.isoformat()})
    previous, current = markets(early), markets(late)
    changes = {}
    lines = [handicap_value(r.get('give_ball')) for r in (early,late)]
    for market, selections in current.items():
        if market == 'handicap' and (lines[0]!=lines[1] or None in lines):
            continue
        for k,v in selections.items():
            old = previous[market].get(k)
            if old is not None and old != v:
                changes[f'{market}:{k}'] = [old,v]
    def roster(row):
        details = row['fixture_details']
        return details.get('espn_lineups') or details.get('lineups') or {}

    first, last = roster(early), roster(late)
    comparable = first.get('source') == last.get('source')
    teams = {}
    for side in ('home','away'):
        a, b = names(early,side) if comparable else [], names(late,side)
        entered = left = None
        if a and b:
            if last.get('source') == 'espn':
                # Match player IDs, not translations or spelling changes.
                before, after = [{p['id']:p['name'] for p in xi[side]['players']} for xi in (first,last)]
                entered = sorted(after[k] for k in after.keys() - before.keys())
                left = sorted(before[k] for k in before.keys() - after.keys())
            else:
                entered, left = sorted(set(b)-set(a)), sorted(set(a)-set(b))
        teams[side] = {'start':b or None, 'entered':entered, 'left':left}
    if not any(current.values()) and not any(t['start'] for t in teams.values()) and not late['espn_lines']:
        return None
    curves = [curve(q.get('total_goals', {})) for q in (previous, current)]
    shift = None
    if all(curves):
        shift = {'centre': [round(c['centre'], 2) for c in curves],
                 'four_plus': [round(sum(c['mass'][4:]), 4) for c in curves],
                 'zero_to_two': [round(sum(c['mass'][:3]), 4) for c in curves]}
    return {**{k:late.get(k) for k in ('match_id','home_team','away_team','league','kickoff_at','source_url','captured_at')},
            'minutes':round((start-capture).total_seconds()/60,1), 'checked_at':now.isoformat(),
            'early_capture':early['captured_at'], 'line_changes':lines, 'price_changes':changes,
            'prices':current, 'late_lineup_diff':teams, 'goal_shift':shift,
            'lineup_source':last.get('source_url'), 'lineup_captured_at':last.get('captured_at'),
            'observed_book': late['espn_lines'] or None}


async def run():
    live = json.loads((ROOT/'data/predictions.json').read_bytes())
    output = ROOT/'data/late_review.json'
    previous = json.loads(output.read_bytes()) if output.exists() else {}
    saved = previous.get('games',{}) if previous.get('snapshot')==live.get('published_at') else {}
    now = datetime.now(timezone.utc)
    pending = [m for m in live['matches']['today'] if due(m,now) and fixture_key(m) not in saved]
    if not pending:
        print('No published fixtures in late window.')
        return
    sys.path.insert(0, str(ROOT/'scripts'))
    import aiohttp
    from fetch_data import scrape_wencai_jczq_async, enrich_match_data
    day = live['target_date']
    os.environ['VMAX_TARGET_DATE'] = day
    async with aiohttp.ClientSession() as session:
        rows = await scrape_wencai_jczq_async(session, day)
        if any(m.get('source') == 'sporttery' for m in pending):
            from scripts.schedule_check import cross_check
            supplements = []
            await asyncio.to_thread(cross_check, supplements, day, supplement=True)
            rows.extend(supplements)
        sema = asyncio.Semaphore(4)
        from scripts.espn_context import fill_missing_context
        targets = []
        for row in pending:
            same = [m for m in rows if fixture_key(m)==fixture_key(row)]
            if len(same)!=1:
                continue
            targets.append((row, await enrich_match_data(session,same[0],0,day,sema)))
        await asyncio.to_thread(fill_missing_context, [item for _, item in targets], summaries=True, schedules=False)
        for row, item in targets:
            delta = compare(row,item,datetime.now(timezone.utc))
            if delta:
                saved[fixture_key(row)] = delta
    if not any(fixture_key(m) in saved for m in pending):
        raise ValueError('No verified late evidence, preserving previous publication')
    output.write_text(json.dumps({'snapshot':live['published_at'],'games':saved},ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('Verified late observations:',len(saved))


if __name__ == '__main__':
    asyncio.run(run())
