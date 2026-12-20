"""Rebuild the public v36 comparison with python -m scripts.review_v36. No API calls."""
import json
import sys
from collections import Counter
from datetime import timedelta

from forward_ledger.ledger import read_verified_entries
from scripts.evidence_replay import ROOT, read, replay
from scripts.espn_results import LEAGUES, verified_teams
from scripts.fixture_identity import parse_time, kickoff_time
from scripts.linked_markets import prior_quotes, verified_observations, score_path
from scripts.metrics_ledger import normalize_score, score_channels
from scripts.research_data import markets, handicap_value
from scripts.secondary_score import outcome
from scripts.score_watch import total

ROUND = 'data/snapshots/2026-12-20_today_morning_20261220_052646.json'
LATE = 'data/snapshots/2026-12-20_today_morning_20261221_024406.json'
RESULTS = 'reports/market-comparison-2026-12-21.json'
END = parse_time('2026-12-20T00:00:00Z')


def identity(x):
    return x['league'], x['home_team'], x['away_team'], kickoff_time(x)


def normalize_summary(raw, entry, packet):
    """Validate the final match report; sum periods 1 and 2, never penalties."""
    summary, at = packet['summary'], parse_time(packet['observed'])
    header = summary['header']
    event = str(header['id'])
    comp, = header['competitions']
    teams = verified_teams(raw, header, comp)
    start = kickoff_time(raw)
    league = LEAGUES[raw['league']]
    api = f'https://site.api.espn.com/apis/site/v2/sports/soccer/{league}/summary?event={event}'
    status = comp['status']['type']
    if (not event.isdecimal() or str(comp['id']) != event or packet['url'] != api
            or header['league']['slug'] != league or parse_time(comp['date']) != start
            or not teams or not at or at < start + timedelta(minutes=90)
            or status['completed'] is not True or status['name'] not in ('STATUS_FULL_TIME','STATUS_FINAL_PEN','STATUS_FINAL_AET')
            or not entry['strict_forward'] or identity(entry) != identity(raw)
            or not parse_time(entry['locked_at_utc']) < start):
        raise ValueError('Unconfirmed event or lock')
    periods, stats, events = [], {}, []
    for side in ('home','away'):
        t = teams[side]
        if t['team']['id'] != raw['espn_ids'][side]:
            raise ValueError('Team mismatch')
        first, second = t['linescores'][:2]
        goals = [int(x['displayValue']) for x in (first, second)]
        if min(goals)<0 or (status['name']=='STATUS_FULL_TIME' and sum(goals)!=int(t['score'])):
            raise ValueError('Invalid regulation periods')
        periods.append(goals)
        boxes = [box for box in summary['boxscore']['teams'] if box['team']['id']==t['team']['id']]
        if len(boxes)==1:
            stats[side] = {v['name']:v['displayValue'] for v in boxes[0]['statistics']
                           if v['name'] in ('totalShots','shotsOnTarget','redCards','possessionPct')}
    ids = {v['team']['id']:s for s,v in teams.items()}
    for item in summary.get('keyEvents', []):
        kind = item['type'].get('type')
        if (item.get('period',{}).get('number') in (1,2) and not item.get('shootout')
                and (item.get('scoringPlay') or kind in ('red-card','second-yellow-card'))):
            events.append(dict(time=item['clock']['displayValue'], kind=kind, side=ids.get(item.get('team',{}).get('id'))))
    return dict(league=raw['league'], home_team=raw['home_team'], away_team=raw['away_team'],
                kickoff_at=raw['kickoff_at'], period='90min', source='espn', espn_id=event,
                observed_at=packet['observed'], match_num=raw['match_num'], fixture_key=entry['fixture_key'],
                lock_hash=entry['entry_sha256'], half_time_score='-'.join(str(x[0]) for x in periods),
                actual_score='-'.join(str(sum(x)) for x in periods), events=events, stats=stats,
                source_url=f'https://www.espn.com/soccer/match/_/gameId/{event}', summary_url=api)


def ranked(p, require_three=True):
    first, risks = score_channels(p)
    items = [normalize_score(t.get('score') if isinstance(t,dict) else t) for t in (p.get('top3') or [])[:3]]
    if not first or not items or items[0] != first or len(set(items)) != len(items) or (require_three and len(items)!=3) or None in items:
        return [], []
    return items, [s for s in risks if s not in items][:3]


def metrics(rows, key):
    group = [r for r in rows if r.get('actual') and r.get(key)]
    pairs = [(r[key][0], r['actual']) for r in group]
    hits = [sum(len(r[key])>i and r[key][i]==r['actual'] for r in group) for i in range(3)]
    hand = [(r[key][0], r['actual'], r['line']) for r in group if r['line'] is not None]
    def cover(score, line):
        h, a = map(int, score.split('-'))
        return (h + line > a) - (h + line < a)
    return dict(n=len(group), ranks=hits, top3=sum(hits), complete=sum(len(r[key])==3 for r in group),
                direction=sum(outcome(a)==outcome(d) for a,d in pairs),
                handicap=sum(cover(a,l)==cover(d,l) for a,d,l in hand), handicap_n=len(hand),
                total_hits=sum(min(7,total(a))==min(7,total(d)) for a,d in pairs),
                goals=sum(total(a) for a,d in pairs), observed_goals=sum(total(d) for a,d in pairs),
                high=sum(total(d)>=4 for _,d in pairs), detected=sum(total(a)>=4 and total(d)>=4 for a,d in pairs),
                false_alarm=sum(total(a)>=4 and total(d)<4 for a,d in pairs))


def paired(group):
    rows = [(r['published'][0],r['published'][1],r['actual']) for r in group]
    return dict(n=len(rows), first=sum(a==d for a,b,d in rows), second=sum(b==d for a,b,d in rows),
                direction_gained=sum(outcome(a)!=outcome(d)==outcome(b) for a,b,d in rows),
                direction_lost=sum(outcome(a)==outcome(d)!=outcome(b) for a,b,d in rows))


def partition(rows):
    groups = {'全部':[], '同向':[], '改向':[], '同向且总球报价更低':[], '改向且比分报价更低':[],
              '浅盘':[], '深盘':[], '四档同时低价':[]}
    for r in rows:
        x,y = r['published'][:2]
        same = outcome(x)==outcome(y)
        groups['全部'].append(r)
        groups['同向' if same else '改向'].append(r)
        if r['line'] is not None:
            groups['深盘' if abs(r['line'])>=2 else '浅盘'].append(r)
        if r.get('coupled'):
            groups['四档同时低价'].append(r)
        if same and r['lower_total']:
            groups['同向且总球报价更低'].append(r)
        if not same and r['lower_score']:
            groups['改向且比分报价更低'].append(r)
    return {name:{**paired(g), 'actual_high':sum(total(r['actual'])>=4 for r in g)} for name,g in groups.items()}


def frozen(raw, history, observed, policy):
    # The archived referee output is the controlled input for post-processing only.
    p = replay(raw, history, observed, policy='score-first-v'+policy)
    assert p['gpt_score']==raw['prediction']['role_reports']['final']['report']['predicted_score']
    return p


def history_rows(entries, history, observed):
    rows, pairs, excluded = [], [], Counter()
    seen = set()
    for e in entries:
        raw = e['prediction_snapshot']
        start = kickoff_time(raw)
        if not e['strict_forward'] or not start or start>=END or e['is_abstain']:
            continue
        key = e['entry_sha256']
        times = [(at,d) for at,d in observed.get(key,[]) if at<=END]
        scores = {d for at,d in times}
        if len(scores)!=1:
            excluded['missing_or_conflict']+=1
            continue
        assert identity(raw) not in seen and identity(raw)==identity(e)
        seen.add(identity(raw))
        locked = parse_time(e['locked_at_utc'])
        assert locked < start
        p, d = raw['prediction'], scores.pop()
        top, risk = ranked(p)
        q, line = markets(raw), handicap_value(raw.get('give_ball'))
        base = dict(id=key, home=raw['home_team'], away=raw['away_team'], league=raw['league'],
                    kickoff=raw['kickoff_at'], actual=d, line=line)
        if e['predicted_score']!=p.get('predicted_score'):
            excluded['lock_mismatch']+=1
        elif not top:
            excluded['incomplete_ranking']+=1
        else:
            one, two = [score_path(s,q,line) for s in top[:2]]
            def lower(k):
                return bool(one[k] and two[k] and two[k]<one[k])
            rows.append(dict(**base, published=top, risk=risk, lower_total=lower('total_odds'),
                             lower_score=lower('score_odds'), coupled=all(q['total_goals'].get(k,999)<v
                                      for k,v in [('4',5.25),('5',10),('6',13),('7+',23)])))
        cutoff = parse_time(raw.get('analysis_cutoff'))
        if not cutoff or not ((p.get('role_reports') or {}).get('final') or {}).get('report'):
            continue
        assert parse_time(raw['captured_at'])<=cutoff<=locked
        v34, v36 = [frozen(raw,history,observed,k) for k in ('34','36')]
        teams = v36['adaptive_lines']['context']['teams']
        pairs.append(dict(**base,v34=ranked(v34,False)[0],v36=ranked(v36,False)[0],
                          venue_n=min(t['venue_30']['n'] for t in teams.values()),
                          method=v36['score_scenarios']['transition_review'].get('rule')))
    return rows, pairs, dict(excluded)


def round_rows(entries, history, observed):
    locks = {identity(e):e for e in entries if e['strict_forward']}
    source = read(ROUND)
    later = {identity(m):m for m in read(LATE)['matches']['today']}
    results = read(RESULTS)
    rows = []
    for raw in source['matches']['today']:
        e = locks[identity(raw)]
        assert parse_time(raw['analysis_cutoff']) <= parse_time(source['published_at']) < kickoff_time(raw)
        old = raw['prediction']
        p = frozen(raw, history, observed, '36')
        published, risks = ranked(old)
        assert published and published[0]==old['predicted_score']
        top, _ = ranked(p)
        assert top and outcome(top[0])==outcome(p['gpt_score'])
        audit = p['score_scenarios']['transition_review']
        ctx = p['adaptive_lines']['context']
        lens = p['market_lens']
        q = p['market_quotes']
        trace = {v['score']:v['blocked'] or v['reason'] for v in audit['comparisons']}
        line = handicap_value(raw.get('give_ball'))
        candidates = []
        for s in dict.fromkeys(published+risks):
            path = score_path(s,q,line)
            candidates.append(dict(score=s, price=path['score_odds'], total=path['total_odds'],
                                   handicap=path['handicap'], hprice=path['handicap_odds'],
                                   decision=trace.get(s) or ('终审原判' if s==p['gpt_score'] else '排除或没有有效依据')))
        record = dict(num=raw['match_num'], home=raw['home_team'], away=raw['away_team'], league=raw['league'],
                      kickoff=raw['kickoff_at'], captured=raw['captured_at'], cutoff=raw['analysis_cutoff'],
                      id=e['entry_sha256'], line=line, result=q['result'], goals=q['total_goals'],
                      hhad=q['handicap'], margin={k:v['theoretical_hold_pct'] for k,v in p['market_margin_audit'].items()},
                      public=lens.get('public'), external=lens.get('external'), asian=lens.get('asian'),
                      teams=ctx['teams'], gaps=ctx['gaps'], locked=e['predicted_score'], gpt=p['gpt_score'],
                      origin=(old.get('reading_summary') or {}).get('candidate_comparison'),
                      v34=published, risks=risks, v36=top, candidates=candidates, action=audit['action'],
                      reason=audit['reason'], v35=ranked(later[identity(raw)]['prediction'])[0] if identity(raw) in later else None)
        # Link the answer only after both rankings have been committed to the record.
        actuals = [g for g in results if identity(g)==identity(raw) and g['lock_hash']==e['entry_sha256']]
        if actuals:
            game, = actuals
            d = game['actual_score']
            assert {s for at,s in observed[e['entry_sha256']]}=={d}
            rank = published.index(d)+1 if d in published else None
            label = '主选命中' if rank==1 else f'第{rank}项命中' if rank else '仅风险命中' if d in risks else '候选外'
            record.update(actual=d, label=label, half=game['half_time_score'], events=game['events'],
                          stats=game['stats'], url=game['source_url'], observed=game['observed_at'],
                          delta=total(d)-total(published[0]))
        rows.append(record)
    assert len({r['id'] for r in rows})==len(rows) and len(results)==sum('actual' in r for r in rows)
    return rows


def report():
    sys.path.insert(0,str(ROOT/'scripts'))
    entries = list(read_verified_entries(ROOT/'data/forward_ledger.jsonl'))
    games = [g for f in sorted((ROOT/'reports').glob('market-comparison-*.json')) for g in read(f)]
    observed = verified_observations(entries, games+read('data/forward_review.json')['games'])
    history = prior_quotes(entries)
    rows, pairs, excluded = history_rows(entries, history, observed)
    recent = round_rows(entries, history, observed)
    return dict(scope='frozen_referee_replay',source=ROUND,late=LATE,cutoff=END.isoformat(),
                history=dict(metrics=metrics(rows,'published'),groups=partition(rows),excluded=excluded,
                             extra_risk=sum(r['actual'] in r['risk'] for r in rows),
                             months={m:paired([r for r in rows if r['kickoff'][:7]==m])
                                     for m in sorted({r['kickoff'][:7] for r in rows})}),
                controls=dict(v34=metrics(pairs,'v34'),v36=metrics(pairs,'v36'),
                              changed=sum(r['v34'][0]!=r['v36'][0] for r in pairs),
                              missing=sum(r['venue_n']==0 for r in pairs),both=sum(r['venue_n']>=2 for r in pairs)),
                current=dict(v34=metrics(recent,'v34'), v36=metrics(recent,'v36'),
                             risk_only=sum(r.get('label')=='仅风险命中' for r in recent)),
                rows=recent, historical=rows, replays=pairs)


if __name__=='__main__':
    data = report()
    (ROOT/'assets/review-v36.json').write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n',encoding='utf8',newline='\n')
    print(json.dumps({k:data[k] for k in ('history','controls','current')},ensure_ascii=False,indent=2))
