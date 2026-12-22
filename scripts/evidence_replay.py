"""Offline v33 replay: frozen answers, cutoff-filtered evidence; no API, no ledger writes."""
from copy import deepcopy
import json
from pathlib import Path
import sys

from forward_ledger.ledger import read_verified_entries
from scripts.adaptive_lines import rolling
from scripts.fixture_identity import parse_time
from scripts.linked_markets import prior_quotes, verified_observations
from scripts.score_watch import total
from scripts.transition_report import metrics

ROOT = Path(__file__).resolve().parents[1]
BATCHES = ('2026-12-19_today_morning_20261219_071558.json', '2026-12-20_today_morning_20261219_065010.json')


def read(name):
    return json.loads((ROOT/name).read_bytes())


def replay(raw, history, observations, *, policy='score-first-v33'):
    from scripts import predict
    x = deepcopy(raw)
    old = x.pop('prediction')
    for field in ('actual_score', 'actual', 'events', 'half_time_score', 'settlement', 'outcomes'):
        x.pop(field, None)
    cutoff = parse_time(x['analysis_cutoff'])
    assert parse_time(x['captured_at']) <= cutoff < parse_time(x['kickoff_at'])
    x['adaptive_history'] = rolling(x, history, observations, cutoff)
    answer = deepcopy(old['role_reports']['final']['report'])
    answer['analysis_policy'] = policy
    if policy == 'score-first-v37':
        answer['role_reports'] = deepcopy(old['role_reports'])
    new = predict.adapt_ai_to_frontend(answer, predict.normalize_match(x))
    assert new['top3'][0]['score'] == new['predicted_score']
    assert predict._score_direction(new['predicted_score']) == new['final_direction']
    return new


def errors(rows, key):
    delta = [total(r[key])-total(r['actual']) for r in rows]
    return dict(n=len(rows), under=sum(d<0 for d in delta), over=sum(d>0 for d in delta),
                equal=delta.count(0), mean_error=round(sum(delta)/len(rows), 3),
                mae=round(sum(map(abs,delta))/len(rows), 3))


def report():
    entries = list(read_verified_entries(ROOT/'data/forward_ledger.jsonl'))
    games = [g for f in sorted((ROOT/'reports').glob('market-comparison-*.json')) for g in read(f)]
    observed = verified_observations(entries, games + read('data/forward_review.json')['games'])
    history = prior_quotes(entries)
    batches = []
    for name in BATCHES:
        rows = read('data/snapshots/'+name)['matches']['today']
        details = []
        for row in rows:
            old = row['prediction']
            new = replay(row, history, observed)
            a = new['score_scenarios']['transition_review']
            details.append(dict(num=row['match_num'], home=row['home_team'], away=row['away_team'],
                cutoff=row['analysis_cutoff'], before=old['predicted_score'], gpt=new['gpt_score'],
                original_roles=[v['report']['predicted_score'] for v in old['role_reports'].values()],
                after=new['predicted_score'], action=a['action'], reason=a['reason'],
                skipped_before='暂停再排序' in old['score_scenarios']['transition_review']['reason'],
                reviewed=a.get('reviewed', False), n=len(a['comparisons']),
                market=new['market_quotes']['total_goals'], line=a.get('line'),
                comparisons=[{k:v[k] for k in ('score','origin','quote','handicap','handicap_odds','blocked','reason')}
                             for v in a['comparisons']]))
        batches.append(dict(source=name, rows=details))
    settled, pairs = [], []
    study = read('assets/goal-curves.json')
    as_of = parse_time(study['as_of'])
    locks = {e['entry_sha256']:e for e in entries}
    for item in study['matches']:
        key = item['id']
        e = locks[key]
        if not item['score'] or e['is_abstain']:
            continue
        assert e['strict_forward'] and parse_time(e['locked_at_utc']) < parse_time(e['kickoff_at'])
        assert {s for at,s in observed[key] if at <= as_of} == {item['score']}
        raw = e['prediction_snapshot']
        old = raw['prediction']
        rec = dict(id=key, home=e['home_team'], away=e['away_team'], actual=item['score'], before=e['predicted_score'])
        settled.append(rec)
        if not ((old.get('role_reports') or {}).get('final') or {}).get('report'):
            continue
        assert parse_time(item['cutoff']) <= parse_time(e['locked_at_utc'])
        new = replay({**raw,'analysis_cutoff':item['cutoff']}, history, observed)
        audit = new['score_scenarios']['transition_review']
        pairs.append(dict(**rec, gpt=new['gpt_score'], after=new['predicted_score'], rule=audit.get('rule'),
            before_top=[c['score'] for c in old['top3']], after_top=[c['score'] for c in new['top3']]))
    return dict(scope='offline_frozen_answers', as_of=study['as_of'], batches=batches,
                original=errors(settled, 'before'), common=errors([r for r in settled if r['before'] in ('2-1','2-0')], 'before'),
                paired=metrics(pairs), paired_original=errors(pairs, 'before'), paired_replay=errors(pairs, 'after'),
                changes=[r for r in pairs if r['before'] != r['after']])


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT/'scripts'))
    print(json.dumps(report(), ensure_ascii=False, indent=2, allow_nan=False))
