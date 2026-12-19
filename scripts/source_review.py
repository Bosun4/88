"""Reproduce the December audit: python -m scripts.source_review > assets/source-review.json."""
import json
import sys
from forward_ledger.ledger import read_verified_entries
from scripts.evidence_replay import ROOT, read, BATCHES, replay
from scripts.fixture_identity import parse_time
from scripts.linked_markets import prior_quotes, verified_observations
from scripts.research_data import SCORES, markets
from scripts.score_watch import total
from scripts.secondary_score import outcome


def values(items):
    return [i['score'] for i in items if isinstance(i, dict) and i.get('score')][:3]


def summarize(rows):
    def stats(key, group):
        return dict(n=len(group),exact=sum(r[key]==r['actual'] for r in group),
                    direction=sum(outcome(r[key])==outcome(r['actual']) for r in group),
                    totals=sum(total(r[key])==total(r['actual']) for r in group),
                    top3=sum(r['actual'] in r[key+'_top'] for r in group) if key!='price' else None,
                    high=sum(total(r[key])>=4 for r in group),
                    high_hits=sum(total(r[key])>=4 and total(r['actual'])>=4 for r in group),
                    actual_high=sum(total(r['actual'])>=4 for r in group),
                    mae=round(sum(abs(total(r[key])-total(r['actual'])) for r in group)/len(group),3) if group else None)
    def delta(key):
        changed = [r for r in rows if r[key]!=r['v34']]
        return dict(n=len(changed),gained=sum(r['v34']==r['actual'] for r in changed),
                    lost=sum(r[key]==r['actual'] for r in changed))
    keys = ('locked','gpt','v33','v34')
    paired = [r for r in rows if r['price']]
    return dict(n=len(rows),risk=sum(r['actual'] in r['risks'] for r in rows),
                methods={k:stats(k,rows) for k in keys},versus={k:delta(k) for k in keys[:-1]},
                benchmark={k:stats(k,paired) for k in ('price',*keys)})


def report():
    sys.path.insert(0,str(ROOT/'scripts'))
    entries = list(read_verified_entries(ROOT/'data/forward_ledger.jsonl'))
    locks = {e['entry_sha256']:e for e in entries if e['strict_forward']}
    games = [g for f in sorted((ROOT/'reports').glob('market-comparison-*.json')) for g in read(f)]
    history = prior_quotes(entries)
    obs = verified_observations(entries,games+read('data/forward_review.json')['games'])
    def evaluate(raw, actual, key, details=False):
        old = raw['prediction']
        prior = replay(raw,history,obs)
        current = replay(raw,history,obs,policy='score-first-v34')
        final = old['role_reports']['final']['report']
        assert current['gpt_score']==prior['gpt_score']==final['predicted_score']
        quotes = markets(raw)
        explicit = {k:v for k,v in quotes['correct_score'].items() if k in SCORES}
        shortest = [k for k,v in explicit.items() if v==min(explicit.values())]
        record = dict(home=raw['home_team'],away=raw['away_team'],id=key,actual=actual,
                      risks=values(old.get('risk_score_candidates') or []),
                      price=shortest[0] if len(shortest)==1 and len(explicit)==len(SCORES) else None)
        for name,p in [('locked',old),('gpt',final),('v33',prior),('v34',current)]:
            record[name] = p['predicted_score']
            record[name+'_top'] = values(p.get('top3',[]))
        if details:
            audit = current['score_scenarios']['transition_review']
            record.update(num=raw['match_num'],cutoff=raw['analysis_cutoff'],prices=quotes['total_goals'],
                          line=raw.get('give_ball'),action=audit['action'],reason=audit['reason'],
                          paths=audit.get('baseline_paths'),
                          compared=[{k:x.get(k) for k in ('score','origin','blocked','paths','handicap','quote')}
                                    for x in audit['comparisons']])
        return record
    study = read('assets/goal-curves.json')
    settled = []
    for item in study['matches']:
        key,actual = item['id'], item['score']
        entry = locks[key]
        raw = entry['prediction_snapshot']
        if not actual or entry['is_abstain'] or not raw['prediction'].get('role_reports',{}).get('final',{}).get('report'):
            continue
        assert parse_time(item['cutoff'])<=parse_time(entry['locked_at_utc'])<parse_time(entry['kickoff_at'])
        assert {s for at,s in obs[key] if at<=parse_time(study['as_of'])}=={actual}
        r = evaluate({**raw,'analysis_cutoff':item['cutoff']},actual,key)
        r['snapshot'] = r['locked']
        r['locked'] = entry['predicted_score']
        settled.append(r)
    assert len({r['id'] for r in settled})==len(settled)
    finals = read('reports/market-comparison-2026-12-20.json')
    extras = read('reports/source-observations-2026-12-20.json')
    saturday = []
    for g in finals:
        key,actual = g['lock_hash'],g['actual_score']
        assert {s for at,s in obs[key] if at<=parse_time(g['observed_at'])}=={actual}
        entry = locks[key]
        assert parse_time(entry['locked_at_utc']) < parse_time(entry['kickoff_at']) and not entry['is_abstain']
        r = evaluate(entry['prediction_snapshot'],actual,key,True)
        assert r['locked']==entry['predicted_score'] and r['num']==g['match_num']
        r.update(half=g['half_time_score'],url=g['source_url'],observed=g['observed_at'])
        saturday.append(r)
    assert len(set(r['id'] for r in saturday))==len(saturday)
    weekend = []
    for file in BATCHES:
        for raw in read('data/snapshots/'+file)['matches']['today']:
            weekend.append(evaluate(raw,None,None,True))
    return dict(scope='frozen_replay',as_of=study['as_of'],historical=summarize(settled),recent=summarize(saturday),
                ledger_mismatches=[{k:r[k] for k in ('id','home','away','locked','snapshot','actual')}
                                   for r in settled if r['locked']!=r['snapshot']],
                changes=[r for r in settled if r['v33']!=r['v34']],saturday=saturday,weekend=weekend,**extras)


if __name__=='__main__':
    print(json.dumps(report(),ensure_ascii=False,allow_nan=False,indent=2))
