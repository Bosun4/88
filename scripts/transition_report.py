"""Isolate the v32 decision on each frozen primary. Run python -m scripts.transition_report."""
from copy import deepcopy
import json
from pathlib import Path

from forward_ledger.ledger import read_verified_entries
from scripts.adaptive_lines import build_lines, rolling
from scripts.fixture_identity import parse_time
from scripts.joint_score_matrix import solve_matrix
from scripts.league_context import build_league_context
from scripts.linked_markets import prior_quotes, verified_observations
from scripts.research_data import markets, sourced_evidence
from scripts.score_transition import apply_transitions
from scripts.secondary_score import outcome


def prepare(raw, cutoff, history=(), observations=None):
    row = sourced_evidence({**raw, 'analysis_cutoff': cutoff})
    pred = deepcopy(row['prediction'])
    quotes = markets(row)
    line = row.get('give_ball')
    if history:
        row['adaptive_history'] = rolling(row, history, observations, parse_time(cutoff))
    pred.update(market_quotes=quotes, analysis_cutoff=cutoff, linked_markets={'home_handicap': line},
                international_lines=row['international_lines'], adaptive_lines=build_lines(row, quotes, build_league_context(row)))
    solution = solve_matrix({'market_quotes': quotes, 'give_ball': line})
    pred['joint_matrix_audit'] = {}
    if solution['available']:
        pred['joint_matrix_audit']['matrix'] = [[solution['P'][i,j] for j in range(8)] for i in range(8)]
    pred.setdefault('score_scenarios', {'primary': pred['predicted_score'], 'selection': 'archived'})
    pred.setdefault('recommendation', {})
    return pred


def metrics(pairs):
    def four(s):
        return sum(map(int,s.split('-'))) >= 4
    def stats(key):
        return dict(exact=sum(r[key] == r['actual'] for r in pairs),
                    direction=sum(outcome(r[key]) == outcome(r['actual']) for r in pairs),
                    top3=sum(r['actual'] in r[key+'_top'] for r in pairs),
                    four_picked=sum(four(r[key]) for r in pairs),
                    four_recalled=sum(four(r[key]) and four(r['actual']) for r in pairs))
    changes = [r for r in pairs if r['before'] != r['after']]
    return dict(n=len(pairs), changed=len(changes), before=stats('before'), after=stats('after'),
                actual_four_plus=sum(four(r['actual']) for r in pairs),
                gained=sum(r['actual'] == r['after'] for r in changes), lost=sum(r['actual'] == r['before'] for r in changes),
                direction_gained=sum(outcome(r['actual']) == outcome(r['after']) != outcome(r['before']) for r in changes),
                direction_lost=sum(outcome(r['actual']) == outcome(r['before']) != outcome(r['after']) for r in changes))


def report(root):
    def read(name):
        return json.loads((root/name).read_bytes())
    entries = list(read_verified_entries(root/'data/forward_ledger.jsonl'))
    locks = {e['entry_sha256']: e for e in entries}
    study = read('assets/goal-curves.json')
    games = [g for f in sorted((root/'reports').glob('market-comparison-*.json')) for g in read(f)]
    verified = verified_observations(entries, games + read('data/forward_review.json')['games'])
    history = prior_quotes(entries)
    keys = {q[-1] for q in history}
    pairs, seen, draw = [], set(), []
    abstain = pending = 0
    for m in study['matches']:
        key = m['id']
        assert key not in seen and key in keys
        seen.add(key)
        e = locks[key]
        raw = e['prediction_snapshot']
        assert parse_time(raw['captured_at']) <= parse_time(m['cutoff']) <= parse_time(e['locked_at_utc']) < parse_time(e['kickoff_at'])
        if not m['score']:
            pending += 1
            continue
        assert {s for at,s in verified[key] if at <= parse_time(study['as_of'])} == {m['score']}
        quotes = markets(raw)
        if quotes['correct_score'].get('2-2', 99) < 10 and 4 <= quotes['total_goals']['4'] <= 5.25:
            draw.append(dict(id=key, hit=m['score']=='2-2', abstain=e['is_abstain']))
        if e['is_abstain']:
            abstain += 1
            continue
        p = prepare(raw, m['cutoff'], history, verified)
        before = p['predicted_score']
        old = [x['score'] for x in p['top3']]
        assert old[0] == before and e['strict_forward']
        apply_transitions(p)
        audit = p['score_scenarios']['transition_review']
        after = p['predicted_score']
        if after != before:
            assert p['final_direction'] == outcome(after) and p['top3'][0]['score'] == after and not p['recommend_gate_pass']
        pairs.append(dict(id=key, date=m['kickoff_at'][:10], home=e['home_team'], away=e['away_team'],
                          ledger_score=e['predicted_score'], before=before, after=after, actual=m['score'], before_top=old, after_top=[x['score'] for x in p['top3']],
                          origin=audit.get('origin'), rule=audit.get('rule'), paired_books=audit.get('asian_books', [])))
    return dict(scope='retrospective_only', as_of=study['as_of'], pending=pending, abstain=abstain, all=metrics(pairs),
                early=metrics([r for r in pairs if r['date'] < '2026-12-06']),
                later=metrics([r for r in pairs if r['date'] >= '2026-12-06']), draw_window=draw, pairs=pairs)


if __name__ == '__main__':
    print(json.dumps(report(Path.cwd()), ensure_ascii=False, indent=2))
