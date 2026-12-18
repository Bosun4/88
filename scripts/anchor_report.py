"""Reproduce the rolling sample and a separate cutoff-only replay. No network or AI."""
import json
from pathlib import Path
from copy import deepcopy
from scripts.linked_markets import prior_quotes, verified_observations
from scripts.adaptive_lines import rolling, apply_lines, build_lines
from scripts.league_context import build_league_context
from scripts.fixture_identity import parse_time, kickoff_time
from scripts.research_data import markets, sourced_evidence
from scripts.joint_refine import apply_joint_refine
from forward_ledger.ledger import read_verified_entries


def report(root):
    def read(filename):
        return json.loads((root/filename).read_bytes())
    entries = read_verified_entries(root/'data/forward_ledger.jsonl')
    review = read('data/forward_review.json')
    history = prior_quotes(entries)
    evidence = [g for f in sorted((root/'reports').glob('market-comparison-*.json')) for g in json.loads(f.read_bytes())]
    observations = verified_observations(entries, evidence+review['games'])
    sample = rolling({'source':'wencai'}, history, observations, parse_time(review['as_of']))
    sample.pop('goal_ladder', None)  # Preserve the archived v31 report schema.
    cases = []
    for e in entries:
        raw = e['prediction_snapshot']
        if raw.get('match_id') != 'wencai:52326' or raw.get('home_team') != '摩纳哥' or not e['strict_forward']:
            continue
        row = sourced_evidence(raw)
        cutoff = parse_time(row['analysis_cutoff'])
        assert cutoff <= parse_time(e['locked_at_utc']) < kickoff_time(row)
        row['adaptive_history'] = rolling(row, history, observations, cutoff)
        quotes = markets(row)
        pred = deepcopy(row['prediction'])
        trial = pred['adaptive_lines'] = build_lines(row, quotes, build_league_context(row))
        apply_joint_refine(pred, {'market_quotes':quotes,'give_ball':row['give_ball']})
        apply_lines(pred)
        settled = next(g for g in review['games'] if g['lock_hash']==e['entry_sha256'])
        cases.append({'id':row['match_id'],'locked_at':e['locked_at_utc'], 'cutoff':row['analysis_cutoff'],
                      'before':[v['score'] for v in raw['prediction']['top3']],
                      'after':[v['score'] for v in pred['top3']], 'matrix':pred['joint_matrix_audit']['matrix_top_scores'][:5],
                      'handicap':row['give_ball'], 'totals':quotes['total_goals'], 'team_table':trial['context']['table'],
                      'six':next(x for x in trial['paths']['deep'] if x['score']=='6-0'),
                      'actual':settled['actual_score'], 'observed_at':settled['observed_at'], 'source':settled['source_url']})
    assert len(cases) == 1
    return {'scope':'retrospective_price_research','history':sample,'monaco':cases[0]}


if __name__ == '__main__':
    print(json.dumps(report(Path.cwd()),ensure_ascii=False,indent=2))
