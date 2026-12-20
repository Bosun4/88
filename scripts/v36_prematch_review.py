"""Reproduce the 21 Dec prematch check from frozen answers, without results or API calls."""
import json
import sys
from copy import deepcopy

from forward_ledger.ledger import read_verified_entries
from scripts.evidence_replay import ROOT, read
from scripts.fixture_identity import parse_time, kickoff_time
from scripts.linked_markets import prior_quotes, verified_observations
from scripts.review_v36 import frozen, identity
from scripts.score_transition import _proposals

SNAPSHOT = 'data/snapshots/2026-12-21_today_morning_20261221_034258.json'
SUPPLEMENT = 'reports/v36-context-2026-12-21.json'
AS_OF = parse_time('2026-12-20T19:47:44.088955+00:00')


def compare():
    sys.path.insert(0, str(ROOT / 'scripts'))
    entries = read_verified_entries(ROOT / 'data/forward_ledger.jsonl')
    games = [g for f in sorted((ROOT / 'reports').glob('market-comparison-*.json')) for g in read(f)]
    observed = verified_observations(entries, games + read('data/forward_review.json')['games'])
    history = prior_quotes(entries)
    source = read(SNAPSHOT)
    extra = read(SUPPLEMENT)
    assert len({identity(x) for x in extra}) == len(extra) == 3
    checks = []
    for row in source['matches']['today']:
        assert parse_time(row['analysis_cutoff']) <= parse_time(source['published_at']) < AS_OF < kickoff_time(row)
        old = row['prediction']
        items, _ = _proposals(old, old['top3'])
        before = old['score_scenarios']['transition_review']
        same = frozen(row, history, observed, '36')
        packet = next((x for x in extra if identity(x) == identity(row)), None)
        new = same
        if packet:
            updated = deepcopy(row)
            for side in ('home', 'away'):
                for m in packet['recent_form'][side]['matches']:
                    stamp = parse_time(m['captured_at'])
                    assert parse_time(source['published_at']) < stamp <= AS_OF and kickoff_time(m) < stamp
            for key in ('espn_ids', 'recent_form', 'next_schedule', 'espn_standings'):
                updated[key] = deepcopy(packet[key])
            updated['analysis_cutoff'] = AS_OF.isoformat()
            new = frozen(updated, history, observed, '36')
        context = new['adaptive_lines']['context']
        checks.append(dict(home=row['home_team'], away=row['away_team'], first=old['predicted_score'],
                           restored=sorted(set(before['excluded']).intersection(items)),
                           revised=same['predicted_score'], with_context=new['predicted_score'],
                           venue_n=[context['teams'][k]['venue_30']['n'] for k in ('home','away')],
                           gate=new['recommend_gate_pass'], reason=new['score_scenarios']['transition_review']['reason']))
    return checks


if __name__ == '__main__':
    print(json.dumps(compare(), ensure_ascii=False, indent=2))
