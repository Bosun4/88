"""Reproduce the Dec 23 audit offline: python -m scripts.review_v37. Never writes the ledger."""
from collections import Counter
import json
import sys

from forward_ledger.ledger import read_verified_entries
from forward_ledger.scenarios import count_paths, path_counters
from scripts.evidence_replay import ROOT, read, replay
from scripts.fixture_identity import parse_time, kickoff_time
from scripts.goal_peaks import curve
from scripts.known_form import form_index, known_form
from scripts.linked_markets import prior_quotes, verified_observations
from scripts.research_data import markets, handicap_value
from scripts.review_v36 import metrics, ranked
from scripts.score_paths import interval, price_range, screen
from scripts.score_watch import total

END = parse_time('2026-12-22T19:43:42.018665Z')
SPLIT = parse_time('2026-12-01T00:00:00Z')
SOURCE = 'reports/market-comparison-2026-12-23.json'


def compare(rows):
    result = Counter()
    for x in rows:
        original, actual = x['published'][0], x['actual']
        old, new = interval(original) == interval(actual), x['range'] == interval(actual)
        result['n'] += 1
        result['original'] += old
        result['market'] += new
        result['gained'] += new and not old
        result['lost'] += old and not new
        result['always_middle'] += interval(actual) == '3-4'
        result['high'] += total(actual) >= 4
        result['above'] += total(actual) >= 4 and total(actual) > max(map(total, x['published'] + x['risk']))
        result['seven'] += total(actual) >= 7
        result['above7'] += total(actual) >= 7 and total(actual) > max(map(total, x['published'] + x['risk']))
        result['detected'] += total(original) >= 4 and total(actual) >= 4
        result['covered'] += actual in x['published'] + x['risk']
        # Negative control: replace at most one two-sided risk with both teams +1.
        options = [s for s in x['risk'] if min(map(int, s.split('-'))) and total(s) < 7]
        if x['screen'] == 'linked':
            result['alert'] += 1
            result['true_alert'] += total(actual) >= 4
            if options:
                displaced = max(options, key=total)
                substitute = '-'.join(str(int(z)+1) for z in displaced.split('-'))
                if substitute not in x['published'] + x['risk']:
                    result['swap'] += 1
                    result['swap_won'] += actual == substitute
                    result['swap_lost'] += actual == displaced
    return dict(result)


def partition(rows):
    return {'full': compare(rows), 'early': compare([x for x in rows if parse_time(x['kickoff']) < SPLIT]),
            'late': compare([x for x in rows if parse_time(x['kickoff']) >= SPLIT])}


def report():
    sys.path.insert(0, str(ROOT/'scripts'))
    entries = [e for e in read_verified_entries(ROOT/'data/forward_ledger.jsonl')
               if e.get('strict_forward') and parse_time(e['locked_at_utc']) <= END]
    games = [g for f in sorted((ROOT/'reports').glob('market-comparison-*.json')) for g in read(f)]
    games += read('data/forward_review.json')['games']
    obs = verified_observations(entries, games)
    history, forms = prior_quotes(entries), form_index(entries, obs)
    study = {x['id'] for x in read('assets/review-v36.json')['historical']}
    supplement = {g['lock_hash']:g for g in read(SOURCE)}
    published, pairs, skipped, seen = [], [], Counter(), set()
    frozen = path_counters()
    for entry in entries:
        raw = entry['prediction_snapshot']
        old = raw['prediction']
        key, start = entry['entry_sha256'], kickoff_time(raw)
        assert parse_time(entry['locked_at_utc']) < start and entry['fixture_key'] not in seen
        seen.add(entry['fixture_key'])
        if entry['is_abstain']:
            skipped['abstain'] += 1
            continue
        scores = {s for ts, s in obs.get(key, ()) if ts <= END}
        if len(scores) != 1:
            skipped['unsettled'] += 1
            continue
        top, risk = ranked(old, False)
        if not top or top[0] != entry['predicted_score']:
            skipped['unpaired'] += 1
            continue
        prices = markets(raw)['total_goals']
        shape = curve(prices)
        if not shape:
            skipped['price_gap'] += 1
            continue
        label = price_range(shape['mass'])['label']
        line = handicap_value(raw.get('give_ball'))
        row = dict(id=key, home=raw['home_team'], away=raw['away_team'], kickoff=raw['kickoff_at'],
                   line=line, published=top, risk=risk, screen=screen(prices), range=label)
        cutoff = parse_time(raw.get('analysis_cutoff'))
        if key in study:
            published.append(dict(row, actual=next(iter(scores))))
        if not cutoff or not ((old.get('role_reports') or {}).get('final') or {}).get('report'):
            skipped['no_frozen_panel'] += 1
            continue
        assert parse_time(raw['captured_at']) <= cutoff <= parse_time(entry['locked_at_utc'])
        # Both branches rebuild the same prematch view. Never inject an actual score into raw.
        x = dict(raw, known_form=known_form(raw, forms, cutoff))
        before, after = [replay(x, history, obs, policy='score-first-v'+v) for v in ('36','37')]
        a, b = ranked(before, False), ranked(after, False)
        assert a[0] and b[0] and len(b[0]) <= 3 and len(b[1]) <= 3
        assert before['gpt_score'] == after['gpt_score'] == old['role_reports']['final']['report']['predicted_score']
        assert after['goal_pressure']['goal_range']['label'] == label
        actual = scores.pop()
        count_paths(frozen, after, actual, line)
        review = after['path_review']
        row.update(actual=actual, v36=a[0], v37=b[0], before_risk=a[1], after_risk=b[1],
                   gpt=after['gpt_score'], cutoff=raw['analysis_cutoff'], ceiling=review['ceiling'],
                   gap=review['tail_gap'], conflict=review['range_conflict'], opposing=review['opposing'],
                   fragment={k:len(v) for k,v in (after.get('known_form') or {}).get('teams', {}).items()})
        if key in supplement:
            row.update(source_url=supplement[key]['source_url'], half=supplement[key]['half_time_score'])
        pairs.append(row)
    assert len(published) == len(study) and frozen['settled'] == len(pairs)
    assert set(supplement) <= {x['id'] for x in pairs}
    return dict(scope='frozen_referee_replay', as_of=END.isoformat(), split=SPLIT.isoformat(),
        strict=len(entries), excluded=dict(skipped), original_ranks=partition(published),
        paired={k:metrics(pairs, k) for k in ('published','v36','v37')},
        frozen=frozen, range_conflicts=sum(x['conflict'] for x in pairs),
        form_added=sum(bool(x['fragment']) for x in pairs),
        main_changed=sum(x['v36'][0]!=x['v37'][0] for x in pairs),
        risk_changed=sum(x['before_risk']!=x['after_risk'] for x in pairs),
        rows=pairs)


if __name__ == '__main__':
    data = report()
    (ROOT/'assets/review-v37.json').write_text(json.dumps(data, ensure_ascii=False, allow_nan=False,
        separators=(',',':'))+chr(10), 'utf8', newline=chr(10))
    print(json.dumps({k:v for k,v in data.items() if k!='rows'},ensure_ascii=False))
