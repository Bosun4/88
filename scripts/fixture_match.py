"""Provider-scoped matching for enrichment only; settlement always uses strict identity."""
from difflib import SequenceMatcher
import re
import unicodedata

from scripts.fixture_identity import parse_time
from scripts.international import ALIASES, CLUB_ALIASES
from scripts.team_names import TEAM_NAME_MAPPING


def _normal(name):
    text = unicodedata.normalize('NFKD', str(name or '').casefold())
    return ' '.join(re.findall(r'[^\W_]+', ''.join(c for c in text if not unicodedata.combining(c))))


def _group(name):
    return re.findall(r'\b(?:u ?\d{1,2}|women|ladies|w|femeni|ii|iii|b|reserves?|youth|academy)\b|女足|青年|二队|\d+', name)


def _similarity(label, name, national):
    if not isinstance(label, str) or not isinstance(name, str):
        return 0.0
    observed = _normal(name)
    forms = {label, TEAM_NAME_MAPPING.get(label), national.get(label),
             *ALIASES.get(label, ()), *CLUB_ALIASES.get(label, ())}
    choices = {_normal(value) for value in forms if value}
    if observed and observed in choices:
        return 1.0
    # Never match a senior team to an age group/reserve side, or guess short abbreviations.
    return max((SequenceMatcher(None, alias, observed, autojunk=False).ratio() for alias in choices
                if min(len(alias), len(observed)) >= 6 and _group(alias) == _group(observed)), default=0.0)


def match_fixture(match, rows, league_id, kickoff, provider_id, national):
    sides = ('home', 'away')
    comparisons, eligible = [], []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or not all(isinstance(row.get(k), dict) for k in ('fixture','league','teams')):
            continue
        fixture, league, teams = row['fixture'], row['league'], row['teams']
        if not all(isinstance(teams.get(s), dict) for s in sides):
            continue
        fid = fixture.get('id')
        if provider_id and str(fid) != provider_id:
            continue
        if not fid or league.get('id') != league_id or parse_time(fixture.get('date')) != kickoff:
            continue
        ids = [str(teams[s].get('id') or '') for s in sides]
        if (not all(ids) or ids[0] == ids[1] or any(match.get(s+'_id') and
                str(match[s+'_id']) != ids[i] for i,s in enumerate(sides))):
            continue
        sims = {s: _similarity(match.get(s+'_team'), teams[s].get('name'), national) for s in sides}
        comparisons.append(dict(fixture_id=fid, **{s:round(v,4) for s,v in sims.items()}))
        # A cached ID still needs corroboration; unknown translations require both team IDs.
        confirmed_ids = provider_id and all(match.get(s+'_id') for s in sides)
        if min(sims.values()) == 1 or confirmed_ids:
            eligible.append(('fixture_id' if provider_id else 'exact', row))
        elif min(sims.values()) >= .90 and max(sims.values()) == 1:
            eligible.append(('fixture_id' if provider_id else 'fuzzy', row))
    exact = [pair for pair in eligible if pair[0] != 'fuzzy']
    hits = exact or eligible
    report = dict(match_method='unmatched', candidates=len(hits), candidate_similarities=comparisons,
                  status='fixture_not_uniquely_matched')
    if len(hits) != 1:
        report['reason'] = ('ambiguous' if hits else 'name_mismatch' if comparisons else
                            'fixture_id_conflict' if provider_id else 'no_compatible_fixture')
        return None, report
    method, row = hits[0]
    season = row['league'].get('season')
    if not season or match.get('season') and str(match['season']) != str(season):
        report['reason'] = report['status'] = 'season_conflict' if season else 'season_missing'
        return None, report
    report.update(match_method=method, status='matched', fixture_id=row['fixture']['id'])
    return row, report
