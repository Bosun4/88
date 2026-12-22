"""Sparse same-competition context from earlier verified locks, never a full team history."""
from collections import defaultdict
from datetime import timedelta

from .fixture_identity import fixture_key, kickoff_time, parse_time
from .metrics_ledger import normalize_score
from .research_data import valid_url


def form_index(entries, observations):
    """Observations have passed verified_observations; filter by time per target below."""
    result = defaultdict(list)
    for entry in entries:
        key = entry.get('entry_sha256')
        past = entry.get('prediction_snapshot') or {}
        at = kickoff_time(past)
        locked = parse_time(entry.get('locked_at_utc'))
        if (not entry.get('strict_forward') or not key or not observations.get(key)
                or not locked or not at or locked >= at or not past.get('league') or not past.get('source')):
            continue
        for side in ('home', 'away'):
            name = past.get(side + '_team')
            if name and past.get('home_team') != past.get('away_team'):
                result[(past['source'], past['league'], name)].append((past, side, at, key, observations[key]))
    return result


def known_form(match, index, cutoff):
    """Exact names, same feed and league, no conflicting IDs, last 90 days. Keep venue explicit."""
    start = kickoff_time(match)
    if not start or cutoff >= start:
        return {}
    result = {}
    for side in ('home', 'away'):
        name = match.get(side + '_team')
        identity = (match.get('source'), match.get('league'), name)
        selected, conflicts, team_ids = {}, set(), set()
        for past, where, when, key, observations in index.get(identity, ()):
            if (not cutoff - timedelta(days=90) <= when < cutoff or fixture_key(past) == fixture_key(match)
                    or any(match.get(k) and past.get(k) and str(match[k]) != str(past[k]) for k in ('season','league_id'))):
                continue
            seen = [(ts, s) for ts, s in observations if when + timedelta(minutes=90) <= ts < cutoff]
            if not seen:
                continue
            team_id = past.get(where + '_id')
            if team_id:
                team_ids.add(str(team_id))
            if when in selected or len({s for _, s in seen}) != 1:
                conflicts.add(when)
                continue
            observed, score = min(seen)
            opponent = past.get('away_team' if where == 'home' else 'home_team')
            if not opponent or not normalize_score(score):
                continue
            goals = list(map(int, score.split('-')))
            if where == 'away':
                goals.reverse()
            selected[when] = dict(kickoff_at=when.isoformat(), observed_at=observed.isoformat(),
                venue=where, opponent=opponent, goals_for=goals[0], goals_against=goals[1], lock_hash=key)
        if match.get(side + '_id'):
            team_ids.add(str(match[side + '_id']))
        if len(team_ids) > 1:
            continue
        rows = [selected[when] for when in sorted(selected, reverse=True) if when not in conflicts][:5]
        if rows:
            result[side] = dict(team=name, matches=rows)
    if not result:
        return {}
    return dict(source=match['source'], league=match['league'], as_of=cutoff.isoformat(), teams=result,
                source_url='https://github.com/Bosun4/88/tree/main/reports')


def validated_form(match):
    packet = match.get('known_form') or {}
    if not isinstance(packet, dict):
        return {}
    at, until, start = parse_time(packet.get('as_of')), parse_time(match.get('analysis_cutoff')), kickoff_time(match)
    if (not at or not until or not start or not at <= until < start or not valid_url(packet.get('source_url'))
            or not all(match.get(k) and match[k] == packet.get(k) for k in ('league', 'source'))):
        return {}
    if not isinstance(packet.get('teams'), dict):
        return {}
    result = {}
    for side in ('home', 'away'):
        if ((match.get('recent_form') or {}).get(side) or {}).get('matches'):
            continue
        team = (packet.get('teams') or {}).get(side) or {}
        if (not isinstance(team, dict) or team.get('team') != match.get(side + '_team')
                or not isinstance(team.get('matches'), list)):
            continue
        rows = []
        for row in team['matches'][:5]:
            if not isinstance(row, dict):
                continue
            when, obs = parse_time(row.get('kickoff_at')), parse_time(row.get('observed_at'))
            if (when and obs and until-timedelta(days=90) <= when and when+timedelta(minutes=90) <= obs < at
                    and row.get('venue') in ('home', 'away') and row.get('opponent') and row.get('lock_hash')
                    and all(type(row.get(k)) is int and row[k] >= 0 for k in ('goals_for','goals_against'))):
                rows.append({k:row[k] for k in ('kickoff_at','observed_at','venue','opponent','goals_for','goals_against','lock_hash')})
        if rows:
            result[side] = rows
    if not result:
        return {}
    return dict(teams=result, source_url=packet['source_url'], as_of=packet['as_of'],
                scope='近90天同源同赛事已核实片段，最多五场，非完整近五场；不计入近30天同场地分母。')
