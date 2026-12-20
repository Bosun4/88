"""Presentation preferences only. Never feed these fields back into selection or settlement."""
import math
import os


def _edge(pred):
    """Return a direction probability difference in fractions, or None for insufficient inputs."""
    if pred.get('probabilities_available') is False:
        return None
    sides = ('home', 'draw', 'away')
    direction = pred.get('final_direction')
    probs = pred.get('direction_probs')
    quotes = (pred.get('market_quotes') or {}).get('result') or pred.get('result_odds')
    if direction not in sides or not isinstance(probs, dict) or not isinstance(quotes, dict):
        return None
    values = [probs.get(k) for k in sides]
    odds = [quotes.get(k) for k in sides]
    if not all(type(v) in (int, float) and math.isfinite(v) for v in values + odds):
        return None
    if min(values) < 0 or min(odds) <= 1:
        return None
    scale = 1 if max(values) <= 1 else 100
    if not math.isclose(sum(values), scale, abs_tol=1e-6):
        return None
    implied = (1 / quotes[direction]) / sum(1 / v for v in odds)
    return round(probs[direction] / scale - implied, 6)


def apply_display_policy(pred):
    for key in ('primary_signal', 'score_display', 'edge_vs_market'):
        pred.pop(key, None)
    if os.getenv('TIERED_DISPLAY_ENABLED', 'true').strip().lower() in ('0','false','off','no'):
        return pred
    rec = pred.get('recommendation') or {}
    tier = rec.get('tier') or pred.get('recommendation_tier')
    signal = 'direction'
    if not pred.get('is_abstain') and pred.get('predicted_score'):
        if tier in ('S','A') and rec.get('is_recommended') is True and pred.get('recommend_gate_pass', True):
            signal = 'score'
        elif tier == 'B' and os.getenv('B_PRIMARY_SIGNAL', '').strip().lower() == 'handicap':
            paths = pred.get('candidate_market_paths') or []
            if (type((pred.get('linked_markets') or {}).get('home_handicap')) is int and
                    any(isinstance(p, dict) and p.get('score') == pred['predicted_score'] and
                        p.get('handicap') in ('home_cover','draw','away_cover') for p in paths)):
                signal = 'handicap'
    pred.update(primary_signal=signal, score_display=signal == 'score', edge_vs_market=_edge(pred))
    return pred
