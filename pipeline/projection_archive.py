"""Immutable pregame snapshots and leakage-resistant forecast evaluation."""
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def clean(value):
    if value is pd.NA or value is pd.NaT:
        return None
    if is_dataclass(value):
        return clean(asdict(value))
    if isinstance(value, dict):
        return {str(k): clean(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def capture(prepared, cfg, snapshot_id, showdown_payloads):
    from pipeline import notebook as nb
    root=Path(__file__).resolve().parents[1]
    files=sorted((root/'pipeline').glob('*.py'))+[root/'site/showdown-worker.js', root/'run_lineup.py']
    digest=hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(root)).encode());digest.update(path.read_bytes())
    rows=[]
    for row in prepared['players'].to_dict('records'):
        identity = row.get('Yahoo ID')
        key = ('yahoo:' + str(int(identity))) if pd.notna(identity) else (
            row['Team'] + ':' + nb.normalize_person_name(row['Name']))
        mean=float(row['Projected_FP']);cv=nb._calibrated_cv(row['Position'],row['Depth_Rank'])
        sigma=math.sqrt(math.log1p(cv*cv))
        quantile=lambda z: mean*math.exp(z*sigma-.5*sigma*sigma)
        rows.append(dict(game_id=str(row['Game ID']),player_key=key,player=row['Name'],
            team=row['Team'],position=row['Position'],kickoff_utc=row['Game Time'],
            expected_fp=mean,baseline_fp=row.get('Role_Adjusted_Baseline_FP'),
            p25=quantile(-.6744897501960817),p90=quantile(1.2815515655446004),
            source=row['Projection_Source'],salary=row['Salary'],
            contributors=row.get('Projection_Contributors'),
            market_fp=row.get('Market_FP'),market_quality=row.get('Market_Quality'),
            market_captured_utc=row.get('Market_Captured_UTC')))
    return clean(dict(schema=1,snapshot_id=snapshot_id,
        captured_utc=prepared.get('inputs_captured_utc',datetime.now(timezone.utc).isoformat()),
        code_sha256=digest.hexdigest(),settings=asdict(cfg),predictions=rows,
        projection_model=prepared.get('projection_model',{}),
        availability_removed=json.loads(prepared.get('availability_removed',pd.DataFrame()).to_json(orient='records',date_format='iso')),
        role_filters=dict(backup_qbs_removed=prepared.get('backup_qbs_removed',[]),
                          excluded=prepared.get('excluded',[])),
        showdown_models=showdown_payloads,
        raw_inputs=prepared.get('raw_inputs',{})))


def _bytes(value):
    return json.dumps(clean(value),sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def _immutable(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    try:
        with path.open('xb') as stream:
            stream.write(data)
    except FileExistsError:
        # Compare content, not compressed bytes: the same JSON gzips to
        # different bytes under different zlib builds (a runner image update),
        # and that must not fail a publish.
        existing=path.read_bytes()
        if existing!=data and gzip.decompress(existing)!=gzip.decompress(data):
            raise ValueError(f'Archive collision: {path.name}')


def write(snapshot, directory):
    """Deduplicate raw feeds by content hash, retaining every forecast snapshot."""
    directory=Path(directory)
    manifest=dict(snapshot)
    refs={}
    for name, payload in manifest.pop('raw_inputs',{}).items():
        raw=_bytes(payload);digest=hashlib.sha256(raw).hexdigest()
        relative=f'objects/{digest}.json.gz'
        _immutable(directory/relative,gzip.compress(raw,mtime=0))
        refs[name]=relative
    manifest['raw_input_refs']=refs
    raw=_bytes(manifest);digest=hashlib.sha256(raw).hexdigest()
    path=directory/'snapshots'/f'{digest}.json.gz'
    _immutable(path,gzip.compress(raw,mtime=0))
    return path


def load_exclusions(path):
    """Snapshot IDs that must never be graded, mapped to the reason (missing file: none)."""
    path=Path(path)
    if not path.exists(): return {}
    excluded=json.loads(path.read_text()).get('excluded') or {}
    if not isinstance(excluded,dict) or not all(str(r).strip() for r in excluded.values()):
        raise ValueError(f'{path}: "excluded" must map snapshot IDs to non-empty reasons')
    return {str(k):str(v) for k,v in excluded.items()}


def evaluate(snapshots, actuals, excluded=None):
    """One latest pregame forecast per game/player; no repeated-run pseudo-samples.

    Actuals need game_id, player_key, actual_fp, realized_at_utc. Identity matching
    is explicit; missing actuals never become zero. Manual overrides are excluded,
    as is every snapshot whose ID is in ``excluded``: its forecasts are dropped
    before selection, so an earlier valid forecast is graded in its place.
    """
    excluded=set(excluded or ())
    skipped=sorted({s['snapshot_id'] for s in snapshots if s.get('snapshot_id') in excluded})
    snapshots=[s for s in snapshots if s.get('snapshot_id') not in excluded]
    required={'game_id','player_key','actual_fp','realized_at_utc'}
    if not required <= set(actuals.columns):
        raise ValueError('Actuals need '+', '.join(sorted(required)))
    actuals=actuals.copy()
    actuals['game_id']=actuals.game_id.astype(str)
    if actuals.duplicated(['game_id','player_key']).any():
        raise ValueError('Duplicate actual game/player identities')
    lookup=actuals.set_index(['game_id','player_key']).to_dict('index')
    latest={};latest_market={};rejected=0
    for snapshot in snapshots:
        captured=pd.Timestamp(snapshot['captured_utc'])
        if captured.tzinfo is None: raise ValueError('Snapshot timestamp must include timezone')
        for row in snapshot['predictions']:
            kickoff=pd.Timestamp(row['kickoff_utc'])
            if kickoff.tzinfo is None: raise ValueError('Kickoff timestamp must include timezone')
            if captured>=kickoff or row['source']=='manual override':
                rejected+=1;continue
            key=(str(row['game_id']),row['player_key'])
            if key not in latest or captured>latest[key][0]: latest[key]=(captured,row)
            quality = row.get('market_quality')
            if row.get('market_fp') is None or quality not in {'good', 'fair', 'td-estimate'}:
                continue
            stamp = pd.Timestamp(row.get('market_captured_utc'))
            if stamp.tzinfo is None or not captured <= stamp < kickoff:
                continue
            previous = latest_market.get((key, quality == 'td-estimate'))
            if previous is None or stamp > previous[0]:
                latest_market[(key, quality == 'td-estimate')] = (stamp, row)
    pairs=[]
    for key,(_, row) in latest.items():
        actual=lookup.get(key)
        if actual is None: continue
        finished=pd.Timestamp(actual['realized_at_utc'])
        if finished.tzinfo is None or finished<=pd.Timestamp(row['kickoff_utc']):
            raise ValueError('Actual result timestamp must be after kickoff')
        value=float(actual['actual_fp'])
        if not math.isfinite(value): raise ValueError('Non-finite actual points')
        pairs.append((row,value))
    def metrics(items):
        if not items:return {'n':0}
        errors=np.array([row['expected_fp']-value for row,value in items])
        matched=[(row,value) for row,value in items if row.get('baseline_fp') is not None]
        result=dict(n=len(items),mae=float(np.abs(errors).mean()),
            rmse=float(np.sqrt(np.square(errors).mean())),bias=float(errors.mean()),
            below_p25=float(np.mean([value<row['p25'] for row,value in items])),
            below_p90=float(np.mean([value<row['p90'] for row,value in items])),
            zero_or_negative_rate=float(np.mean([value<=0 for _,value in items])),
            baseline_n=len(matched))
        if matched:
            result['baseline_mae']=float(np.mean([abs(row['baseline_fp']-v) for row,v in matched]))
            result['paired_model_mae']=float(np.mean([abs(row['expected_fp']-v) for row,v in matched]))
        return result
    market_pairs = [(row, float(lookup[key]['actual_fp'])) for (key, _), (_, row)
                    in latest_market.items() if key in lookup]
    direct = [(row, value) for row, value in market_pairs if row['market_quality'] != 'td-estimate']
    # Freeze the 50/50 challenger before this cohort plays. Use direct markets
    # and the same pre-kickoff paired forecasts as the historical comparison.
    forward_start = pd.Timestamp('2026-12-12T08:00:00Z')
    forward = [(row, value) for row, value in direct
               if pd.Timestamp(row['market_captured_utc']) >= forward_start]
    by_week = {}
    for row, value in forward:
        kickoff = pd.Timestamp(row['kickoff_utc']).tz_convert('America/Los_Angeles')
        tuesday = kickoff - pd.Timedelta(days=(kickoff.weekday() - 1) % 7)
        by_week.setdefault(tuesday.date().isoformat(), []).append((row, value))
    return dict(schema=1,market={
        'forward_test': {'start_utc': forward_start.isoformat(), 'estimate_type': 'direct',
                         'overall': market_metrics(forward),
                         'ranking': market_ranking(forward),
                         'decision': forward_decision(forward),
                         'by_week_start': {week: market_metrics(by_week[week])
                                           for week in sorted(by_week)}},
        'selection': 'latest paired pregame forecasts per player and game, within estimate type',
        'direct': market_metrics(direct),
        'three_source': market_metrics([(row, value) for row, value in direct
                                        if row.get('contributors') == 'Sleeper + ESPN + CBS']),
        'td_estimate': market_metrics([(row, value) for row, value in market_pairs
                                       if row['market_quality'] == 'td-estimate']),
    },selection='latest captured before kickoff; unique game/player',
        excluded_snapshots=skipped,rejected_postkickoff_or_manual=rejected,unmatched_predictions=len(latest)-len(pairs),
        overall=metrics(pairs),by_position={p:metrics([(r,v) for r,v in pairs if r['position']==p])
            for p in sorted({r['position'] for r,_ in pairs})},
        limitations=['Empirical evaluation of archived forecasts; does not refit weights.',
          'Nominal below-P25/P90 rates are 25%/90%; discrete scores can produce ties.'])



def market_metrics(pairs):
    if not pairs:
        return {'n': 0}
    projection, market, actual = np.array([
        (row['expected_fp'], row['market_fp'], value) for row, value in pairs
    ]).T
    return {'n': len(pairs), **{
        name: {'mae': float(np.abs(error).mean()), 'rmse': float(np.sqrt(np.square(error).mean())),
               'bias': float(error.mean())}
        for name, error in (('projection', projection - actual), ('market', market - actual),
                            ('blend_50_50', (projection + market) / 2 - actual))
    }}


# Written down before the forward test has data, so the result cannot move it.
FORWARD_RULE = {
    'min_games': 30,
    'adopt_blend_if': 'per-game Spearman gain over the published projection has a 95% '
                      'game-bootstrap interval above 0, and the MAE change interval lies '
                      'below +0.05 FP',
    'keep_projection_if': 'the Spearman gain interval lies below 0, or the MAE change '
                          'interval lies above 0',
    'otherwise': 'no detectable difference: keep the published projection',
}


def _spearman(x, y):
    x, y = pd.Series(x).rank(), pd.Series(y).rank()
    if x.std() == 0 or y.std() == 0:
        return float('nan')
    return float(np.corrcoef(x, y)[0, 1])


def _by_game(pairs, min_players=5):
    games = {}
    for row, value in pairs:
        games.setdefault(str(row['game_id']), []).append(
            (float(row['expected_fp']), float(row['market_fp']), float(value)))
    return {g: np.array(v) for g, v in games.items() if len(v) >= min_players}


def market_ranking(pairs, min_players=5):
    """Does the blend order players better within a game? Paired by game.

    Showdown pays for picking the right players in one game, so the score is
    each game's Spearman correlation with the actual points, and the error on
    that game's top fifth by the published projection (the same players for
    both forecasts, so the comparison does not select on the outcome).
    """
    games = _by_game(pairs, min_players)
    if not games:
        return {'games': 0}
    rows = []
    for values in games.values():
        projection, market, actual = values.T
        blend = (projection + market) / 2
        top = projection >= np.quantile(projection, .8)
        rows.append((_spearman(projection, actual), _spearman(blend, actual),
                     np.abs(projection - actual)[top].mean(), np.abs(blend - actual)[top].mean()))
    rows = np.array(rows, dtype=float)
    rows = rows[np.isfinite(rows).all(axis=1)]
    return {'games': int(len(rows)),
            'spearman': {'projection': float(rows[:, 0].mean()), 'blend_50_50': float(rows[:, 1].mean())},
            'top_fifth_mae': {'projection': float(rows[:, 2].mean()), 'blend_50_50': float(rows[:, 3].mean())}}


def _game_interval(games, statistic, resamples=2000, seed=356):
    keys = sorted(games)
    if len(keys) < 2:
        return None
    random = np.random.default_rng(seed)
    values = [statistic([games[keys[i]] for i in random.integers(0, len(keys), len(keys))])
              for _ in range(resamples)]
    values = np.array([v for v in values if np.isfinite(v)])
    return [float(np.quantile(values, .025)), float(np.quantile(values, .975))]


def forward_decision(pairs):
    """Apply FORWARD_RULE to the forward pairs; game-clustered intervals."""
    games = _by_game(pairs)
    out = {'rule': FORWARD_RULE, 'games': len(games)}
    if len(games) < FORWARD_RULE['min_games']:
        return {**out, 'decision': 'insufficient_games'}

    def spearman_gain(sample):
        gains = [_spearman((v[:, 0] + v[:, 1]) / 2, v[:, 2]) - _spearman(v[:, 0], v[:, 2]) for v in sample]
        return float(np.nanmean(gains))

    def mae_change(sample):
        v = np.vstack(sample)
        return float(np.abs((v[:, 0] + v[:, 1]) / 2 - v[:, 2]).mean() - np.abs(v[:, 0] - v[:, 2]).mean())

    gain, mae = _game_interval(games, spearman_gain), _game_interval(games, mae_change)
    if gain[0] > 0 and mae[1] < .05:
        decision = 'adopt_blend'
    elif gain[1] < 0 or mae[0] > 0:
        decision = 'keep_projection'
    else:
        decision = 'no_difference'
    return {**out, 'spearman_gain_ci': gain, 'mae_change_ci': mae, 'decision': decision}
