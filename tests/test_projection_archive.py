from copy import deepcopy
import gzip
import json
from pathlib import Path
import tempfile
import unittest
import pandas as pd
from pipeline import projection_archive as archive
from pipeline import notebook as nb


def snapshot(captured='2026-09-13T16:00:00Z',mean=10):
    return dict(snapshot_id='run',captured_utc=captured,predictions=[dict(
        game_id='g',player_key='yahoo:1',player='Example',position='WR',
        kickoff_utc='2026-09-13T17:00:00Z',expected_fp=mean,baseline_fp=8,
        source='salary regression',p25=5,p90=15)],raw_inputs={'yahoo':{'players':[1]}})


class ProjectionArchiveTests(unittest.TestCase):
    def test_capture_preserves_role_exclusions_and_sleeper_inputs(self):
        player=dict(Name='Example',Team='KC',Position='WR',Depth_Rank=1,
                    **{'Yahoo ID':1,'Game ID':'g','Game Time':'2026-09-13T17:00:00Z'},
                    Projected_FP=10.,Projection_Source='Sleeper',Salary=20.)
        prepared=dict(players=pd.DataFrame([player]),backup_qbs_removed=['Backup'],excluded=['Bench'],
                      raw_inputs={'sleeper_players':{'p':{'fantasy_positions':['WR']}}})
        got=archive.capture(prepared,nb.CFG,'test',[])
        self.assertEqual(got['role_filters'],dict(backup_qbs_removed=['Backup'],excluded=['Bench']))
        self.assertIn('sleeper_players',got['raw_inputs'])

    def actuals(self):
        return pd.DataFrame([dict(game_id='g',player_key='yahoo:1',actual_fp=12,
            realized_at_utc='2026-09-13T21:00:00Z')])

    def test_snapshots_are_immutable_and_raw_inputs_deduplicate(self):
        with tempfile.TemporaryDirectory() as directory:
            first=archive.write(snapshot(),directory)
            self.assertEqual(first,archive.write(snapshot(),directory))
            second=archive.write(snapshot('2026-09-13T16:30:00Z'),directory)
            self.assertNotEqual(first,second)
            self.assertEqual(len(list((Path(directory)/'objects').glob('*.gz'))),1)
            self.assertIn('raw_input_refs',json.loads(gzip.decompress(first.read_bytes())))

    def test_latest_pregame_forecast_is_graded_once(self):
        report=archive.evaluate([snapshot(mean=1),snapshot('2026-09-13T16:30:00Z',11),
            snapshot('2026-09-13T18:00:00Z',12)],self.actuals())
        self.assertEqual(report['overall']['n'],1)
        self.assertEqual(report['overall']['mae'],1)
        self.assertEqual(report['overall']['baseline_mae'],4)
        self.assertEqual(report['rejected_postkickoff_or_manual'],1)

    def test_market_pairs_use_the_same_pregame_capture_and_exclude_postkickoff_props(self):
        def priced(captured, mean, marketstamp, market=14, quality="good"):
            data = snapshot(captured, mean)
            data["predictions"][0].update(
                market_fp=market, market_quality=quality, market_captured_utc=marketstamp,
                contributors="Sleeper + ESPN + CBS")
            return data

        capture = priced("2026-09-13T16:00:00Z", 10, "2026-09-13T16:05:00Z")
        too_late = priced("2026-09-13T16:30:00Z", 30, "2026-09-13T17:00:00Z", market=25)
        estimate = priced("2026-09-13T16:40:00Z", 20, "2026-09-13T16:45:00Z", quality="td-estimate")
        result = archive.evaluate([capture, too_late, estimate], self.actuals())["market"]
        self.assertEqual(result["direct"]["n"], 1)
        self.assertEqual(result["direct"]["projection"]["mae"], 2)
        self.assertEqual(result["direct"]["market"]["mae"], 2)
        self.assertEqual(result["direct"]["blend_50_50"]["mae"], 0)
        self.assertEqual(result["three_source"]["n"], 1)
        self.assertEqual(result["td_estimate"]["n"], 1)
        self.assertEqual(result["forward_test"]["overall"], {"n": 0})

    def test_forward_market_is_paired_by_kickoff_week(self):
        data = snapshot("2026-12-12T08:00:00Z")
        data["predictions"][0].update(kickoff_utc="2026-12-14T01:20:00Z",
            market_captured_utc="2026-12-12T08:05:00Z", market_quality="good", market_fp=14)
        actuals = self.actuals().assign(realized_at_utc="2026-12-14T05:00:00Z")
        result = archive.evaluate([data], actuals)["market"]["forward_test"]
        self.assertEqual(result["overall"]["blend_50_50"]["mae"], 0)
        self.assertEqual(result["by_week_start"], {"2026-12-08": result["overall"]})

    def test_unmatched_actuals_are_not_assumed_zero(self):
        report=archive.evaluate([snapshot()],self.actuals().iloc[:0])
        self.assertEqual(report['overall']['n'],0)
        self.assertEqual(report['unmatched_predictions'],1)

    def test_duplicate_results_and_premature_outcomes_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            archive.evaluate([snapshot()],pd.concat([self.actuals(),self.actuals()]))
        actual=self.actuals();actual['realized_at_utc']='2026-09-13T16:00:00Z'
        with self.assertRaisesRegex(ValueError,'after kickoff'):
            archive.evaluate([snapshot()],actual)


    def test_excluded_snapshot_falls_back_to_the_earlier_pregame_forecast(self):
        early=snapshot(mean=11);bad=snapshot('2026-09-13T16:30:00Z',40)
        early['snapshot_id'],bad['snapshot_id']='early','bad'
        report=archive.evaluate([early,bad],self.actuals(),excluded={'bad':'wrong week'})
        self.assertEqual(report['overall']['mae'],1)
        self.assertEqual(report['excluded_snapshots'],['bad'])

    def test_committed_exclusions_name_the_mixed_week_snapshot(self):
        path=Path(__file__).resolve().parents[1]/'site/data/projection_archive/excluded_snapshots.json'
        excluded=archive.load_exclusions(path)
        self.assertIn('2026-11-23T19:06:57Z',excluded)
        self.assertEqual(archive.load_exclusions(path.with_name('missing.json')),{})
        ids={json.loads(gzip.decompress(p.read_bytes()))['snapshot_id']
             for p in (path.parent/'snapshots').glob('*.json.gz')}
        self.assertLessEqual(set(excluded),ids)  # no typo'd IDs silently excluding nothing


class ForwardMarketDecisionTests(unittest.TestCase):
    """The forward 50/50 test decides by a rule fixed before the data."""

    @staticmethod
    def pairs(games, market_noise, seed=1):
        import numpy as np
        random = np.random.default_rng(seed)
        out = []
        for g in range(games):
            truth = random.uniform(0, 20, 10)
            actual = truth + random.normal(0, 2, 10)
            projection = truth + random.normal(0, 6, 10)       # a noisy projection
            market = truth + random.normal(0, market_noise, 10)
            out += [({'game_id': f'g{g}', 'expected_fp': p, 'market_fp': m}, a)
                    for p, m, a in zip(projection, market, actual)]
        return out

    def test_too_few_games_decides_nothing(self):
        result = archive.forward_decision(self.pairs(29, 1))
        self.assertEqual(result['decision'], 'insufficient_games')
        self.assertEqual(result['rule']['min_games'], 30)

    def test_a_sharper_market_is_adopted_and_a_worse_one_is_not(self):
        self.assertEqual(archive.forward_decision(self.pairs(40, 1))['decision'], 'adopt_blend')
        self.assertEqual(archive.forward_decision(self.pairs(40, 30))['decision'], 'keep_projection')

    def test_ranking_is_paired_by_game_on_the_same_top_fifth(self):
        result = archive.market_ranking(self.pairs(12, 1))
        self.assertEqual(result['games'], 12)
        self.assertGreater(result['spearman']['blend_50_50'], result['spearman']['projection'])
        self.assertLess(result['top_fifth_mae']['blend_50_50'], result['top_fifth_mae']['projection'])
        self.assertEqual(archive.market_ranking([])['games'], 0)
