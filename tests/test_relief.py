import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pyproj import Transformer
from shapely.geometry import box, mapping

from modules.imagery import relief
from modules.imagery.tiles import tile_transform
from pipelines.precompute import main as run_pipeline
from pipelines.parallel import PartRecorder, block, merge_parts
from pipelines.precompute_relief import ReliefLayer, redecide_layer
from pipelines.precompute_roofs import ReliefRoofs


class ReliefTests(unittest.TestCase):
    def test_sweep_fit_recovers_the_lean_of_a_building_body(self):
        footprint = np.zeros((300, 300), bool)
        footprint[150:170, 80:200] = True
        body = footprint.copy()
        for t in range(61):
            body |= relief.shift_array(footprint, -t // 4, -t)
        iou, dx, dy, _ = relief.fit_sweep(footprint, [body], 80)
        self.assertGreater(iou, 0.9)
        self.assertLessEqual(abs(dx + 15), 3)
        self.assertLessEqual(abs(dy + 60), 3)

    def test_nadir_fit_tells_base_footprints_from_roof_footprints(self):
        rng = np.random.default_rng(1)
        nadir, scale = np.array([100.0, -500.0]), 0.3 / 600
        votes, truth = [], []
        for i in range(12):
            position, height = rng.uniform(-200, 200, 2), rng.uniform(40, 70)
            sign = -1 if i % 3 == 0 else 1   # a third of the footprints traced on roofs
            lean = scale * height * (position - nadir)
            votes.append((tuple(position), tuple(sign * lean + rng.normal(0, 0.5, 2)), 0.7, height))
            truth.append(sign)
        fit = relief.fit_nadir(votes, (0.0, 0.0))
        self.assertLess(np.hypot(*(np.array(fit[0]) - nadir)), 120)
        self.assertEqual([relief.lean_sign(v[1], v[0], v[3], fit) for v in votes], truth)
        self.assertIsNone(relief.fit_nadir(votes[:3], (0.0, 0.0)))

    def test_roofs_follow_the_relief_layer_and_keep_its_shift(self):
        x, y = 446793, 207630
        affine = tile_transform(x, y)
        to_wgs = Transformer.from_crs(3857, 4326, always_xy=True).transform
        west, south = to_wgs(*(affine * (100, 140)))
        east, north = to_wgs(*(affine * (160, 120)))
        properties = {'key': 'a:1', 'heightM': 60, 'heightSource': 'floors', 'relief': [0.00001, 0.00002],
                      'shiftPx': [-5, -30], 'shiftM': [-1.2, 7.3], 'reliefMethod': 'base-footprint', 'iou': 0.7}
        layer = {'type': 'FeatureCollection', 'features': [{'type': 'Feature', 'geometry': mapping(box(west, south, east, north)), 'properties': properties}]}

        class FakeModel:
            def roof_at(self, image, affine, geometry, shift, latitude):
                self.shift = shift
                mask = np.zeros((60, 100), bool)
                mask[10:30, 20:80] = True
                return mask, (0, 0)

        model = FakeModel()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'tiles').mkdir()
            (root/'tiles'/f'{x}_{y}.geojson').write_text(json.dumps(layer), encoding='utf-8')
            roofs = ReliefRoofs(model, lambda tx, ty: np.zeros((256, 256, 3), np.uint8), root)
            result = roofs.tile_features(x, y, 35.0)
            with self.assertRaises(ValueError):
                roofs.buildings(x + 1, y)
        self.assertEqual(model.shift, (-5, -30))
        self.assertEqual(len(result['features']), 1)
        saved = result['features'][0]['properties']
        self.assertEqual(saved['relief'], [0.00001, 0.00002])
        self.assertEqual(saved['reliefMethod'], 'base-footprint')
        self.assertNotIn('key', saved)

    def test_low_buildings_are_not_measured_and_do_not_vote(self):
        class NoModel:
            def measure_lean(self, *args):
                raise AssertionError('low buildings must not run SAM')

        layer = ReliefLayer(NoModel(), None, {
            # measured by an earlier run: a one-storey building whose fit hit the search bound
            'old': {'centre': [0, 0], 'height': 3.3, 'iou': 0.9, 'axis': [1.9, 0.5], 'leanPx': 8.2}})
        layer.measure('new', box(0, 0, 10, 10), {'gro_flo_co': 1}, 35.0)
        self.assertTrue(layer.measured['new']['skipped'])
        self.assertEqual(layer.votes(), [])
        self.assertEqual(layer.decide('old', [], 35.0)[1], 'unshifted')
        self.assertTrue(relief.measurable(15, 0.245))

    def test_workers_split_tiles_and_merge_their_parts(self):
        tiles = list(range(10))
        blocks = [block(tiles, i, 3) for i in range(3)]
        self.assertEqual(blocks, [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]])
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = Path(directory)/'manifest.json'
            manifest = {'tiles': {'a': {'processed_at': '1'}}}
            for index, tile_id in enumerate(('b', 'c')):
                PartRecorder(manifest_path, index)(tile_id, {'processed_at': str(index + 2)})
            self.assertEqual(merge_parts(manifest_path, manifest), 2)
            self.assertEqual(sorted(manifest['tiles']), ['a', 'b', 'c'])
            self.assertEqual(manifest['updated_at'], '3')
            self.assertEqual(list(Path(directory).glob('manifest.part-*')), [])
            self.assertEqual(json.loads(manifest_path.read_text(encoding='utf-8'))['tiles'], manifest['tiles'])

    def test_pipeline_builds_relief_before_roofs(self):
        with patch('sys.argv', ['precompute', '--relief', 'vworld', '--bounds', '1', '2', '3', '4', '--normal-exit', '--workers', '3']), \
             patch('pipelines.precompute.subprocess.run') as run:
            run_pipeline()
        steps = [call.args[0][2] for call in run.call_args_list]
        self.assertEqual(steps, ['pipelines.precompute_panels', 'pipelines.precompute_relief', 'pipelines.precompute_roofs'])
        roof = run.call_args_list[2].args[0]
        self.assertEqual(roof[roof.index('--relief') + 1], 'vworld')
        self.assertEqual(roof[roof.index('--workers') + 1], '3')
        self.assertNotIn('--workers', run.call_args_list[0].args[0])   # panels run as before

    def test_base_only_unmeasured_building_falls_back_to_neighbor_consensus(self):
        measured = {
            'target': {'centre': [0.0, 0.0], 'height': 60.0, 'iou': 0.0, 'axis': None, 'leanPx': 0.0, 'baseOnly': True},
            'n1': {'centre': [40.0, 20.0], 'height': 50.0, 'iou': 0.9, 'axis': [0.0, -10.0], 'leanPx': 40.0, 'baseOnly': True},
            'n2': {'centre': [-40.0, 30.0], 'height': 60.0, 'iou': 0.9, 'axis': [1.2, -12.0], 'leanPx': 48.0, 'baseOnly': True},
            'n3': {'centre': [20.0, -50.0], 'height': 55.0, 'iou': 0.85, 'axis': [-1.1, -11.0], 'leanPx': 44.0, 'baseOnly': True},
            # Outlier across a mosaic seamline farther away should not flip the closer consensus.
            'seam': {'centre': [0.0, -180.0], 'height': 60.0, 'iou': 0.9, 'axis': [0.0, 20.0], 'leanPx': 80.0, 'baseOnly': True},
        }
        layer = ReliefLayer(None, None, measured)
        shift, method = layer.decide('target', layer.votes(), 35.0, base_votes=layer.base_votes())
        self.assertEqual(method, 'neighbor-predicted')
        self.assertLess(abs(shift[0]), 2.0)
        self.assertAlmostEqual(shift[1], -12.0, delta=1.0)
        # Without baseOnly (e.g. VWorld footprints that may be traced on roofs), never guess.
        layer.measured['vworld'] = {'centre': [0.0, 0.0], 'height': 60.0, 'iou': 0.0, 'axis': None, 'leanPx': 0.0, 'baseOnly': False}
        self.assertEqual(layer.decide('vworld', layer.votes(), 35.0, base_votes=layer.base_votes())[1], 'unshifted')

    def test_redecide_layer_updates_existing_tiles_from_buildings_json(self):
        x, y = 446793, 207630
        affine = tile_transform(x, y)
        to_wgs = Transformer.from_crs(3857, 4326, always_xy=True).transform
        west, south = to_wgs(*(affine * (100, 140)))
        east, north = to_wgs(*(affine * (160, 120)))
        geom = mapping(box(west, south, east, north))
        measured = {
            'target': {'centre': [0.0, 0.0], 'height': 60.0, 'iou': 0.0, 'axis': None, 'leanPx': 0.0, 'baseOnly': True},
            'n1': {'centre': [30.0, 10.0], 'height': 50.0, 'iou': 0.9, 'axis': [0.0, -10.0], 'leanPx': 40.0, 'baseOnly': True},
            'n2': {'centre': [-30.0, 20.0], 'height': 60.0, 'iou': 0.9, 'axis': [0.0, -12.0], 'leanPx': 48.0, 'baseOnly': True},
            'n3': {'centre': [10.0, -40.0], 'height': 55.0, 'iou': 0.9, 'axis': [0.0, -11.0], 'leanPx': 44.0, 'baseOnly': True},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'tiles').mkdir()
            (root/'manifest.json').write_text(json.dumps({
                'version': 1, 'zoom': 19, 'kind': 'relief', 'model': 'relief-ngii',
                'tiles': {f'{x}_{y}': {'file': f'tiles/{x}_{y}.geojson', 'count': 1, 'processed_at': '2026-01-01'}},
            }), encoding='utf-8')
            (root/'buildings.json').write_text(json.dumps(measured), encoding='utf-8')
            (root/'tiles'/f'{x}_{y}.geojson').write_text(json.dumps({
                'type': 'FeatureCollection',
                'features': [{'type': 'Feature', 'geometry': geom, 'properties': {
                    'key': 'target', 'heightM': 60.0, 'heightSource': 'floors',
                    'relief': [0.0, 0.0], 'shiftPx': [0, 0], 'shiftM': [0.0, 0.0],
                    'reliefMethod': 'unshifted', 'iou': 0.0,
                }}],
            }), encoding='utf-8')
            summary = redecide_layer(root)
            self.assertEqual(summary, {'tiles': 1, 'features': 1})
            updated = json.loads((root/'tiles'/f'{x}_{y}.geojson').read_text(encoding='utf-8'))['features'][0]['properties']
            self.assertEqual(updated['reliefMethod'], 'neighbor-predicted')
            self.assertAlmostEqual(updated['shiftM'][1], -12.0, delta=0.5)


if __name__ == '__main__':
    unittest.main()
