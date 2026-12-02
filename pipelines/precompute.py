"""Precompute panel and roof results with the selected model weights.

With --relief LAYER, the relief layer (where each building's roof appears in the imagery) is
precomputed first if needed, and roofs are segmented where it says. The relief layer depends
only on the map, so later model runs reuse it.
"""
import argparse
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', default='best_model', help='Checkpoint filename in models/panel')
    parser.add_argument('--roof', default='model', help='SAM ViT-H checkpoint filename in models/roof')
    parser.add_argument('--panel-config', help='Config compatible with the panel checkpoint')
    parser.add_argument('--tile-index', help='CSV with x,y tile coordinates')
    parser.add_argument('--bounds', type=int, nargs=4, metavar=('X_MIN', 'Y_MIN', 'X_MAX', 'Y_MAX'))
    parser.add_argument('--relief', metavar='LAYER', help='Relief layer name to build (or reuse) and segment roofs with')
    parser.add_argument('--buildings', help='Local building footprints GeoJSON (e.g. data/buildings/ngii-buildings.geojson)')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--workers', type=int, default=1, help='Worker processes sharing the GPU for the relief layer and roofs (default: 1)')
    parser.add_argument('--hard-exit-after-success', dest='hard_exit_after_success', action='store_true', default=True, help='Bypass native shutdown hooks after successful GPU processing (default)')
    parser.add_argument('--normal-exit', dest='hard_exit_after_success', action='store_false', help='Use normal Python shutdown')
    args = parser.parse_args()
    if args.bounds and args.tile_index:
        parser.error('Choose either --bounds or --tile-index')
    common = ['--device', args.device]
    if not args.hard_exit_after_success:
        common.append('--normal-exit')
    if args.tile_index:
        common += ['--tile-index', args.tile_index]
    if args.bounds:
        common += ['--bounds', *(str(value) for value in args.bounds)]
    panel = [sys.executable, '-m', 'pipelines.precompute_panels', args.panel, *common]
    if args.panel_config:
        panel += ['--config', args.panel_config]
    subprocess.run(panel, check=True)
    if args.workers > 1:
        common += ['--workers', str(args.workers)]
    if args.buildings:
        common += ['--buildings', args.buildings]
    roof = [sys.executable, '-m', 'pipelines.precompute_roofs', args.roof, *common]
    if args.relief:
        # Already processed relief tiles are skipped, so this only fills in missing ones.
        subprocess.run([sys.executable, '-m', 'pipelines.precompute_relief', args.roof, '--name', args.relief, *common], check=True)
        roof += ['--relief', args.relief, '--name', f'{args.roof}-{args.relief}']
    subprocess.run(roof, check=True)


if __name__ == '__main__':
    main()
