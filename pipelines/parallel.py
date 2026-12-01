"""Run a tile precompute in several worker processes on one GPU.

The parent lists the pending tiles, then starts the same command once per worker with
`--worker I/N`. Each worker recomputes the same pending list (the parent does not change the
manifest while they run) and takes one contiguous block, so tiles that share buildings and
imagery stay in one process and its caches. Workers record finished tiles in their own
`manifest.part-I.json`; the parent merges them into the manifest, also after an interrupted run.
"""
import json
from pathlib import Path
import subprocess
import sys

from pipelines.precompute_panels import atomic_json


def worker_spec(value):
    """Parse `I/N` (0 <= I < N)."""
    index, count = (int(part) for part in value.split('/'))
    if not 0 <= index < count:
        raise ValueError('--worker must be I/N with 0 <= I < N')
    return index, count


def block(items, index, count):
    """The index-th of `count` contiguous, nearly equal blocks of `items`."""
    size, extra = divmod(len(items), count)
    start = index * size + min(index, extra)
    return items[start:start + size + (index < extra)]


def part_path(manifest_path, index):
    return Path(manifest_path).with_name(f'manifest.part-{index}.json')


class PartRecorder:
    """Finished tiles of one worker, saved after every tile."""

    def __init__(self, manifest_path, index):
        self.path, self.tiles = part_path(manifest_path, index), {}

    def __call__(self, tile_id, entry):
        self.tiles[tile_id] = entry
        atomic_json(self.path, self.tiles)


def merge_parts(manifest_path, manifest):
    """Moves tiles recorded by workers into `manifest`; returns how many were merged."""
    parts = sorted(Path(manifest_path).parent.glob('manifest.part-*.json'))
    merged = 0
    for path in parts:
        tiles = json.loads(path.read_text(encoding='utf-8'))
        manifest['tiles'].update(tiles)
        merged += len(tiles)
    if parts:
        if merged:
            manifest['updated_at'] = max(entry['processed_at'] for entry in manifest['tiles'].values())
        atomic_json(manifest_path, manifest)
        for path in parts:
            path.unlink()
    return merged


def run_workers(module, count):
    """Runs `python -m module <this command's arguments> --worker I/count` for every I at once.

    Returns the indices of workers that exited with an error.
    """
    argv, skip = [], False
    for arg in sys.argv[1:]:
        if skip:
            skip = False
        elif arg == '--workers':
            skip = True
        elif not arg.startswith('--workers='):
            argv.append(arg)
    processes = [subprocess.Popen([sys.executable, '-m', module, *argv, '--worker', f'{i}/{count}'])
                 for i in range(count)]
    return [i for i, process in enumerate(processes) if process.wait() != 0]
