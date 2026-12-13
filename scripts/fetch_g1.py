"""Fetch pinned official G1 MJCF assets, preserving existing models."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from locomotion.runtime import path

revision = '1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d'
source = 'https://github.com/unitreerobotics/unitree_mujoco.git'
destination = path('models/g1')
if destination.exists():
    if not (destination / 'scene.xml').is_file():
        raise FileExistsError(f'{destination} exists but has no scene.xml; not overwriting it')
    print(f'Existing assets preserved: {destination}; their original revision is not known')
else:
    with tempfile.TemporaryDirectory() as tmp:
        for args in [['init'], ['remote', 'add', 'origin', source],
                     ['fetch', '--depth', '1', 'origin', revision], ['checkout', '--detach', 'FETCH_HEAD']]:
            subprocess.run(['git', '-C', tmp, *args], check=True)
        shutil.copytree(Path(tmp) / 'unitree_robots/g1', destination)
        # Alias the official plain-floor scene; scene.xml also references parent hfield images.
        shutil.copyfile(destination / 'scene_29dof.xml', destination / 'scene.xml')
        (destination / 'source.json').write_text(json.dumps({'url': source, 'revision': revision}, indent=2))
    print(f'G1 ready: {destination}, revision={revision}')
