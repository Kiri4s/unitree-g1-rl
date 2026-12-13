"""Fetch the approved, pinned third-party G1 policy without remote code execution."""
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from locomotion.mjlab_contract import MODEL_REPOSITORY, MODEL_REVISION, FRAMEWORK_REVISION, CHECKPOINT_SHA256
from locomotion.runtime import path, sha256

FILES = {
    'README.md': 'c5453ede8faf79094c93a315a08a37b9ac995bf7526e8bd675efa12b5099ecb0',
    'params/env.yaml': '3d5e8d59a6a9e0c918e42cff22fcdebecbc4db9418117358b471a69c0e291c4d',
    'params/agent.yaml': 'a372460a883a3059de63fe37c5944f5bf751ef2c0f69778bb4d036cddc4d678d',
    'checkpoints/model_2999.pt': CHECKPOINT_SHA256,
}


def main() -> None:
    root = path('models/g1_velocity_toolbot')
    manifest = {'repository': MODEL_REPOSITORY, 'url': 'https://huggingface.co/' + MODEL_REPOSITORY,
                'revision': MODEL_REVISION, 'license': 'apache-2.0', 'framework_revision': FRAMEWORK_REVISION, 'files': {}}
    for name, expected in FILES.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            actual = sha256(target)
        else:
            url = f'https://huggingface.co/{MODEL_REPOSITORY}/resolve/{MODEL_REVISION}/{name}'
            with urllib.request.urlopen(url, timeout=120) as response:
                data = response.read()
            actual = hashlib.sha256(data).hexdigest()
            if actual != expected:
                raise ValueError(f'Bad checksum for {name}; refusing to save')
            target.write_bytes(data)
        if actual != expected:
            raise ValueError(f'Existing {target} differs; refusing to overwrite')
        manifest['files'][name] = {'sha256': actual, 'bytes': target.stat().st_size}
        print(name, actual)
    (root / 'provenance.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
