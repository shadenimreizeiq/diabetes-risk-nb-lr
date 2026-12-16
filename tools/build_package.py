"""Build the ready reviewer ZIP from versioned source and verified model files."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def build(output, include_local_results=False):
    names = subprocess.check_output(['git', '-C', str(ROOT), 'ls-files', '-z']).decode().split('\0')
    contents = {name: (ROOT / name).read_bytes() for name in names
                if name and not name.startswith('dist/') and (ROOT / name).is_file()}
    if any(name.startswith(('.git/', '.venv/', '.review-venv/', '.idea/')) for name in contents):
        raise RuntimeError('Private environment or IDE files must not be packaged.')
    if any(name.startswith('data/raw/') and name.endswith('.csv') for name in contents):
        raise RuntimeError('Raw data is not part of the public reviewer package.')
    for model in ['naive_bayes', 'logistic_regression']:
        for suffix in ['.joblib', '_metadata.json']:
            if f'models/protocol-v1/{model}{suffix}' not in contents:
                raise RuntimeError(f'Missing versioned model artifact: {model}{suffix}')
    with tempfile.TemporaryDirectory(prefix='diabetes-bundle-') as temporary:
        bundle = Path(temporary) / 'frozen-source.bundle'
        subprocess.run(['git', '-C', str(ROOT), 'bundle', 'create', str(bundle), 'protocol-v1'], check=True)
        contents['frozen-source.bundle'] = bundle.read_bytes()
    manifest = {
        'package': 'reviewer-v1',
        'frozen_training_commit': 'b6905b4746508ca81aa7764808d2f3205e120d51',
        'sha256': {name: hashlib.sha256(data).hexdigest() for name, data in sorted(contents.items())},
    }
    contents['REVIEW_PACKAGE_MANIFEST.json'] = json.dumps(manifest, indent=2).encode('utf-8')
    output.mkdir(parents=True, exist_ok=True)
    archive = output / 'diabetes-risk-reviewer.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as result:
        for name, content in sorted(contents.items()):
            result.writestr('diabetes-risk-reviewer/' + name, content)
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    checksums = [f'{checksum}  {archive.name}']
    if include_local_results:
        status = json.loads((ROOT / 'outputs/nested_v1/status.json').read_text())
        if status['status'] != 'complete':
            raise RuntimeError('Local evaluation is not complete; no results backup made.')
        backup = output / 'diabetes-risk-local-results.zip'
        with zipfile.ZipFile(backup, 'w', zipfile.ZIP_DEFLATED) as result:
            for folder in ['outputs/nested_v1', 'models/protocol-v1', 'reports', 'protocol']:
                for path in sorted((ROOT / folder).rglob('*')):
                    if path.is_file():
                        result.write(path, path.relative_to(ROOT))
            result.write(ROOT / 'example_input.json', 'example_input.json')
            result.writestr('RUN_ORIGIN.json', json.dumps({
                'origin': 'Original local evaluation, independently reproduced locally and on Colab',
                'cloud_archive_download': False,
                'frozen_commit': status['commit'],
                'local_finished_utc': status['finished_utc'],
                'note': 'This is a local backup, not the ZIP downloaded from the Colab runtime.',
            }, indent=2))
        checksums.append(f'{hashlib.sha256(backup.read_bytes()).hexdigest()}  {backup.name}')
        print(f'Created full LOCAL results backup: {backup} ({backup.stat().st_size} bytes)')
    (output / 'SHA256SUMS.txt').write_text('\n'.join(checksums) + '\n', encoding='utf-8')
    print(f'Created {archive}: {len(contents)} files, {archive.stat().st_size} bytes')
    print(f'SHA-256: {checksum}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'dist')
    parser.add_argument('--include-local-results', action='store_true')
    args = parser.parse_args()
    build(args.output.resolve(), args.include_local_results)
