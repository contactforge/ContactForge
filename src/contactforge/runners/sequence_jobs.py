from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import subprocess
import sys

from contactforge.utils.paths import ROOT


def run_sequences(config, motions, output):
    workers = int(config.get('sequence_workers', 1))
    if workers < 1:
        raise ValueError('sequence_workers must be positive')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    jobs = []
    for motion in motions:
        key = hashlib.sha256(motion['name'].encode()).hexdigest()[:16]
        folder = output / 'sequences' / key
        folder.mkdir(parents=True)
        manifest = folder / 'motions.json'
        manifest.write_text(json.dumps(dict(motions=[motion]), indent=2) + '\n')
        child = deepcopy(config)
        child.update(
            training_mode='single_sequence',
            dataset_file=str(manifest.resolve()),
            sequences=None,
            sequence_workers=1,
        )
        config_file = folder / 'config.json'
        config_file.write_text(json.dumps(child, indent=2) + '\n')
        jobs.append(
            dict(
                sequence=motion['name'],
                config=str(config_file.resolve()),
                output=str((folder / 'run').resolve()),
                log=str(folder / 'train.log'),
            )
        )
    (output / 'jobs.json').write_text(json.dumps(jobs, indent=2) + '\n')
    print('TRAINING_OUTPUT', output, flush=True)

    def run(job):
        command = [
            sys.executable,
            '-u',
            str(ROOT / 'training/train.py'),
            '--config',
            job['config'],
            '--output',
            job['output'],
        ]
        with Path(job['log']).open('w') as stream:
            process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        return dict(job, returncode=process.returncode)

    results = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            results[result['sequence']] = result
            (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
            print(
                f"[{len(results)}/{len(jobs)}] {result['sequence']}: exit {result['returncode']}",
                flush=True,
            )
    if any(result['returncode'] for result in results.values()):
        raise RuntimeError(f'Sequence training failed; see {output / "results.json"}')
    return results
