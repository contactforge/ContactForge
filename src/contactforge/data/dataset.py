import json
from pathlib import Path


def discover_motions(directory, exclude=None):
    directory = Path(directory).expanduser().resolve()
    listing = directory / 'motions.json'
    if listing.is_file():
        return [(entry['name'], Path(entry['path'])) for entry in load_motions(listing)]
    found = []

    def visit(path):
        if exclude is not None and path.resolve() == Path(exclude).resolve():
            return
        if (path / 'reference.npz').is_file():
            found.append((path.relative_to(directory).as_posix(), path))
            return
        for child in sorted(path.iterdir()):
            if child.is_dir() and not child.name.startswith('.') and child.name != '_work':
                visit(child)

    visit(directory)
    if not found:
        raise ValueError(
            f'No trajectory packages in {directory}; each trajectory needs reference.npz from IK/preparation'
        )
    return found


def load_motions(source, sequences=None):
    source = Path(source).expanduser().resolve()
    if source.is_file():
        motions = json.loads(source.read_text())['motions']
        motions = [
            dict(
                item,
                path=str((source.parent / Path(item['path']).expanduser()).resolve()),
                canonical=str(
                    (
                        source.parent / Path(item.get('canonical', item['path'])).expanduser()
                    ).resolve()
                ),
            )
            for item in motions
        ]
    else:
        motions = [
            dict(name=name, path=str(path), canonical=str(path))
            for name, path in discover_motions(source)
        ]
    if not motions or len({item['name'] for item in motions}) != len(motions):
        raise ValueError('Dataset must contain unique sequence names')
    if sequences is not None:
        by_name = {item['name']: item for item in motions}
        motions = [by_name[name] for name in sequences]
        if not motions or len({item['name'] for item in motions}) != len(motions):
            raise ValueError('Select at least one sequence, without duplicates')
    return motions


def write_manifest(motions, output):
    output = Path(output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dict(motions=motions), indent=2) + '\n')
