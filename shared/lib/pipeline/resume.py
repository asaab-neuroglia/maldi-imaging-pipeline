"""Resume identity and writer coordination; never reads spectral payloads.

The imzML/ibd identity is filesystem metadata, not a content checksum. It is
intended to catch changed or replaced local inputs without scanning huge files.
"""

from contextlib import contextmanager
import fcntl
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import tempfile


class ResumeError(ValueError):
    """An existing output cannot safely be continued with the requested inputs."""


def _normalized(value):
    if isinstance(value, dict):
        return {str(k): _normalized(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalized(v) for v in value]
    if hasattr(value, 'item'):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def content_digest(value):
    encoded = json.dumps(_normalized(value), sort_keys=True,
                         separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def input_metadata(path):
    """Record local file identity without reading an imzML or ibd payload."""
    configured_path = str(Path(path).absolute())
    path = Path(configured_path).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f'Input is not a regular file: {path}')
    stat = path.stat()
    return {
        'path': str(path), 'configured_path': configured_path,
        'size_bytes': stat.st_size,
        'mtime_ns': stat.st_mtime_ns, 'ctime_ns': stat.st_ctime_ns,
        'device': stat.st_dev, 'inode': stat.st_ino,
    }


def build_run_identity(config, experiment, targets, dataset_paths, settings,
                       source_paths):
    """Bind effective list/config, code, dependencies, and local input metadata.

    The list hash covers every target field consumed by this pipeline, including
    optional provenance. It describes parsed targets, not the Excel file bytes.
    Chunk size is deliberately absent: it does not change a target's computation.
    """
    dependencies = {}
    for package in ('numpy', 'scipy', 'pandas', 'pyimzML', 'Pillow', 'matplotlib'):
        try:
            dependencies[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            dependencies[package] = 'not-installed'
    inputs = {}
    for name, path in dataset_paths.items():
        inputs[name] = {
            'imzml': input_metadata(path),
            'ibd': input_metadata(Path(path).with_suffix('.ibd')),
        }
    return {
        'version': 1,
        'experiment': experiment,
        'effective_config_sha256': content_digest(config),
        'target_list_sha256': content_digest(targets),
        'target_count': len(targets),
        'settings': _normalized(settings),
        'source_sha256': {
            str(label): hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for label, path in source_paths.items()
        },
        'dependencies': dependencies,
        'input_identity_method': 'resolved-path-size-mtime-ctime-device-inode-v1',
        'input_identity_is_content_hash': False,
        'inputs': inputs,
    }


def assert_inputs_unchanged(identity):
    for files in identity['inputs'].values():
        for recorded in files.values():
            try:
                current = input_metadata(recorded['configured_path'])
            except (OSError, ValueError):
                current = None
            if current != recorded:
                raise ResumeError(
                    f"Input changed during this run: {recorded['path']}. "
                    'No further manifest checkpoint was written. Restore the '
                    'original inputs or rebuild in a new --output-dir.'
                )


def _unsafe(reason, manifest_path):
    return ResumeError(
        f'Cannot resume {manifest_path}: {reason}. '
        'The existing outputs were left unchanged. Restore the original inputs '
        'and settings, or start without --resume in a new --output-dir. '
        'Keep the existing experiment directory for comparison.'
    )


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON key: {key}')
        result[key] = value
    return result


def _reject_nonfinite(value):
    raise ValueError(f'nonfinite JSON number: {value}')


def load_resume_manifest(manifest_path, identity, targets_by_key, schema_version,
                         folder_name, safe_filename):
    """Validate before any data parsing, logging, or scientific output writes."""
    path = Path(manifest_path)
    try:
        with path.open() as handle:
            manifest = json.load(handle, object_pairs_hook=_unique_object,
                                 parse_constant=_reject_nonfinite)
    except (OSError, ValueError) as exc:
        raise _unsafe(f'missing or unreadable manifest ({exc})', path) from exc
    if not isinstance(manifest, dict):
        raise _unsafe('manifest must be a JSON object', path)
    if manifest.get('schema_version') != schema_version:
        raise _unsafe('legacy or incompatible manifest schema; its input '
                      'identity cannot be verified', path)
    previous = manifest.get('run_identity')
    if not isinstance(previous, dict):
        raise _unsafe('manifest has no verifiable run identity', path)
    if previous != identity:
        changed = sorted(k for k in previous.keys() | identity.keys()
                         if previous.get(k) != identity.get(k))
        raise _unsafe('run identity differs: ' + ', '.join(changed), path)
    entries = manifest.get('metabolites')
    if not isinstance(entries, dict):
        raise _unsafe('metabolites must be a JSON object', path)
    extra = set(entries) - set(targets_by_key)
    if extra:
        raise _unsafe(f'{len(extra)} stored metabolites are outside the requested '
                      f'list (for example {sorted(extra)[0]!r})', path)
    if manifest.get('n_metabolites') != len(targets_by_key):
        raise _unsafe('declared metabolite count differs from requested list', path)
    if manifest.get('experiment') != identity['experiment']:
        raise _unsafe('experiment name differs', path)
    settings = identity['settings']
    for field in ('tolerance_ppm', 'signal_method', 'upscale_factor', 'viewer_ages'):
        if manifest.get(field) != settings[field]:
            raise _unsafe(f'manifest {field} differs from its run identity', path)
    for orientation, dataset in settings['datasets'].items():
        if manifest.get(f'{orientation}_dataset') != dataset:
            raise _unsafe(f'manifest {orientation} dataset differs', path)
    dimensions = manifest.get('section_dimensions')
    if not isinstance(dimensions, dict):
        raise _unsafe('manifest lacks section dimensions', path)
    for age in settings['viewer_ages']:
        if not isinstance(dimensions.get(age), dict):
            raise _unsafe(f'missing dimensions for {age}', path)
        for orientation in settings['orientations']:
            size = dimensions[age].get(orientation)
            if not isinstance(size, dict) or any(
                    type(size.get(axis)) is not int or size[axis] <= 0
                    for axis in ('width', 'height')):
                raise _unsafe(f'invalid {orientation} dimensions for {age}', path)
    pixel_size = manifest.get('pixel_size_um')
    if (type(pixel_size) not in (int, float) or not math.isfinite(pixel_size)
            or pixel_size <= 0):
        raise _unsafe('invalid pixel size', path)
    if manifest.get('run_status') not in {'in_progress', 'incomplete', 'complete'}:
        raise _unsafe('missing or invalid run status', path)
    failed = manifest.get('failed_metabolites')
    remaining = len(set(targets_by_key) - set(entries))
    if (failed is not None and
            (type(failed) is not int or failed != remaining)):
        raise _unsafe('failed-metabolite count is inconsistent', path)
    if manifest['run_status'] != 'in_progress' and failed is None:
        raise _unsafe('finished run lacks a failed-metabolite count', path)
    if manifest['run_status'] == 'complete' and remaining:
        raise _unsafe('complete status contains missing metabolites', path)

    for key, entry in entries.items():
        target = targets_by_key[key]
        expected = {
            'formula': target['formula'],
            'neutral_mass': round(target['neutral_mass'], 4),
            'deprotonated_mz': round(target['deprot_mz'], 4),
            'chloride_mz': round(target['chlor_mz'], 4),
            'directory': folder_name(target['deprot_mz'], target['name']),
        }
        if not isinstance(entry, dict) or any(
                entry.get(k) != value for k, value in expected.items()):
            raise _unsafe(f'invalid or mismatched entry for {key!r}', path)
        for field in ('coverage', 'matrix_ratio', 'mass_accuracy', 'quality'):
            if not isinstance(entry.get(field), dict):
                raise _unsafe(f'entry {key!r} lacks {field}', path)
        flags = entry.get('quality_flags', [])
        if not isinstance(flags, list) or any(not isinstance(f, str) for f in flags):
            raise _unsafe(f'entry {key!r} has invalid quality flags', path)
        for field in ('deprotonated_clip', 'chloride_clip'):
            value = entry.get(field)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise _unsafe(f'entry {key!r} has invalid {field}', path)
        name = safe_filename(target['name'])
        folder = expected['directory']
        expected_outputs = [
            Path('intensity_bars') / f'{folder}_{adduct}.png'
            for adduct in ('deprotonated', 'chloride')
        ]
        for orientation in identity['settings']['orientations']:
            expected_outputs.extend(
                Path(orientation) / folder / f'{name}_{age}_{adduct}.png'
                for age in identity['settings']['viewer_ages']
                for adduct in ('deprotonated', 'chloride')
            )
        for output in expected_outputs:
            artifact = path.parent / output
            if not artifact.is_file() or artifact.stat().st_size == 0:
                raise _unsafe(f'completed entry {key!r} has missing or empty '
                              f'output {output}', path)
    return manifest


@contextmanager
def experiment_writer_lock(experiment_dir):
    """Nonblocking advisory lock on the output directory (Linux/Unix).

    Locking the persistent directory avoids stale lock files after interruption.
    All invocations of the repaired runner acquire this lock before inspecting
    or writing output. Unrelated older writers cannot be coordinated by it.
    """
    directory = Path(experiment_dir)
    directory.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f'Another pipeline writer holds {directory}. '
                'Wait for that run to finish before using this experiment output.'
            ) from exc
        yield
    finally:
        os.close(descriptor)


def write_manifest_atomic(manifest, manifest_path):
    """Flush a unique temporary file, then atomically replace the checkpoint."""
    path = Path(manifest_path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
                mode='w', encoding='utf-8', dir=path.parent,
                prefix=f'.{path.name}.', suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            # Preserve existing access permissions; new manifests remain readable
            # by the viewer even if it is served under a different local account.
            os.fchmod(handle.fileno(), path.stat().st_mode & 0o777 if path.exists() else 0o644)
            json.dump(manifest, handle, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except Exception as exc:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f'Failed to write manifest: {exc}. Fix the write failure before '
            'retrying with --resume.'
        ) from exc
