"""Synthetic orchestration fixtures: no real imzML parsing or science reruns."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from shared.lib.pipeline import resume
from shared.lib.pipeline import run_pipeline as pipeline


@pytest.fixture
def job(tmp_path, monkeypatch):
    imzml = tmp_path / 'input.imzML'
    imzml.write_bytes(b'fixture metadata')
    imzml.with_suffix('.ibd').write_bytes(b'fixture spectra')
    config = {
        'experiments': {'test_anterior': {'dataset': 'ant'}},
        'datasets': {'ant': {'imzml_path': str(imzml), 'pixel_size_um': 20}},
        'section_mapping': {'ant': list(pipeline.VIEWER_AGES)},
        'rotation_angles': {'ant': {age: 0 for age in pipeline.VIEWER_AGES}},
        'extraction_defaults': {'tolerance_ppm': 10, 'signal_method': 'max'},
    }
    frame = pd.DataFrame([
        {'Name': 'α-Ketoglutarate', 'Formula': 'C5H6O5', 'neutral_mass': 146.0},
        {'Name': 'Glucose', 'Formula': 'C6H12O6', 'neutral_mass': 180.0},
    ])
    calls = {'loads': 0, 'masses': []}

    class Dataset:
        n_pixels = width = height = 1
        pixel_size_um = 20
        sections = {age: {'bbox': (0, 0, 0, 0)} for age in pipeline.VIEWER_AGES}

        def __init__(self, *_args):
            calls['loads'] += 1

        def get_section_mask(self, _age):
            return np.ones((1, 1), dtype=bool)

    def extract(_dataset, masses, *_args, **_kwargs):
        calls['masses'].append(list(masses))
        return (np.ones((len(masses), 1, 1), dtype=np.float32),
                np.zeros((len(masses), 1, 1), dtype=np.float32))

    def save(_image, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'synthetic image placeholder')

    def sections(*args, metabolite_name):
        directory = args[6]
        for age in pipeline.VIEWER_AGES:
            for adduct in ('deprotonated', 'chloride'):
                save(None, directory / f'{metabolite_name}_{age}_{adduct}.png')
        return len(pipeline.VIEWER_AGES) * 2

    monkeypatch.setattr(pipeline, 'ImzMLDataset', Dataset)
    monkeypatch.setattr(pipeline, 'extract_ion_images', extract)
    monkeypatch.setattr(pipeline, 'generate_section_pngs', sections)
    monkeypatch.setattr(pipeline, 'make_intensity_bar', lambda *_args: None)
    monkeypatch.setattr(pipeline, 'make_scale_bar', lambda **_kwargs: (None, None))
    monkeypatch.setattr(pipeline, 'upscale', lambda image, **_kwargs: image)
    monkeypatch.setattr(pipeline, 'save_png', save)
    output = tmp_path / 'output'
    manifest_path = output / 'test' / 'manifest.json'

    def run(**kwargs):
        return pipeline.process_experiment(config, 'test', frame, output,
                                           chunk_size=1, **kwargs)

    return {'run': run, 'config': config, 'frame': frame, 'calls': calls,
            'imzml': imzml, 'output': output, 'manifest': manifest_path}


def output_snapshot(job):
    return {str(path.relative_to(job['output'])): path.read_bytes()
            for path in job['output'].rglob('*') if path.is_file()}


def assert_refused_without_writes(job, match, **kwargs):
    before = output_snapshot(job)
    loads = job['calls']['loads']
    with pytest.raises(resume.ResumeError, match=match):
        job['run'](resume=True, **kwargs)
    assert output_snapshot(job) == before
    assert job['calls']['loads'] == loads


def test_resume_uses_sanitized_keys_and_skips_completed_targets(job):
    original = job['run']()
    assert 'alpha-Ketoglutarate' in original['metabolites']
    assert original['failed_metabolites'] == 0
    job['calls']['masses'].clear()
    continued = job['run'](resume=True)
    assert not job['calls']['masses']
    assert continued['metabolites'] == original['metabolites']
    assert continued['run_status'] == 'complete'
    assert continued['n_metabolites'] == 2
    assert continued['failed_metabolites'] == 0


def test_interrupted_chunk_retries_only_missing_target(job, monkeypatch):
    extraction = pipeline.extract_ion_images

    def fail_second(dataset, masses, *args, **kwargs):
        if masses[0] > 170:
            raise RuntimeError('synthetic interruption')
        return extraction(dataset, masses, *args, **kwargs)

    monkeypatch.setattr(pipeline, 'extract_ion_images', fail_second)
    with pytest.raises(RuntimeError, match='partial manifest was saved'):
        job['run']()
    partial = json.loads(job['manifest'].read_text())
    assert partial['run_status'] == 'incomplete'
    assert partial['failed_metabolites'] == 1
    assert list(partial['metabolites']) == ['alpha-Ketoglutarate']
    monkeypatch.setattr(pipeline, 'extract_ion_images', extraction)
    job['calls']['masses'].clear()
    complete = job['run'](resume=True)
    assert len(job['calls']['masses']) == 1
    assert job['calls']['masses'][0][0] > 170
    assert complete['failed_metabolites'] == 0


@pytest.mark.parametrize('signal', [0.0, float('nan')])
def test_no_signal_float32_entries_serialize_and_resume(job, monkeypatch, signal):
    def extract(_dataset, masses, *_args, **_kwargs):
        return (np.full((len(masses), 1, 1), signal, dtype=np.float32),
                np.full((len(masses), 1, 1), np.nan, dtype=np.float32))

    monkeypatch.setattr(pipeline, 'extract_ion_images', extract)
    original = job['run']()
    assert all('no_signal' in value['quality_flags']
               for value in original['metabolites'].values())
    continued = job['run'](resume=True)
    assert continued['metabolites'] == original['metabolites']
    assert continued['failed_metabolites'] == 0


@pytest.mark.parametrize('change', [
    'mass', 'formula', 'provenance', 'membership', 'rotation', 'tolerance',
    'upscale', 'imzml', 'ibd', 'dependency',
])
def test_changed_identity_refuses_before_loading_or_writing(job, monkeypatch, change):
    job['run']()
    kwargs = {}
    if change == 'mass':
        job['frame'].loc[0, 'neutral_mass'] += 0.001
    elif change == 'formula':
        job['frame'].loc[0, 'Formula'] = 'C5H8O5'
    elif change == 'provenance':
        job['frame']['Source'] = 'METASPACE'
    elif change == 'membership':
        job['frame'].drop(index=1, inplace=True)
    elif change == 'rotation':
        job['config']['rotation_angles']['ant']['P5'] = 15
    elif change == 'tolerance':
        job['config']['extraction_defaults']['tolerance_ppm'] = 20
    elif change == 'upscale':
        kwargs['upscale_factor'] = 2
    elif change in {'imzml', 'ibd'}:
        path = job['imzml'] if change == 'imzml' else job['imzml'].with_suffix('.ibd')
        previous = path.stat()
        # Same-size edit with mtime restored still changes ctime on local filesystems.
        path.write_bytes(b'X' * previous.st_size)
        os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    elif change == 'dependency':
        version = resume.metadata.version
        monkeypatch.setattr(resume.metadata, 'version',
                            lambda package: 'changed' if package == 'numpy' else version(package))
    assert_refused_without_writes(job, 'run identity differs', **kwargs)


@pytest.mark.parametrize('change', [
    'legacy', 'identity', 'array', 'corrupt', 'duplicate', 'extra',
    'negative_count', 'entry', 'missing_output', 'source_code',
    'settings', 'dimensions', 'quality_flags',
    'nonfinite',
])
def test_unsafe_manifest_refuses_without_replacing_it(job, change):
    manifest = job['run']()
    if change == 'array':
        manifest = []
    elif change == 'legacy':
        manifest['schema_version'] = 2
    elif change == 'identity':
        manifest.pop('run_identity')
    elif change == 'extra':
        manifest['metabolites']['Viewer-only metabolite'] = {}
    elif change == 'negative_count':
        manifest['failed_metabolites'] = -49
    elif change == 'entry':
        manifest['metabolites']['Glucose'].pop('matrix_ratio')
    elif change == 'missing_output':
        next((job['output'] / 'test' / 'anterior').rglob('*.png')).unlink()
    elif change == 'source_code':
        manifest['run_identity']['source_sha256']['shared/lib/core/ion_image.py'] = 'changed'
    elif change == 'settings':
        manifest['tolerance_ppm'] = 999
    elif change == 'dimensions':
        manifest['section_dimensions']['P5']['anterior']['width'] = -1
    elif change == 'quality_flags':
        manifest['metabolites']['Glucose']['quality_flags'] = None
    elif change == 'nonfinite':
        manifest['metabolites']['Glucose']['quality']['deprotonated'] = float('nan')
    text = json.dumps(manifest)
    if change == 'corrupt':
        text = text[:-10]
    elif change == 'duplicate':
        text = text[:-1] + ', "metabolites": {}}'
    job['manifest'].write_text(text)
    assert_refused_without_writes(job, 'Cannot resume')


def test_fresh_run_refuses_occupied_output_directory(job):
    job['run']()
    before = output_snapshot(job)
    loads = job['calls']['loads']
    with pytest.raises(resume.ResumeError, match='new --output-dir'):
        job['run']()
    assert output_snapshot(job) == before
    assert job['calls']['loads'] == loads


def test_resume_requires_manifest_and_does_not_create_outputs(job):
    assert_refused_without_writes(job, 'missing or unreadable manifest')
    assert not list(job['output'].rglob('*.*'))


@pytest.mark.parametrize('names', [
    ['α-Ketoglutarate', 'alpha-Ketoglutarate'],
    ['Same', 'Same'],
    ['A/B', 'AB'],
])
def test_colliding_manifest_keys_or_output_folders_are_rejected(job, names):
    job['frame']['Name'] = names
    job['frame']['neutral_mass'] = 100.0
    with pytest.raises(ValueError, match='collision'):
        job['run']()
    assert not output_snapshot(job)
    assert job['calls']['loads'] == 0


def test_midrun_input_change_preserves_last_checkpoint(job, monkeypatch):
    extraction = pipeline.extract_ion_images

    def modify_input(*args, **kwargs):
        images = extraction(*args, **kwargs)
        job['imzml'].write_bytes(b'changed while extraction was running')
        return images

    monkeypatch.setattr(pipeline, 'extract_ion_images', modify_input)
    with pytest.raises(resume.ResumeError, match='Input changed during this run'):
        job['run']()
    manifest = json.loads(job['manifest'].read_text())
    assert manifest['run_status'] == 'in_progress'
    assert manifest['metabolites'] == {}
    assert_refused_without_writes(job, 'run identity differs')


def test_identity_hashes_source_and_effective_targets_but_only_stats_inputs(tmp_path):
    imzml = tmp_path / 'input.imzML'
    imzml.write_bytes(b'fixture')
    imzml.with_suffix('.ibd').write_bytes(b'fixture binary')
    source = tmp_path / 'runner.py'
    source.write_text('pass\n')
    args = ({'setting': 1}, 'test', [{'name': 'A', 'optional': float('nan')}],
            {'ant': imzml}, {'upscale_factor': 3}, {'runner.py': source})
    first = resume.build_run_identity(*args)
    assert first['input_identity_is_content_hash'] is False
    assert first['inputs']['ant']['ibd']['size_bytes'] == 14
    second_args = list(deepcopy(args))
    second_args[2][0]['optional'] = None
    assert resume.build_run_identity(*second_args) == first
    source.write_text('print("changed")\n')
    second = resume.build_run_identity(*args)
    assert second['source_sha256'] != first['source_sha256']
    assert second['inputs'] == first['inputs']


def test_writer_lock_blocks_other_process_and_releases_after_exit(tmp_path):
    code = (
        'import sys; from shared.lib.pipeline.resume import experiment_writer_lock; '
        'lock = experiment_writer_lock(sys.argv[1]); lock.__enter__()'
    )
    directory = tmp_path / 'experiment'
    with resume.experiment_writer_lock(directory):
        blocked = subprocess.run([sys.executable, '-c', code, str(directory)],
                                 capture_output=True, text=True, timeout=10)
        assert blocked.returncode != 0
        assert 'Another pipeline writer holds' in blocked.stderr
    success = subprocess.run([sys.executable, '-c', code, str(directory)],
                             capture_output=True, text=True, timeout=10)
    assert success.returncode == 0, success.stderr
    with resume.experiment_writer_lock(directory):
        assert not list(directory.iterdir())


def test_input_recheck_detects_retargeted_symlink(tmp_path):
    original, replacement = tmp_path / 'original', tmp_path / 'replacement'
    original.write_bytes(b'original')
    replacement.write_bytes(b'replaced')
    link = tmp_path / 'input.imzML'
    link.symlink_to(original)
    identity = {'inputs': {'ant': {'imzml': resume.input_metadata(link)}}}
    link.unlink()
    link.symlink_to(replacement)
    with pytest.raises(resume.ResumeError, match='Input changed during this run'):
        resume.assert_inputs_unchanged(identity)


def test_imzml_symlink_cannot_hide_a_different_binary_companion(job, tmp_path):
    link = tmp_path / 'linked.imzML'
    link.symlink_to(job['imzml'])
    link.with_suffix('.ibd').write_bytes(b'an unrelated binary file')
    job['config']['datasets']['ant']['imzml_path'] = str(link)
    with pytest.raises(resume.ResumeError, match='companion does not match'):
        job['run']()
    assert not output_snapshot(job)
    assert job['calls']['loads'] == 0


def test_atomic_replace_failure_keeps_previous_manifest_and_cleans_temp(tmp_path, monkeypatch):
    path = tmp_path / 'manifest.json'
    path.write_text('{"previous": true}')

    def fail_replace(*_args):
        raise OSError('synthetic write failure')

    monkeypatch.setattr(resume.os, 'replace', fail_replace)
    with pytest.raises(RuntimeError, match='synthetic write failure'):
        resume.write_manifest_atomic({'replacement': True}, path)
    assert json.loads(path.read_text()) == {'previous': True}
    assert list(tmp_path.iterdir()) == [path]


def test_atomic_manifest_rejects_nonfinite_json_without_replacing_checkpoint(tmp_path):
    path = tmp_path / 'manifest.json'
    resume.write_manifest_atomic({'complete': True}, path)
    with pytest.raises(RuntimeError, match='Failed to write manifest'):
        resume.write_manifest_atomic({'bad': float('nan')}, path)
    assert json.loads(path.read_text()) == {'complete': True}
    assert list(tmp_path.iterdir()) == [path]
