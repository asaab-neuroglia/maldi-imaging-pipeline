#!/usr/bin/env python3
"""
Convert Bruker timsTOF fleX .d (TSF) files to imzML + ibd with joint RMS and/or
TIC normalization.

Standalone (Approach B): does NOT touch run_pipeline.py / config_loader.py /
extraction_config.yaml. Extends an earlier RMS-only converter
with a --norm flag; --norm rms reproduces that script's output exactly.

Joint normalization keeps intensity scales comparable across sections measured in
the same experiment:
  1. Pass 1: read every spectrum once, record BOTH its RMS and its TIC
  2. Pool across ALL input sections, take the median of the chosen statistic
  3. Pass 2: read once more, scale by (global_median / per_spectrum_value), write

RMS replicates SCiLS "root mean square" normalization. TIC replicates SCiLS
"total ion count". Computing both in pass 1 is free — the spectra are already in
memory — so --norm both costs two reads total, not four.

Usage:
    python tsf_to_imzml_norm.py \
        --input /path/to/section.d \
        --output /path/to/section_norm \
        --norm both --mode centroid

    # --norm rms  -> section_norm.imzML
    # --norm tic  -> section_norm.imzML
    # --norm both -> section_norm_rms.imzML AND section_norm_tic.imzML
"""
import argparse
import os
import sys
import time
import sqlite3

import numpy as np
import pandas as pd
from pyimzml.ImzMLWriter import ImzMLWriter
import pyTDFSDK


def init_sdk():
    """Initialize Bruker TDF-SDK."""
    sdk_dir = os.path.join(os.path.dirname(pyTDFSDK.__file__), '..', 'TDF-SDK')
    dll_path = os.path.join(sdk_dir, 'libtimsdata.so')
    if not os.path.exists(dll_path):
        raise FileNotFoundError(f"libtimsdata.so not found at {dll_path}")
    return pyTDFSDK.init_tdf_sdk_api(dll_path)


def get_imaging_frames(d_path):
    """Read imaging frame coordinates from analysis.tsf."""
    tsf_path = os.path.join(d_path, 'analysis.tsf')
    conn = sqlite3.connect(tsf_path)
    coords = pd.read_sql(
        "SELECT Frame, XIndexPos, YIndexPos FROM MaldiFrameInfo ORDER BY Frame",
        conn
    )
    metadata = {}
    rows = conn.execute("SELECT Key, Value FROM GlobalMetadata").fetchall()
    for key, value in rows:
        metadata[key] = value
    polarity_row = conn.execute("SELECT DISTINCT Polarity FROM Frames").fetchone()
    metadata['Polarity'] = polarity_row[0] if polarity_row else '+'
    conn.close()

    # Filter to imaging frames only
    coords = coords[coords['XIndexPos'] >= 0].copy()
    return coords, metadata


def compute_norm_values(d_path, coords, api, mode='centroid', progress_interval=50000,
                        recalibrated=False):
    """First pass: read all spectra once, compute per-spectrum RMS and TIC."""
    tsf = pyTDFSDK.TsfData(d_path, api, use_recalibrated_state=recalibrated)
    n = len(coords)
    rms_values = np.zeros(n, dtype=np.float64)
    tic_values = np.zeros(n, dtype=np.float64)

    print(f"  Pass 1 (RMS+TIC): {d_path} ({n:,} frames)")
    t0 = time.time()

    for i, row in enumerate(coords.itertuples()):
        mz_array, intensity_array = pyTDFSDK.extract_tsf_spectrum(tsf, row.Frame, mode=mode)

        if mz_array is None or len(mz_array) == 0:
            continue

        valid = mz_array > 0
        if not np.any(valid):
            continue

        intensities = intensity_array[valid].astype(np.float64)
        rms_values[i] = np.sqrt(np.mean(intensities ** 2))
        tic_values[i] = np.sum(intensities)

        if (i + 1) % progress_interval == 0:
            rate = (i + 1) / (time.time() - t0)
            print(f"    [{i+1:,}/{n:,}] {rate:.0f} frames/s")

    elapsed = time.time() - t0
    print(f"    Done: {elapsed:.1f}s, "
          f"median RMS={np.median(rms_values[rms_values > 0]):.2f}, "
          f"median TIC={np.median(tic_values[tic_values > 0]):.2f}")
    return rms_values, tic_values


def write_normalized(d_path, coords, metadata, api, targets,
                     output_prefix, mode='centroid', progress_interval=50000,
                     recalibrated=False):
    """Second pass: read spectra once, write one output per requested normalization.

    targets: list of (name, global_median, per_spectrum_values, output_path) tuples.
    """
    tsf = pyTDFSDK.TsfData(d_path, api, use_recalibrated_state=recalibrated)
    n = len(coords)
    polarity = 'negative' if metadata.get('Polarity') == '-' else 'positive'
    imzml_mode = 'processed' if mode == 'centroid' else 'continuous'

    writers = []
    for name, median, values, out_path in targets:
        writers.append(ImzMLWriter(
            out_path,
            polarity=polarity,
            mode=imzml_mode,
            spec_type=mode,
            mz_dtype=np.float64,
            intensity_dtype=np.float32
        ))

    label = ', '.join(t[0] for t in targets)
    print(f"  Pass 2 (write {label}): {os.path.basename(d_path)} → {output_prefix}")
    t0 = time.time()
    n_empty = 0

    for i, row in enumerate(coords.itertuples()):
        mz_array, intensity_array = pyTDFSDK.extract_tsf_spectrum(tsf, row.Frame, mode=mode)

        if mz_array is None or len(mz_array) == 0:
            n_empty += 1
            continue

        valid = mz_array > 0
        if not np.any(valid):
            n_empty += 1
            continue

        mz_array = mz_array[valid]
        raw_intensity = intensity_array[valid].astype(np.float64)

        for writer, (name, median, values, out_path) in zip(writers, targets):
            # I_norm = I * (global_median / this_spectrum_value)
            scale = values[i]
            scaled = raw_intensity * (median / scale) if scale > 0 else raw_intensity
            writer.addSpectrum(mz_array, scaled.astype(np.float32),
                               (row.XIndexPos, row.YIndexPos, 1))

        if (i + 1) % progress_interval == 0:
            rate = (i + 1) / (time.time() - t0)
            print(f"    [{i+1:,}/{n:,}] {rate:.0f} frames/s")

    for writer in writers:
        writer.close()
    elapsed = time.time() - t0
    print(f"    Done: {elapsed:.1f}s, {n - n_empty:,} spectra written ({n_empty} empty)")

    for name, median, values, out_path in targets:
        ibd_path = out_path[:-len('.imzML')] + '.ibd'
        imzml_sz = os.path.getsize(out_path) / (1024**3)
        ibd_sz = os.path.getsize(ibd_path) / (1024**3) if os.path.exists(ibd_path) else 0
        print(f"    Output [{name}]: {out_path} ({imzml_sz:.2f} GB) "
              f"+ {ibd_path} ({ibd_sz:.2f} GB)")


def main():
    parser = argparse.ArgumentParser(
        description='Convert Bruker TSF to joint RMS- and/or TIC-normalized imzML')
    parser.add_argument('--input', nargs='+', required=True,
                        help='Paths to .d directories (multiple = joint normalization)')
    parser.add_argument('--output', nargs='+', required=True,
                        help='Output prefixes (one per input, produces .imzML + .ibd)')
    parser.add_argument('--norm', choices=['rms', 'tic', 'both'], default='rms',
                        help='Normalization to apply (default: rms). '
                             '"both" suffixes outputs with _rms and _tic.')
    parser.add_argument('--mode', choices=['centroid', 'profile'], default='centroid')
    parser.add_argument('--progress', type=int, default=50000)
    parser.add_argument('--use-recalibrated-state', action='store_true',
                        help='Read m/z in the recalibrated state stored in calibration.sqlite '
                             '(online lock-mass calibration), as SCiLS does. Off by default. '
                             'Opening with this flag makes the Bruker library write -shm/-wal files '
                             'beside calibration.sqlite, so the input must be a working copy, never '
                             'a .d on the archive drives (refused below).')
    args = parser.parse_args()

    if args.use_recalibrated_state:
        for d in args.input:
            if os.path.realpath(d).startswith('/run/media/'):
                print(f"Error: --use-recalibrated-state needs a working copy; {d} is on a drive",
                      file=sys.stderr)
                sys.exit(1)
            if not os.path.exists(os.path.join(d, 'calibration.sqlite')):
                print(f"Error: {d} has no calibration.sqlite; nothing to apply", file=sys.stderr)
                sys.exit(1)

    if len(args.input) != len(args.output):
        print("Error: must provide same number of --input and --output paths", file=sys.stderr)
        sys.exit(1)

    for d in args.input:
        if not os.path.isdir(d):
            print(f"Error: {d} is not a directory", file=sys.stderr)
            sys.exit(1)

    api = init_sdk()
    t_total = time.time()

    # === PASS 1: per-spectrum RMS + TIC for all sections ===
    print("=" * 60)
    print("PASS 1: Computing RMS and TIC values for all sections")
    print("=" * 60)

    all_coords = []
    all_metadata = []
    all_rms = []
    all_tic = []

    for d_path in args.input:
        coords, metadata = get_imaging_frames(d_path)
        rms_values, tic_values = compute_norm_values(
            d_path, coords, api, mode=args.mode, progress_interval=args.progress,
            recalibrated=args.use_recalibrated_state)
        all_coords.append(coords)
        all_metadata.append(metadata)
        all_rms.append(rms_values)
        all_tic.append(tic_values)

    # Global medians pooled across ALL sections (joint normalization)
    global_median_rms = np.median(np.concatenate([r[r > 0] for r in all_rms]))
    global_median_tic = np.median(np.concatenate([t[t > 0] for t in all_tic]))
    total_spectra = sum(len(c) for c in all_coords)
    print(f"\nPooled across {total_spectra:,} spectra from {len(args.input)} section(s):")
    print(f"  Global median RMS: {global_median_rms:.4f}")
    print(f"  Global median TIC: {global_median_tic:.4f}")

    # === PASS 2: write requested outputs ===
    print("\n" + "=" * 60)
    print(f"PASS 2: Writing {args.norm}-normalized imzML files")
    print("=" * 60)

    for d_path, coords, metadata, rms_values, tic_values, output_prefix in zip(
            args.input, all_coords, all_metadata, all_rms, all_tic, args.output):

        out_dir = os.path.dirname(output_prefix)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        targets = []
        if args.norm == 'rms':
            targets.append(('rms', global_median_rms, rms_values, output_prefix + '.imzML'))
        elif args.norm == 'tic':
            targets.append(('tic', global_median_tic, tic_values, output_prefix + '.imzML'))
        else:
            targets.append(('rms', global_median_rms, rms_values, output_prefix + '_rms.imzML'))
            targets.append(('tic', global_median_tic, tic_values, output_prefix + '_tic.imzML'))

        write_normalized(d_path, coords, metadata, api, targets, output_prefix,
                         mode=args.mode, progress_interval=args.progress,
                         recalibrated=args.use_recalibrated_state)

    elapsed = time.time() - t_total
    print(f"\nTotal time: {elapsed:.1f}s ({elapsed/60:.1f}min)")


if __name__ == '__main__':
    main()
