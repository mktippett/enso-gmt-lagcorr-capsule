#!/usr/bin/env python
"""Compare freshly built outputs with the committed reference copies.

`make verify` rebuilds figures/ and values/ into .verify/ and runs this script:

  * values   text files, must be character-identical;
  * figures  byte-identical, or else compared pixel by pixel (PDFs are rendered
             with pdftoppm at 150 dpi).

A figure passes as WITHIN-TOL when fewer than 2% of its pixels differ, which
allows for text and line rendering that varies across platforms.

Usage: python scripts/verify.py <built_root>
Exit status is 0 if every output is EXACT or WITHIN-TOL.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PIXEL_FRAC_TOL = 0.02
DPI = 150


def pixels(path, tmp):
    """RGB pixel array in 0–1 of a PNG or a single-page PDF."""
    if path.suffix == '.pdf':
        out = Path(tmp) / 'page'
        subprocess.run(['pdftoppm', '-png', '-r', str(DPI), '-singlefile', str(path), str(out)],
                       check=True, capture_output=True)
        path = out.with_suffix('.png')
    return mpimg.imread(path)[..., :3].astype(float)


def compare_figure(ref, built, tmp):
    if ref.read_bytes() == built.read_bytes():
        return 'EXACT', 'byte-identical'
    a, b = pixels(ref, tmp), pixels(built, tmp)
    if a.shape != b.shape:
        return 'FAIL', f'image size {a.shape[:2]} vs {b.shape[:2]}'
    frac = float((np.abs(a - b).max(axis=-1) > 1 / 255).mean())
    if frac == 0:
        return 'EXACT', 'pixel-identical'
    return ('WITHIN-TOL' if frac < PIXEL_FRAC_TOL else 'FAIL'), f'{frac:.3%} of pixels differ'


def compare_text(ref, built, tmp):
    same = ref.read_bytes() == built.read_bytes()
    return ('EXACT', 'character-identical') if same else ('FAIL', 'text differs')


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    built_root = Path(sys.argv[1])
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for folder, compare in [('values', compare_text), ('figures', compare_figure)]:
            refs = {p.name for p in (ROOT / folder).iterdir() if not p.name.startswith('.')}
            new = {p.name for p in (built_root / folder).iterdir()}
            for name in sorted(refs | new):
                if name not in new:
                    status, detail = 'FAIL', 'not built'
                elif name not in refs:
                    status, detail = 'FAIL', 'no reference copy'
                else:
                    status, detail = compare(ROOT / folder / name, built_root / folder / name, tmp)
                results.append(status)
                print(f'  {status:<11}{folder}/{name:<58}{detail}')
    counts = {s: results.count(s) for s in ('EXACT', 'WITHIN-TOL', 'FAIL')}
    print(f"{counts['EXACT']} exact, {counts['WITHIN-TOL']} within tolerance, "
          f"{counts['FAIL']} failed (of {len(results)} outputs)")
    return 1 if counts['FAIL'] or not results else 0


if __name__ == '__main__':
    raise SystemExit(main())
