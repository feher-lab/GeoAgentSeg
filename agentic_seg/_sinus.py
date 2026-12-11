"""Where the maxillary-sinus project is.

The generic layer does not copy the CT loader, the model adapters, the audit journal
or the metric code: it uses the ones in ``sinus_vlm``, which lives in the sinus project
(``VLM-Seg-Sinus``) and is not changed from here. That project is looked for, in order:

1. ``sinus_vlm`` already importable (installed, or this package sits inside the project);
2. the folder named by the environment variable ``SINUS_PROJECT``;
3. a folder ``VLM-Seg-Sinus`` next to this project.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

SIBLING = 'VLM-Seg-Sinus'
HELP = ('The sinus project (the folder that contains "sinus_vlm") was not found. Keep VLM-Seg-Sinus next to this '
        'folder, or set the environment variable SINUS_PROJECT to its path.')


def locate():
    """Make ``sinus_vlm`` importable; returns the project folder, or None when it is not found."""
    here = Path(__file__).resolve().parents[1]
    candidates = []
    if os.environ.get('SINUS_PROJECT'):
        candidates.append(Path(os.environ['SINUS_PROJECT']))
    candidates += [here, here.parent / SIBLING]
    for folder in candidates:
        if (folder / 'sinus_vlm' / '__init__.py').is_file():
            if str(folder) not in sys.path:
                sys.path.insert(0, str(folder))
            return folder.resolve()
    spec = importlib.util.find_spec('sinus_vlm')
    if spec is not None and spec.origin:
        return Path(spec.origin).resolve().parents[1]
    return None


def require():
    folder = locate()
    if folder is None:
        raise ModuleNotFoundError(HELP, name='sinus_vlm')
    return folder
