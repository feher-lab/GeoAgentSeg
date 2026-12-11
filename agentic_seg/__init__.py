"""Segmentation by agentic selection: the structure-independent layer.

A task is described by a :class:`TaskSpec`. Label-free classical operators enumerate
exact geometric options, a general vision-language model (or, without a model, a
declarative position prior) chooses among them, and a deterministic controller
validates, bounds and records every decision.

The maxillary-sinus pipeline in ``sinus_vlm`` is the first instance and is used
unchanged (``agentic_seg.instances.maxillary_sinus``); nothing in this package
edits or monkeypatches it. ``sinus_vlm`` is read from the sinus project next to
this one (see ``_sinus.py``); it also supplies the CT loader, the model adapters,
the audit journal and the metric code.
"""
from ._sinus import locate as _locate_sinus_project

SINUS_PROJECT = _locate_sinus_project()      # None: only `download` and `list`-style commands work
from .spec import Prior, Proposer, Target, TaskSpec, Trim, Window, load_task_file
from .registry import get_task, list_tasks, register_task
from .pipeline import run_task

__version__ = '0.1.0'
__all__ = ['Prior', 'Proposer', 'Target', 'TaskSpec', 'Trim', 'Window', 'load_task_file',
           'get_task', 'list_tasks', 'register_task', 'run_task']
