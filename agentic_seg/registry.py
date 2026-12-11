"""Named tasks: built-in ones, plus JSON task files dropped into ``<project>/tasks``."""
from __future__ import annotations

from pathlib import Path

_TASKS = {}
_LOADED = False
PROJECT_TASKS = Path(__file__).resolve().parent.parent / 'tasks'


def register_task(task, *, replace=False):
    """Register a Task, or a TaskSpec (run by the standard flow)."""
    from .pipeline import Task
    from .spec import TaskSpec
    if isinstance(task, TaskSpec):
        task = Task(task)
    if task.name in _TASKS and not replace:
        raise ValueError(f'Task {task.name!r} is already registered.')
    _TASKS[task.name] = task
    return task


def _load():
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    from . import tasks          # noqa: F401  (registers the built-in tasks)
    from .spec import load_task_file
    if PROJECT_TASKS.is_dir():
        for path in sorted(PROJECT_TASKS.glob('*.json')):
            try:
                spec = load_task_file(path)
            except ValueError as error:      # one bad file must not hide every other task
                import warnings
                warnings.warn(f'Task file {path.name} was skipped: {error}')
                continue
            if spec.name not in _TASKS:
                register_task(spec)


def get_task(name):
    """A registered task by name, or a task described by a JSON file path."""
    _load()
    if name in _TASKS:
        return _TASKS[name]
    if str(name).lower().endswith('.json'):
        from .pipeline import Task
        from .spec import load_task_file
        return Task(load_task_file(name))
    raise ValueError(f'Unknown task {name!r}. Available: {", ".join(sorted(_TASKS))}.')


def list_tasks():
    _load()
    return [_TASKS[name] for name in sorted(_TASKS)]
