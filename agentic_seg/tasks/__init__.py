"""Built-in tasks. Importing this package registers them."""
from ..registry import register_task
from ..instances import maxillary_sinus as _sinus_instance
from . import chest, maxillary_sinus, nasal_airway, nasal_cavity, nasopharynx, stones

register_task(_sinus_instance.INSTANCE, replace=True)
for _module in (maxillary_sinus, nasopharynx, nasal_airway, chest, stones, nasal_cavity):
    for _task in _module.TASKS:
        register_task(_task, replace=True)
