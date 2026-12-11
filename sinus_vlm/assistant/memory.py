"""Per-case conversation memory as a LangChain chat-message history (JSONL on disk).

Each entry: role (user/assistant), kind (text, report, proposal, status, error),
content, optional turn_id. The UI renders entries; agents read the recent text as
LangChain messages for follow-up questions.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import AIMessage, HumanMessage


class CaseChatHistory(BaseChatMessageHistory):
    def __init__(self, job_dir):
        self.path = Path(job_dir) / 'assistant' / 'chat.jsonl'

    def entries(self):
        if not self.path.exists():
            return []
        rows = []
        for line in self.path.read_text(encoding='utf-8').splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
        return rows

    def append(self, role, content, kind='text', **meta):
        from ..audit import sanitize
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = sanitize(dict(id=uuid4().hex[:12], time_utc=datetime.now(timezone.utc).isoformat(),
                              role=role, kind=kind, content=content, **meta))
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + '\n')
        return entry

    def has(self, kind, **match):
        return any(e.get('kind') == kind and all(e.get(k) == v for k, v in match.items()) for e in self.entries())

    # LangChain interface -------------------------------------------------
    @property
    def messages(self):
        output = []
        for entry in self.entries():
            if entry.get('kind') in ('status', 'error') or entry.get('private'):
                continue        # private = shown on this computer only (e.g. identity fields)
            cls = HumanMessage if entry['role'] == 'user' else AIMessage
            output.append(cls(content=entry['content']))
        return output

    def add_message(self, message):
        self.append('user' if message.type == 'human' else 'assistant', message.content)

    def clear(self):
        if self.path.exists():
            self.path.unlink()
