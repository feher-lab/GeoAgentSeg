"""LangChain chat model over the project's own provider adapters.

Using a custom ``BaseChatModel`` keeps ONE transport layer for every agent: any
OpenAI-compatible / Claude / Gemini / local model, keys only from local files,
audit logging with redaction, image budgets and JSON recovery (see vlm.py and
model_io.py). Agents are ordinary LangChain runnables built on this model.
"""
import json
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ConfigDict, Field


def human_images(paths):
    """additional_kwargs for a HumanMessage carrying local PNG evidence."""
    return {'image_paths': [str(Path(p)) for p in paths]}


class SinusChatModel(BaseChatModel):
    """Single-request chat model; conversation turns are flattened into one prompt."""
    model_config = ConfigDict(arbitrary_types_allowed=True)

    api_config: Any = Field(repr=False, exclude=True)
    role: str = 'assistant'
    json_schema: dict | None = None        # JSON schema -> structured reply
    free_text: bool = False                # natural-language reply (reports, answers)

    @property
    def _llm_type(self) -> str:
        return 'sinus-vlm-adapter'

    @property
    def _identifying_params(self):
        return dict(role=self.role, provider=getattr(self.api_config, 'provider', None),
                    model=getattr(self.api_config, 'model', None))

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        from .. import vlm
        system, transcript, images = [], [], []
        for message in messages:
            text = message.content if isinstance(message.content, str) else json.dumps(message.content, ensure_ascii=False)
            if message.type == 'system':
                system.append(text)
            else:
                speaker = {'human': 'PHYSICIAN', 'ai': 'ASSISTANT'}.get(message.type, message.type.upper())
                transcript.append(f'{speaker}: {text}')
            images += [Path(p) for p in (message.additional_kwargs or {}).get('image_paths', [])]
        header = (system[0].split('\n', 1)[0] if system else self.role.upper()).strip()
        body = '\n\n'.join(system)[len(header):].lstrip('\n') if system else ''
        prompt = header + '\n' + body + ('\n\nConversation:\n' + '\n'.join(transcript) if transcript else '')
        if self.free_text:
            raw, metadata = vlm._request_model(self.api_config, prompt, images, free_text=True)
        else:
            raw, metadata = vlm._request_model(self.api_config, prompt, images,
                                               output_schema=self.json_schema or {'type': 'object'})
        message = AIMessage(content=raw if isinstance(raw, str) else json.dumps(raw),
                            response_metadata={k: metadata.get(k) for k in ('provider', 'model', 'response_id', 'usage')
                                               if isinstance(metadata, dict)})
        return ChatResult(generations=[ChatGeneration(message=message)])


def chat_model(api_config, role, schema=None, free_text=False):
    return SinusChatModel(api_config=api_config, role=role, json_schema=schema, free_text=free_text)
