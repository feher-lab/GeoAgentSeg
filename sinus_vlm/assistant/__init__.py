"""LangChain / LangGraph assistant: clinical summaries, follow-up questions and a
multi-agent pipeline that turns a physician's free-text adjustment request into a
bounded segmentation edit (side, plane, slice range, operation)."""
import os

# Privacy: CT images and clinical text must never be sent to a tracing service.
for _name in ('LANGCHAIN_TRACING_V2', 'LANGSMITH_TRACING', 'LANGCHAIN_TRACING'):
    os.environ[_name] = 'false'
