"""Editable commercial vision API presets; availability depends on each account.

The model choices are suggestions, never a validation allowlist. Users can enter
new model IDs and regional API roots without changing the segmentation pipeline.
Provider documentation was checked on 2026-10-22.
"""

PROVIDERS = {
    'openai': {
        'label': 'OpenAI',
        'base_url': 'https://api.openai.com/v1',
        'api_format': 'chat-completions',
        'models': ['gpt-6.1-sol', 'gpt-6-astra'],
        'docs_url': 'https://developers.openai.com/api/docs/models',
        'json_mode': True,
    },
    'anthropic': {
        'label': 'Anthropic · Claude',
        'base_url': 'https://api.anthropic.com/v1',
        'api_format': 'anthropic-messages',
        'models': ['claude-sonnet-5-5', 'claude-opus-5-5', 'claude-haiku-5-5'],
        'docs_url': 'https://platform.claude.com/docs/en/models/overview',
        'json_mode': True,
    },
    'google': {
        'label': 'Google · Gemini',
        'base_url': 'https://generativelanguage.googleapis.com/v1beta',
        'api_format': 'gemini-generate-content',
        'models': ['gemini-3.8-flash', 'gemini-3.5-flash-lite', 'gemini-3.1-pro-preview'],
        'docs_url': 'https://ai.google.dev/gemini-api/docs/models',
        'json_mode': True,
    },
    'qwen': {
        'label': '阿里云 · 通义千问 Qwen',
        'base_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
        'api_format': 'chat-completions',
        'models': ['qwen3-vl-plus'],
        'docs_url': 'https://www.alibabacloud.com/help/en/model-studio/qwen-vl-compatible-with-openai',
        'json_mode': True,
        'note': '默认北京地址；可按账号地区改为国际或 Workspace 专属地址，须使用该地区的 key。',
    },
    'zhipu': {
        'label': '智谱 · GLM',
        'base_url': 'https://open.bigmodel.cn/api/paas/v4',
        'api_format': 'chat-completions',
        'models': ['glm-4.6v', 'glm-4.6v-flashx', 'glm-4.6v-flash'],
        'docs_url': 'https://docs.bigmodel.cn/cn/guide/models/vlm/glm-4.6v',
        'json_mode': True,
    },
    'deepseek': {
        'label': 'DeepSeek',
        'base_url': 'https://api.deepseek.com',
        'api_format': 'chat-completions',
        'models': ['deepseek-flash'],
        'docs_url': 'https://api-docs.deepseek.com/guides/vision/',
        'json_mode': True,
    },
    'custom': {
        'label': '其他商业 API / 自定义兼容接口',
        'base_url': '',
        'api_format': 'chat-completions',
        'models': [],
        'docs_url': '',
        'json_mode': True,
    },
}
