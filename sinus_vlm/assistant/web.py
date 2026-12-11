"""Web tool: answer a general question with the model's OWN built-in web search.

No separate search service or key: the request goes to the same provider as every other
call, with that provider's search tool switched on.

    OpenAI (api.openai.com)      Responses API, tool {"type": "web_search"}
    Anthropic                    Messages API, tool web_search_20250305
    Google Gemini                generateContent, tool google_search
    OpenRouter                   chat completions, plugin "web"
    Alibaba DashScope (Qwen)     chat completions, enable_search
    anything else (local models) not available -> the user is told so

Privacy: only the user's question is sent, after removing the case file name and paths.
No case facts, measurements, images or identity fields are included. The tool is used only
when the user has allowed web search. Answers carry their sources and are general
information, not a statement about this patient.
"""
import re

from .. import api_clients

PROMPT = ('Answer the question using a web search. Be concise (at most 8 sentences), factual, and say when sources '
          'disagree or the evidence is weak. This is general information, not advice about a specific patient. '
          'Speak naturally, like a colleague who just looked it up; if you could not find a reliable answer, say so honestly. '
          'Reply in the language of the question.\n\nQuestion: ')
WEB_WORDS = re.compile(r'\b(search|look ?up|google|online|on the (web|internet)|latest|recent|news|guideline|literature|'
                       r'paper|pubmed|according to)\b|联网|上网|网上|搜索|搜一下|查一下|查询|最新|指南|文献|论文', re.I)


class WebSearchUnavailable(RuntimeError):
    pass


def scrub(question, case_name=None):
    """Remove file names and paths so nothing about the case leaves with the query."""
    text = re.sub(r'(?:[A-Za-z]:[\\/]|\\\\|/)[^\s"\'，。；;]+', ' ', str(question))
    if case_name:
        for token in {str(case_name), str(case_name).split('.')[0]}:
            if len(token) >= 3:
                text = re.sub(re.escape(token), ' ', text, flags=re.I)
    return re.sub(r'\s+', ' ', text).strip()[:1000]


def _sources(pairs):
    seen, out = set(), []
    for url, title in pairs:
        if isinstance(url, str) and url.startswith('http') and url not in seen:
            seen.add(url); out.append(dict(url=url, title=str(title or url)[:160]))
    return out[:8]


def supported(config):
    """Name of the search route for this model configuration, or None."""
    fmt = getattr(config, 'api_format', 'chat-completions')
    base = str(getattr(config, 'base_url', '')).lower()
    if fmt == 'anthropic-messages':
        return 'anthropic'
    if fmt == 'gemini-generate-content':
        return 'gemini'
    if 'api.openai.com' in base:
        return 'openai'
    if 'openrouter.ai' in base:
        return 'openrouter'
    if 'dashscope' in base:
        return 'dashscope'
    return None


def search(config, question, *, case_name=None, post=None):
    """Returns dict(text, sources=[{url, title}], route, query). Raises WebSearchUnavailable."""
    route = supported(config)
    if route is None:
        raise WebSearchUnavailable('The connected model has no built-in web search (local models and most '
                                   'OpenAI-compatible services do not). Use an OpenAI, Claude, Gemini, OpenRouter or Qwen model for web questions.')
    post = post or api_clients.post_json
    query = scrub(question, case_name)
    prompt = PROMPT + query
    timeout = max(60, int(getattr(config, 'timeout', 120)))
    pairs, text = [], ''
    if route == 'openai':
        response = post(config.base_url + '/responses', dict(model=config.model, input=prompt, tools=[dict(type='web_search')]),
                        config.api_key, timeout)
        for item in response.get('output') or []:
            for part in (item.get('content') or []) if item.get('type') == 'message' else []:
                if part.get('type') == 'output_text':
                    text += part.get('text') or ''
                    pairs += [(a.get('url'), a.get('title')) for a in part.get('annotations') or [] if a.get('type') == 'url_citation']
    elif route == 'anthropic':
        body = dict(model=config.model, max_tokens=1500, messages=[dict(role='user', content=prompt)],
                    tools=[dict(type='web_search_20250305', name='web_search', max_uses=3)])
        response = post(config.base_url + '/messages', body, None, timeout,
                        extra_headers={'x-api-key': config.api_key, 'anthropic-version': api_clients.ANTHROPIC_VERSION})
        for block in response.get('content') or []:
            if block.get('type') == 'text':
                text += block.get('text') or ''
                pairs += [(c.get('url'), c.get('title')) for c in block.get('citations') or []]
            elif block.get('type') == 'web_search_tool_result' and isinstance(block.get('content'), list):
                pairs += [(r.get('url'), r.get('title')) for r in block['content'] if isinstance(r, dict)]
    elif route == 'gemini':
        from urllib.parse import quote
        model = config.model.removeprefix('models/')
        body = dict(contents=[dict(role='user', parts=[dict(text=prompt)])], tools=[dict(google_search={})])
        response = post(config.base_url + '/models/' + quote(model, safe='') + ':generateContent', body, None, timeout,
                        extra_headers={'x-goog-api-key': config.api_key})
        candidate = (response.get('candidates') or [{}])[0]
        text = ''.join(p.get('text', '') for p in candidate.get('content', {}).get('parts', []) if not p.get('thought'))
        pairs = [(c.get('web', {}).get('uri'), c.get('web', {}).get('title'))
                 for c in (candidate.get('groundingMetadata') or {}).get('groundingChunks') or []]
    else:
        body = dict(model=config.model, messages=[dict(role='user', content=prompt)])
        body.update(dict(plugins=[dict(id='web')]) if route == 'openrouter' else dict(enable_search=True))
        response = post(config.base_url + '/chat/completions', body, config.api_key, timeout)
        message = (response.get('choices') or [{}])[0].get('message', {})
        text = message.get('content') or ''
        pairs = [(a.get('url_citation', {}).get('url'), a.get('url_citation', {}).get('title'))
                 for a in message.get('annotations') or []]
    text = str(text).strip()
    if not text:
        raise WebSearchUnavailable('The model returned no answer for the web search.')
    return dict(text=text, sources=_sources(pairs), route=route, query=query)
