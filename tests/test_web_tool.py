"""Web tool: the model's own search, per provider; only the scrubbed question leaves."""
from types import SimpleNamespace

import pytest

from sinus_vlm.assistant import web


def cfg(fmt='chat-completions', base='https://api.openai.com/v1'):
    return SimpleNamespace(api_format=fmt, base_url=base, model='m', api_key='sk-test', timeout=30)


def test_only_the_question_is_sent_without_file_names_or_paths():
    q = web.scrub('look up D:\\Data\\P004_img.nrrd guidelines for P004_img maxillary sinusitis', 'P004_img.nrrd')
    assert 'P004' not in q and 'D:' not in q and 'guidelines' in q and 'maxillary sinusitis' in q


def test_each_provider_uses_its_own_search_tool_and_sources_are_returned():
    seen = {}
    def post(url, body, key=None, timeout=None, **kwargs):
        seen.update(url=url, body=body, key=key, headers=kwargs.get('extra_headers'))
        return responses[seen['route']]
    responses = dict(
        openai=dict(output=[dict(type='web_search_call'), dict(type='message', content=[dict(type='output_text', text='Answer A',
               annotations=[dict(type='url_citation', url='https://a.org/x', title='A'), dict(type='url_citation', url='https://a.org/x', title='A')])])]),
        anthropic=dict(content=[dict(type='web_search_tool_result', content=[dict(url='https://b.org', title='B')]),
                                dict(type='text', text='Answer B', citations=[dict(url='https://b.org/2', title='B2')])]),
        gemini=dict(candidates=[dict(content=dict(parts=[dict(text='Answer C')]),
                                     groundingMetadata=dict(groundingChunks=[dict(web=dict(uri='https://c.org', title='C'))]))]),
        openrouter=dict(choices=[dict(message=dict(content='Answer D', annotations=[dict(url_citation=dict(url='https://d.org', title='D'))]))]),
        dashscope=dict(choices=[dict(message=dict(content='Answer E'))]))
    cases = dict(openai=cfg(), anthropic=cfg('anthropic-messages', 'https://api.anthropic.com/v1'),
                 gemini=cfg('gemini-generate-content', 'https://generativelanguage.googleapis.com/v1beta'),
                 openrouter=cfg(base='https://openrouter.ai/api/v1'), dashscope=cfg(base='https://dashscope.aliyuncs.com/compatible-mode/v1'))
    for route, config in cases.items():
        seen['route'] = route
        found = web.search(config, 'latest sinusitis guideline for P004_img', case_name='P004_img.nrrd', post=post)
        assert found['route'] == route and found['text'].startswith('Answer') and 'P004' not in str(seen['body'])
    seen['route'] = 'openai'
    assert web.search(cases['openai'], 'q', post=post) and seen['url'].endswith('/responses') and seen['body']['tools'] == [dict(type='web_search')]
    seen['route'] = 'openai'
    assert web.search(cases['openai'], 'q', post=post)['sources'] == [dict(url='https://a.org/x', title='A')]
    seen['route'] = 'anthropic'
    found = web.search(cases['anthropic'], 'q', post=post)
    assert seen['body']['tools'][0]['type'].startswith('web_search') and seen['headers']['x-api-key'] == 'sk-test'
    assert [s['url'] for s in found['sources']] == ['https://b.org', 'https://b.org/2']


def test_models_without_built_in_search_say_so():
    with pytest.raises(web.WebSearchUnavailable, match='no built-in web search'):
        web.search(cfg(base='http://localhost:11434/v1'), 'anything', post=lambda *a, **k: {})
    with pytest.raises(web.WebSearchUnavailable, match='no answer'):
        web.search(cfg(), 'q', post=lambda *a, **k: dict(output=[]))
