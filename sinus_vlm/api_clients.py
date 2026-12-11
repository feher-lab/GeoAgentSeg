"""Commercial API transports and protocol adapters, independent of CT algorithms.

Adapters receive a model-neutral request and an injected HTTP callable. They do
not load credentials, select anatomy, execute local models, or retry paid calls.
"""
from dataclasses import dataclass
from typing import Any, Callable, Protocol
import json
import re
from urllib import request as http, error as http_error
from urllib.parse import urlparse,quote,urlencode
from .audit import record_transport_response

ANTHROPIC_VERSION='2026-10-21'
MAX_MODEL_PAGES=5
# Obvious non-chat endpoints returned by OpenAI-compatible /models listings.
_NON_CHAT_MODEL=re.compile(r'(embed|tts|whisper|dall-e|moderation|transcri|realtime|audio|rerank|speech|davinci|babbage)',re.I)


class _NoRedirect(http.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None


class APIRequestError(RuntimeError):
    def __init__(self,status_code,error_code=None):
        self.status_code=status_code
        self.error_code=error_code
        hint={401:'API key was rejected; check the saved key.',
              403:'The account/project lacks permission for this request.',
              404:'API endpoint or model was not found; check model access.',
              429:'Quota, billing or rate limit reached; check account status.'}.get(status_code,
                   'Check endpoint, model and request format.')
        code=f' ({error_code})' if error_code else ''
        super().__init__(f'VLM server returned HTTP {status_code}{code}. {hint}')


REFUSAL_CODES=('data_inspection_failed','datainspectionfailed','content_filter','content_policy_violation',
               'image_safety','prohibited_content','responsible_ai_policy')


def provider_refused(error):
    """True when the provider's content filter refused this one request (e.g. DashScope
    ``data_inspection_failed``). That is about the input, not the account: the case
    continues without this step and the run goes on with the next case."""
    text=(str(getattr(error,'error_code','') or '')+' '+str(error)).lower()
    return any(code in text for code in REFUSAL_CODES)


def post_json(url,body,key=None,timeout=180,*,extra_headers=None):
    """Single JSON POST; keep authentication out of URLs and error messages."""
    parsed=urlparse(url)
    if parsed.scheme not in ('http','https') or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('Endpoint must be an http(s) URL without credentials/query/fragment.')
    headers={'Content-Type':'application/json'}
    if key: headers['Authorization']='Bearer '+key
    if extra_headers:
        for name,value in extra_headers.items():
            if not isinstance(name,str) or not isinstance(value,str) or any(c in name+value for c in '\r\n'):
                raise ValueError('Invalid API authentication headers.')
        headers.update(extra_headers)
    req=http.Request(url,json.dumps(body).encode('utf-8'),headers,method='POST')
    try:
        with http.build_opener(_NoRedirect()).open(req,timeout=timeout) as response:
            raw=response.read().decode('utf-8',errors='replace')
            record_transport_response(http_status=getattr(response,'status',None),raw_http_text=raw)
            payload=json.loads(raw)
            record_transport_response(provider_response=payload)
            return payload
    except http_error.HTTPError as e:
        code=None
        raw=e.read().decode('utf-8',errors='replace')
        record_transport_response(http_status=e.code,raw_http_text=raw)
        try:
            value=json.loads(raw)['error'].get('code')
            if isinstance(value,str) and re.fullmatch('[a-z0-9_]{1,80}',value): code=value
        except (ValueError,KeyError,AttributeError,TypeError): pass
        raise APIRequestError(e.code,code) from None
    except http_error.URLError:
        raise RuntimeError('Cannot reach VLM server; check address and whether the server is running.') from None


def get_json(url,key=None,timeout=30,*,extra_headers=None,params=None):
    """Single JSON GET for metadata (model lists). Never sends CT data.

    Query parameters carry only pagination values; credentials stay in headers.
    """
    parsed=urlparse(url)
    from .config import is_local_endpoint
    secure=parsed.scheme=='https' or (parsed.scheme=='http' and is_local_endpoint(url))
    if not secure or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('Endpoint must be an https URL (http only for local/LAN) without credentials/query/fragment.')
    if params:
        url=url+'?'+urlencode({k:v for k,v in params.items() if v is not None})
    headers={'Accept':'application/json'}
    if key: headers['Authorization']='Bearer '+key
    if extra_headers:
        for name,value in extra_headers.items():
            if not isinstance(name,str) or not isinstance(value,str) or any(c in name+value for c in '\r\n'):
                raise ValueError('Invalid API authentication headers.')
        headers.update(extra_headers)
    req=http.Request(url,headers=headers,method='GET')
    try:
        with http.build_opener(_NoRedirect()).open(req,timeout=timeout) as response:
            return json.loads(response.read().decode('utf-8',errors='replace'))
    except http_error.HTTPError as e:
        code=None
        try:
            value=json.loads(e.read().decode('utf-8',errors='replace'))['error'].get('code')
            if isinstance(value,str) and re.fullmatch('[a-z0-9_]{1,80}',value): code=value
        except (ValueError,KeyError,AttributeError,TypeError): pass
        raise APIRequestError(e.code,code) from None
    except http_error.URLError:
        raise RuntimeError('Cannot reach the API server; check the address and network.') from None
    except ValueError:
        raise RuntimeError('The API server returned a non-JSON model list.') from None


@dataclass(frozen=True)
class ModelInfo:
    """One entry of a provider's model listing; ``id`` is what requests use."""
    id: str
    label: str|None = None


@dataclass(frozen=True)
class ModelRequest:
    """Images are base64 PNG bytes, never provider-specific message blocks."""
    prompt: str
    images: tuple[str,...] = ()
    output_schema: dict | None = None
    check: bool = False


@dataclass(frozen=True)
class ModelResult:
    """Small normalized response; no credentials or provider raw envelope."""
    text: str | None
    returned_model: str | None = None
    response_id: str | None = None
    finish_reason: str | None = None
    usage: Any = None

    @property
    def truncated(self):
        return self.finish_reason in ('length','max_tokens','MAX_TOKENS')


Transport = Callable[...,dict]


class APIAdapter(Protocol):
    api_format: str

    def complete(self,config,request:ModelRequest,transport:Transport) -> ModelResult:
        """Perform exactly one commercial API request via the supplied transport."""
        ...

    def list_models(self,config,get:Callable[...,dict]) -> list[ModelInfo]:
        """List model IDs via the provider's metadata endpoint (no generation)."""
        ...


class ChatCompletionsAdapter:
    api_format='chat-completions'

    def complete(self,config,request,transport):
        content=request.prompt if request.check else [dict(type='text',text=request.prompt)]+[
            dict(type='image_url',image_url=dict(url='data:image/png;base64,'+image)) for image in request.images]
        body=dict(model=config.model,messages=[dict(role='user',content=content)])
        if request.check: body['max_completion_tokens']=64
        if config.json_mode: body['response_format']=dict(type='json_object')
        for key,value in (getattr(config,'extra_body',None) or {}).items():
            body.setdefault(key,value)
        # Four positional arguments intentionally preserve compatible transport seams.
        response=transport(config.base_url+'/chat/completions',body,config.api_key,config.timeout)
        choices=response.get('choices')
        if not isinstance(choices,list) or not choices:
            raise ValueError('API returned no completion choices.')
        raw=choices[0].get('message',{}).get('content')
        if isinstance(raw,list):
            raw=''.join(block.get('text','') for block in raw
                        if block.get('type')=='text' and isinstance(block.get('text'),str))
        return ModelResult(raw,response.get('model'),response.get('id'),choices[0].get('finish_reason'),response.get('usage'))

    def list_models(self,config,get):
        response=get(config.base_url+'/models',config.api_key,min(config.timeout,60))
        rows=response.get('data') if isinstance(response,dict) else None
        if not isinstance(rows,list):
            raise ValueError('The service did not return an OpenAI-compatible model list.')
        return [ModelInfo(row['id']) for row in rows if isinstance(row,dict) and isinstance(row.get('id'),str)
                and row['id'].strip() and not _NON_CHAT_MODEL.search(row['id'])]


def anthropic_schema(schema):
    """Strip unsupported wire constraints; caller still validates the full schema."""
    if isinstance(schema,list): return [anthropic_schema(item) for item in schema]
    if not isinstance(schema,dict): return schema
    output={key:anthropic_schema(value) for key,value in schema.items()
            if key not in ('minimum','maximum','maxItems','minLength','maxLength')}
    if output.get('type')=='object': output['additionalProperties']=False
    return output


class AnthropicMessagesAdapter:
    api_format='anthropic-messages'

    def complete(self,config,request,transport):
        content=[dict(type='image',source=dict(type='base64',media_type='image/png',data=image))
                 for image in request.images]
        content.append(dict(type='text',text=request.prompt))
        body=dict(model=config.model,max_tokens=128 if request.check else 2048,
                  messages=[dict(role='user',content=content)])
        if config.json_mode:
            body['output_config']=dict(format=dict(type='json_schema',schema=anthropic_schema(request.output_schema)))
        response=transport(config.base_url+'/messages',body,None,config.timeout,
            extra_headers={'x-api-key':config.api_key,'anthropic-version':ANTHROPIC_VERSION})
        raw=''.join(block.get('text','') for block in response.get('content',[])
                    if block.get('type')=='text' and isinstance(block.get('text'),str))
        return ModelResult(raw,response.get('model'),response.get('id'),response.get('stop_reason'),response.get('usage'))

    def list_models(self,config,get):
        models,after=[],None
        for _ in range(MAX_MODEL_PAGES):
            response=get(config.base_url+'/models',None,min(config.timeout,60),
                extra_headers={'x-api-key':config.api_key,'anthropic-version':ANTHROPIC_VERSION},
                params=dict(limit=1000,after_id=after))
            rows=response.get('data') if isinstance(response,dict) else None
            if not isinstance(rows,list):
                raise ValueError('Claude API did not return a model list.')
            models+=[ModelInfo(row['id'],row.get('display_name') if isinstance(row.get('display_name'),str) else None)
                     for row in rows if isinstance(row,dict) and isinstance(row.get('id'),str) and row['id'].strip()]
            after=response.get('last_id')
            if not response.get('has_more') or not isinstance(after,str):
                break
        return models


class GeminiGenerateContentAdapter:
    api_format='gemini-generate-content'

    def complete(self,config,request,transport):
        model=config.model.removeprefix('models/')
        if not model: raise ValueError('Gemini model ID is empty.')
        parts=[dict(text=request.prompt)]+[
            dict(inlineData=dict(mimeType='image/png',data=image)) for image in request.images]
        generation=dict(maxOutputTokens=512 if request.check else 4096)
        if config.json_mode: generation['responseMimeType']='application/json'
        body=dict(contents=[dict(role='user',parts=parts)],generationConfig=generation)
        response=transport(config.base_url+'/models/'+quote(model,safe='')+':generateContent',body,None,
                           config.timeout,extra_headers={'x-goog-api-key':config.api_key})
        candidates=response.get('candidates')
        if not isinstance(candidates,list) or not candidates:
            raise ValueError('Gemini returned no content candidates; the request may have been blocked.')
        raw=''.join(part['text'] for part in candidates[0].get('content',{}).get('parts',[])
                    if isinstance(part.get('text'),str) and not part.get('thought',False))
        return ModelResult(raw,response.get('modelVersion'),response.get('responseId'),
                           candidates[0].get('finishReason'),response.get('usageMetadata'))

    def list_models(self,config,get):
        models,token=[],None
        for _ in range(MAX_MODEL_PAGES):
            response=get(config.base_url+'/models',None,min(config.timeout,60),
                extra_headers={'x-goog-api-key':config.api_key},params=dict(pageSize=1000,pageToken=token))
            rows=response.get('models') if isinstance(response,dict) else None
            if not isinstance(rows,list):
                raise ValueError('Gemini API did not return a model list.')
            for row in rows:
                if not isinstance(row,dict) or not isinstance(row.get('name'),str):
                    continue
                methods=row.get('supportedGenerationMethods')
                if isinstance(methods,list) and 'generateContent' not in methods:
                    continue
                ident=row['name'].removeprefix('models/').strip()
                if ident:
                    label=row.get('displayName') if isinstance(row.get('displayName'),str) else None
                    models.append(ModelInfo(ident,label))
            token=response.get('nextPageToken')
            if not isinstance(token,str) or not token:
                break
        return models


ADAPTER_REGISTRY: dict[str,APIAdapter] = {
    adapter.api_format:adapter for adapter in (
        ChatCompletionsAdapter(),AnthropicMessagesAdapter(),GeminiGenerateContentAdapter())}


def list_models(config,get=None):
    """Return the account's model IDs for one saved/typed configuration.

    Uses the protocol's metadata endpoint only (no prompt, no CT, no tokens).
    Duplicates are removed while preserving provider order.
    """
    adapter=get_adapter(getattr(config,'api_format','chat-completions'))
    rows=adapter.list_models(config,get or get_json)
    unique={}
    for row in rows:
        unique.setdefault(row.id,row)
    return list(unique.values())


def get_adapter(api_format) -> APIAdapter:
    """Resolve protocol without tying model/catalog or task logic to wire format."""
    try:
        return ADAPTER_REGISTRY[api_format]
    except (KeyError,TypeError):
        raise ValueError('Unsupported commercial API format.') from None
