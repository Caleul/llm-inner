"""Freeze checkpoint defaults and explicitly authorized chat choices at build time."""
import hashlib
import json
from pathlib import Path


def freeze(checkpoint, *, thinking, seed, max_new_tokens):
    checkpoint=Path(checkpoint)
    if type(thinking) is not bool or type(seed) is not int or not 0<=seed<2**64:
        raise ValueError('Explicit thinking and unsigned seed required')
    config_path=checkpoint/'config.json'
    generation_path=checkpoint/'generation_config.json'
    tokenizer_path=checkpoint/'tokenizer.json'
    template_path=checkpoint/'chat_template.jinja'
    config=json.loads(config_path.read_text())
    context=config.get('text_config',config)['max_position_embeddings']
    if type(max_new_tokens) is not int or not 1<=max_new_tokens<context:
        raise ValueError('Fixed positive generation limit within context required')
    generation=json.loads(generation_path.read_text())
    required=('do_sample','temperature','top_k','top_p','eos_token_id','pad_token_id','bos_token_id')
    if any(key not in generation for key in required):raise ValueError('Checkpoint generation defaults incomplete')
    template=template_path.read_text()
    if 'enable_thinking' not in template:raise ValueError('Thinking template contract absent')
    sources={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in (
        config_path,generation_path,tokenizer_path,template_path,checkpoint/'tokenizer_config.json')}
    options={key:generation[key] for key in required}
    options.update(enable_thinking=thinking,seed=seed,max_new_tokens=max_new_tokens,
        exclusive_context_limit=context)
    return {'schemaVersion':1,'options':options,'sourceHashes':sources,
        'provenance':{'checkpointDefaults':list(required),
            'enable_thinking':'Explicit user choice on 2026-10-07',
            'seed':f'{seed} selected under explicit user authorization on 2026-10-07',
            'max_new_tokens':f'{max_new_tokens} selected under explicit user authorization on 2026-10-07'},
        'chatTemplate':template,'runtimeOptionsMutable':False,
        'tokenizerCompiled':False,'templateCompiled':False,'finalArtifactAdmitted':False}
