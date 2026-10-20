"""Embed the pinned tokenizer and its fixed text interfaces in Rust linkage."""
import hashlib
import json
from pathlib import Path


def build(checkpoint,directory):
    original=Path(checkpoint)/'tokenizer.json';data=original.read_bytes();config=json.loads(data)
    if config.get('padding') is not None or config.get('truncation') is not None:
        raise ValueError('Tokenizer must not silently pad or truncate the context domain')
    root=Path(directory);root.mkdir(parents=True,exist_ok=True)
    artifact=root/'frozen-tokenizer.json'
    if artifact.exists() and artifact.read_bytes()!=data:raise ValueError('Existing frozen tokenizer identity changed; preserved')
    if not artifact.exists():artifact.write_bytes(data)
    path=json.dumps(str(artifact.resolve()))
    source='''
static TOKENIZER_BYTES:&[u8]=include_bytes!(TOKENIZER_BUILD_PATH);
fn frozen_tokenizer()->Result<&'static tokenizers::Tokenizer,String>{
    static INSTANCE:std::sync::OnceLock<Result<tokenizers::Tokenizer,String>>=std::sync::OnceLock::new();
    INSTANCE.get_or_init(||tokenizers::Tokenizer::from_bytes(TOKENIZER_BYTES).map_err(|e|e.to_string())).as_ref().map_err(|e|e.clone())
}
fn encode_prompt(input:&str)->Result<Vec<u32>,String>{
    let prompt=render_prompt(input)?;
    let encoding=frozen_tokenizer()?.encode(prompt,false).map_err(|e|e.to_string())?;
    let ids=encoding.get_ids();
    if ids.is_empty()||ids.len()>=EXCLUSIVE_CONTEXT_LIMIT{return Err("Entrada fora do contexto compilado".to_owned())}
    Ok(ids.to_vec())
}
fn decode_generated(ids:&[u32])->Result<String,String>{
    frozen_tokenizer()?.decode(ids,false).map_err(|e|e.to_string())
}
'''.replace('TOKENIZER_BUILD_PATH',path)
    return source,{'tokenizerSourceEmitted':True,'tokenizerCompiled':False,
        'tokenizerDependency':{'crate':'tokenizers','version':'=0.23.2','features':['onig'],'defaultFeatures':False},
        'tokenizerSha256':hashlib.sha256(data).hexdigest(),'tokenizerBytes':len(data),
        'encoderAddsSpecialTokens':False,'decoderSkipsSpecialTokens':False,
        'padding':None,'truncation':None,'runtimeTokenizerFiles':False,
        'wholeTextFlowParity':False,'wholeModelParity':False}
