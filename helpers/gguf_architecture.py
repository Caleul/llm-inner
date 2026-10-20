"""Compile-time GGUF architecture registry and semantic tensor contracts.

Geometry and layer ordering are read from the checkpoint, never from a fixed
27B tuple. Quantized matrix bytes remain available for reference CPU dot
lowering; dequantized rows are only for embedding lookup and constants.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Qwen35GgufArchitecture:
    hidden:int
    intermediate:int
    layers:int
    vocab:int
    context:int
    query_heads:int
    kv_heads:int
    head_width:int
    value_head_width:int
    key_heads:int
    value_heads:int
    key_width:int
    value_width:int
    convolution:int
    epsilon:float
    recurrent:tuple
    rotary_width:int
    rotary_sections:tuple
    rotary_base:float

    @classmethod
    def checkpoint(cls,reader):
        m=reader.metadata
        def get(key):return m['qwen35.'+key]
        def positive(key):
            value=get(key)
            if type(value) is not int or value<1:raise ValueError('Invalid GGUF geometry '+key)
            return value
        layers=positive('block_count');hidden=positive('embedding_length')
        inner=positive('ssm.inner_size');value_heads=positive('ssm.time_step_rank')
        if inner%value_heads:raise ValueError('Incomplete recurrent value heads')
        vocab=reader.tensors['token_embd.weight']['shapeGgml'][1]
        if type(vocab) is not int or vocab<1:raise ValueError('Invalid vocabulary')
        recurrent=get('attention.recurrent_layers') if 'qwen35.attention.recurrent_layers' in m else tuple((i+1)%positive('full_attention_interval')!=0 for i in range(layers))
        if len(recurrent)!=layers or any(type(v) is not bool for v in recurrent):raise ValueError('Invalid recurrent layer ordering')
        epsilon=get('attention.layer_norm_rms_epsilon');base=get('rope.freq_base')
        if not math.isfinite(epsilon) or epsilon<=0 or not math.isfinite(base) or base<=0:raise ValueError('Invalid normalization/rotary constants')
        sections=get('rope.dimension_sections');rotary=positive('rope.dimension_count')
        if len(sections)!=4 or any(type(v) is not int or v<0 for v in sections) or 2*sum(sections)!=rotary:raise ValueError('Invalid rotary sections')
        result=cls(hidden,positive('feed_forward_length'),layers,vocab,positive('context_length'),
            positive('attention.head_count'),positive('attention.head_count_kv'),positive('attention.key_length'),
            positive('attention.value_length'),positive('ssm.group_count'),value_heads,positive('ssm.state_size'),
            inner//value_heads,positive('ssm.conv_kernel'),float(epsilon),tuple(recurrent),rotary,tuple(sections),float(base))
        if result.query_heads%result.kv_heads or result.value_heads%result.key_heads:raise ValueError('Incomplete grouped attention geometry')
        if result.head_width!=result.value_head_width or result.key_width!=result.value_width:raise ValueError('Unsupported unequal key/value dimensions')
        if result.rotary_width>result.head_width or result.context<2:raise ValueError('Invalid complete context/rotary domain')
        result.validate(reader)
        return result

    def tensor_contract(self):
        c={'token_embd.weight':(self.hidden,self.vocab),'output_norm.weight':(self.hidden,)}
        # A missing head is semantically tied to token embeddings by llama.cpp.
        c['output.weight']=(self.hidden,self.vocab)
        for i,recurrent in enumerate(self.recurrent):
            p=f'blk.{i}.'
            for n in ('attn_norm.weight','post_attention_norm.weight'):c[p+n]=(self.hidden,)
            for n in ('ffn_gate.weight','ffn_up.weight'):c[p+n]=(self.hidden,self.intermediate)
            c[p+'ffn_down.weight']=(self.intermediate,self.hidden)
            if recurrent:
                key=self.key_heads*self.key_width;value=self.value_heads*self.value_width
                c[p+'attn_qkv.weight']=(self.hidden,2*key+value)
                c[p+'attn_gate.weight']=(self.hidden,value)
                c[p+'ssm_conv1d.weight']=(self.convolution,2*key+value)
                for n in ('ssm_a','ssm_dt.bias'):c[p+n]=(self.value_heads,)
                for n in ('ssm_alpha.weight','ssm_beta.weight'):c[p+n]=(self.hidden,self.value_heads)
                c[p+'ssm_norm.weight']=(self.value_width,)
                c[p+'ssm_out.weight']=(value,self.hidden)
            else:
                c[p+'attn_q.weight']=(self.hidden,2*self.query_heads*self.head_width)
                for n in ('attn_k.weight','attn_v.weight'):c[p+n]=(self.hidden,self.kv_heads*self.head_width)
                c[p+'attn_output.weight']=(self.query_heads*self.head_width,self.hidden)
                for n in ('attn_q_norm.weight','attn_k_norm.weight'):c[p+n]=(self.head_width,)
        return c

    def validate(self,reader):
        contract=self.tensor_contract()
        for name,shape in contract.items():
            tensor=reader.tensors.get(name)
            if name=='output.weight' and tensor is None:tensor=reader.tensors['token_embd.weight']
            if tensor is None or tuple(tensor['shapeGgml'])!=shape:raise ValueError('Invalid GGUF tensor '+name)
            if len(shape)==1 or name.endswith('ssm_conv1d.weight'):
                if tensor['type']!=0:raise ValueError('Non-F32 normalization/recurrent constant '+name)
        return {'reachableTensors':len(contract),'parameters':sum(math.prod(s) for s in contract.values()),
                'contextDomain':{'first':1,'exclusiveLimit':self.context},'logits':self.vocab,
                'numericBackend':'llama.cpp CPU F32 with quantized dot input','wholeModelParity':False}


REGISTRY={'qwen35':Qwen35GgufArchitecture}


def architecture(reader):
    name=reader.metadata['general.architecture']
    if name not in REGISTRY:raise ValueError('No GGUF architecture frontend registered for '+name)
    return REGISTRY[name].checkpoint(reader)
