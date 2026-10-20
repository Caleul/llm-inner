"""Incorporate fixed compiled Metal RMS/convolution into an owning closure.

All coefficient leaves, numerical boundaries and original embedding inputs
remain defined. This is a candidate until complete executable replay passes.
"""
import argparse,hashlib,json,struct
from pathlib import Path
from tree_sitter import Language,Parser
import tree_sitter_rust
from qwen_arm_local_copy import emit as copy
from qwen_compose_decoder_prefix import audit_calls,cache_command_queues
from qwen_embedded_math import emit
from qwen_metal_convolution import source as convolution
from qwen_metal_rms import source as rms
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_self_contained_run import timed


class Lowering:
    def __init__(self,reader,compiler,output):
        self.reader=reader;self.compiler=compiler;self.output=output
        self.archives={};self.records=[];self.serial=0

    def shader(self,source,kernel,inputs,outputs,groups,threads):
        sha=hashlib.sha256(source.encode()).hexdigest()
        folder=self.output/'archives'/sha;folder.mkdir(parents=True,exist_ok=True)
        archive=folder/'kernel.archive'
        if sha not in self.archives:
            metal=folder/'kernel.metal';metal.write_text(source)
            _,metrics=timed([str(self.compiler.resolve()),str(metal),str(archive),kernel,'qwen.fixed.math.'+sha],stderr_path=folder/'archive.log',timeout=300)
            self.archives[sha]={'sourceSha256':sha,'compile':metrics,'kernel':kernel}
        _,body,record=emit(archive,kernel,inputs,outputs,groups,threads)
        body,queue=cache_command_queues(body);self.records.append({**record,**queue,'sourceSha256':sha})
        return body

    def gamma(self,tensor,width):
        _,_,info=self.reader.tensors[tensor]
        if info['dtype']!='BF16' or info['shape']!=[width]:raise ValueError('Complete BF16 gamma required')
        return [self.reader.stored(tensor,i) for i in range(width)]

    def norm(self,name,dtype,start,heads,gamma,*,eps=1e-6,as_f64=True):
        width=len(gamma);size=heads*width;serial=self.serial;self.serial+=1
        folder=self.output/'copies'/str(serial);prefix=f'rms{serial}'
        incoming,_=copy(folder/'input',[(name,dtype,start,size)],prefix+'_input')
        threads=min(1024,((width+3)//4+31)//32*32)
        gpu=self.shader(rms(gamma,eps=eps,threads=threads,heads=heads),'qwen_fixed_rms',size,size,heads,threads)
        body=incoming+f'let {prefix}_output=unsafe{{let input=&{prefix}_input[..];'+gpu+'};\n'
        if as_f64:
            outgoing,_=copy(folder/'output',[(prefix+'_output','F32',0,size)],prefix+'_result',dtype='F64');body+=outgoing;value=prefix+'_result'
        else:value=prefix+'_output'
        return body+value

    def lower(self,block,index,final=False):
        raw=b'fn stage(input:&[f64])->Vec<f32>'+block
        lead=len(raw)-len(block);parser=Parser(Language(tree_sitter_rust.language()));tree=parser.parse(raw)
        if tree.root_node.has_error:raise ValueError('Malformed stage body')
        function=next(n for n in tree.root_node.children if n.type=='function_item');body=function.child_by_field_name('body');nodes=body.named_children
        def binding(name):
            matches=[n for n in nodes if n.type=='let_declaration' and raw[n.child_by_field_name('pattern').start_byte:n.child_by_field_name('pattern').end_byte]==name.encode()]
            if len(matches)!=1:raise ValueError('Missing or ambiguous owning binding: '+name)
            return matches[0]
        patches=[]
        def replace(node,text):patches.append((node.start_byte-lead,node.end_byte-lead,text.encode()))
        prefix=f'language_model.model.layers.{index}.'
        input_gamma='language_model.model.norm.weight' if final else prefix+'input_layernorm.weight'
        first=binding('result');value=first.child_by_field_name('value')
        norm=self.norm('input','F64',0,1,self.gamma(input_gamma,5120))
        if value.type=='block':replace(first,'let result={'+norm+'};')
        else:
            position=next(i for i,n in enumerate(nodes) if n.start_byte==first.start_byte)
            before,after=nodes[position-1],nodes[position+1]
            if b'let mut slots=' not in raw[before.start_byte:before.end_byte] or b'.incbin' not in raw[after.start_byte:after.end_byte]:raise ValueError('Unverified inline RMS closure')
            patches.append((before.start_byte-lead,after.end_byte-lead,('let result={'+norm+'};').encode()))
        if not final:
            post=binding('post_norm');replace(post,'let post_norm={'+self.norm('post_input','F64',0,1,self.gamma(prefix+'post_attention_layernorm.weight',5120))+'};')
            if (index+1)%4:
                normalized=binding('normalized_qkv');folder=self.output/f'conv{index}';folder.mkdir(exist_ok=True)
                data,start,info=self.reader.tensors[prefix+'linear_attn.conv1d.weight']
                if info['dtype']!='BF16' or info['shape']!=[10240,4,1]:raise ValueError('Complete causal convolution required')
                weights=struct.unpack_from('<40960H',data,start)
                incoming,_=copy(folder/'input',[('qkv_input','F64',0,10240)],'conv_input')
                gpu=self.shader(convolution([weights[i:i+4] for i in range(0,40960,4)]),'qwen_fixed_conv_silu',10240,10240,40,256)
                code=incoming+'let conv_output=unsafe{let input=&conv_input[..];'+gpu+'};\n'
                code+='let normalized_q={'+self.norm('conv_output','F32',0,16,[0x3c00]*128,eps=1e-6/128,as_f64=False)+'};\n'
                code+='let normalized_k={'+self.norm('conv_output','F32',2048,16,[0x3db5]*128,eps=1e-6/128,as_f64=False)+'};\n'
                code+='let mut normalized=normalized_q;normalized.extend_from_slice(&normalized_k);normalized.extend_from_slice(&conv_output[4096..]);\n'
                outgoing,_=copy(folder/'output',[('normalized','F32',0,10240)],'normalized_result',dtype='F64')
                replace(normalized,'let normalized_qkv={'+code+outgoing+'normalized_result};')
                head=binding('head_norm');replace(head,'let head_norm={'+self.norm('attention_input','F64',0,48,self.gamma(prefix+'linear_attn.norm.weight',128))+'};')
            else:
                head=binding('head_output')
                code='let queries={'+self.norm('head_input','F64',0,24,self.gamma(prefix+'self_attn.q_norm.weight',256))+'};'
                code+='let keys={'+self.norm('head_input','F64',6144,4,self.gamma(prefix+'self_attn.k_norm.weight',256))+'};let mut output=queries;output.extend_from_slice(&keys);output'
                replace(head,'let head_output={'+code+'};')
        for start,end,replacement in sorted(patches,reverse=True):block=block[:start]+replacement+block[end:]
        check=b'fn stage(input:&[f64])->Vec<f32>'+block;t=parser.parse(check)
        if t.root_node.has_error:raise ValueError('Malformed fixed Metal lowering')
        audit_calls(check,t.root_node)
        return block


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','checkpoint','archive_compiler','output'):p.add_argument(name,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    metadata=json.loads((a.source/'emission.json').read_text());raw=(a.source/'prefix.rs').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=metadata['sourceSha256']:raise ValueError('Owning source changed')
    if hashlib.sha256((a.checkpoint/'config.json').read_bytes()).hexdigest()!=metadata['checkpointConfigSha256']:raise ValueError('Checkpoint configuration changed')
    parser=Parser(Language(tree_sitter_rust.language()));tree=parser.parse(raw)
    function=next(n for n in tree.root_node.children if n.type=='function_item' and raw[n.child_by_field_name('name').start_byte:n.child_by_field_name('name').end_byte]==b'predict_prefix')
    nodes=[n for n in function.child_by_field_name('body').named_children if n.type=='let_declaration' and raw[n.child_by_field_name('pattern').start_byte:n.child_by_field_name('pattern').end_byte]==b'stage_output']
    count=len(metadata['layers']);expected=count+('finalOutput' in metadata)
    if len(nodes)!=expected:raise ValueError('Complete original stage ordering required')
    with QwenQ4Checkpoint(a.checkpoint) as reader:
        compiler=Lowering(reader,a.archive_compiler,a.output);replacements=[]
        for index,node in enumerate(nodes):
            value=node.child_by_field_name('value');body=compiler.lower(raw[value.start_byte:value.end_byte],index,final=index==count)
            replacements.append((value.start_byte,value.end_byte,body))
        for start,end,body in reversed(replacements):raw=raw[:start]+body+raw[end:]
    tree=parser.parse(raw)
    if tree.root_node.has_error:raise ValueError('Malformed owning model closure')
    function=next(n for n in tree.root_node.children if n.type=='function_item' and raw[n.child_by_field_name('name').start_byte:n.child_by_field_name('name').end_byte]==b'predict_prefix')
    audit_calls(raw,function.child_by_field_name('body'))
    (a.output/'prefix.rs').write_bytes(raw)
    metadata.update(status='emitted',sourceSha256=hashlib.sha256(raw).hexdigest(),wholeModelAdmitted=False,metalMathLowering={'stages':expected,'operations':compiler.records,'archives':list(compiler.archives.values()),'runtimeShaderCompilation':False,'persistentActivationCache':False})
    (a.output/'emission.json').write_text(json.dumps(metadata,indent=2)+'\n');print(json.dumps({'status':'emitted','sourceBytes':len(raw),'stages':expected}))


if __name__=='__main__':main()
