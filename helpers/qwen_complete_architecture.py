"""Compile-time Qwen text architecture adapter, independent of native execution.

The backend expands numerical producers into compiler state. It must never
export these architecture operations as an interpreter or runtime layer loop.
Batch projection retains the complete fixed context, including the final head:
pruning earlier head outputs must not change the reference's batch schedule.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from qwen_structural_inputs import EmbeddingRows


@dataclass(frozen=True)
class QwenArchitecture:
    hidden: int
    intermediate: int
    layers: int
    vocab: int
    context: int
    interval: int
    query_heads: int
    kv_heads: int
    head_width: int
    key_heads: int
    value_heads: int
    key_width: int
    value_width: int
    convolution: int
    epsilon: float

    @classmethod
    def checkpoint(cls, reader):
        config = reader.config
        text = config['text_config']
        result = cls(*(text[name] for name in (
            'hidden_size', 'intermediate_size', 'num_hidden_layers',
            'vocab_size', 'max_position_embeddings', 'full_attention_interval',
            'num_attention_heads', 'num_key_value_heads', 'head_dim',
            'linear_num_key_heads', 'linear_num_value_heads',
            'linear_key_head_dim', 'linear_value_head_dim',
            'linear_conv_kernel_dim', 'rms_norm_eps')))
        if result != cls(5120,17408,64,248320,262144,4,24,4,256,16,48,128,128,4,1e-6):
            raise ValueError('This adapter requires the actual Qwen3.8-27B geometry')
        if text.get('tie_word_embeddings', False) or text.get('attention_bias', False):
            raise ValueError('Unsupported tied head or attention bias')
        if text.get('num_experts', 0):
            raise ValueError('Dense checkpoint required')
        types = ['linear_attention' if (i+1)%result.interval else 'full_attention'
                 for i in range(result.layers)]
        if text.get('layer_types', types) != types:
            raise ValueError('Checkpoint layer ordering differs from its interval')
        rope = text['rope_parameters']
        if rope.get('rope_theta') != 1e7 or rope.get('partial_rotary_factor') != .25:
            raise ValueError('Checkpoint rotary geometry changed')
        return result

    def tensor_contract(self):
        tensors = {}
        def matrix(name, rows, columns):
            tensors[name+'.weight'] = ('U32', [rows, columns//8])
            tensors[name+'.scales'] = ('BF16', [rows, columns//64])
            tensors[name+'.biases'] = ('BF16', [rows, columns//64])
        def vector(name, size):
            tensors[name] = ('BF16', [size])
        matrix('language_model.model.embed_tokens', self.vocab, self.hidden)
        matrix('language_model.lm_head', self.vocab, self.hidden)
        vector('language_model.model.norm.weight', self.hidden)
        for i in range(self.layers):
            prefix = f'language_model.model.layers.{i}.'
            vector(prefix+'input_layernorm.weight', self.hidden)
            vector(prefix+'post_attention_layernorm.weight', self.hidden)
            for name in ('gate_proj', 'up_proj'):
                matrix(prefix+'mlp.'+name, self.intermediate, self.hidden)
            matrix(prefix+'mlp.down_proj', self.hidden, self.intermediate)
            if (i+1)%self.interval:
                p = prefix+'linear_attn.'
                key = self.key_heads*self.key_width
                value = self.value_heads*self.value_width
                for name, rows in (('in_proj_qkv',2*key+value),('in_proj_z',value),
                                   ('in_proj_a',self.value_heads),('in_proj_b',self.value_heads)):
                    matrix(p+name, rows, self.hidden)
                matrix(p+'out_proj', self.hidden, value)
                for name in ('A_log','dt_bias'):
                    vector(p+name, self.value_heads)
                vector(p+'norm.weight', self.value_width)
                tensors[p+'conv1d.weight'] = ('BF16',[2*key+value,self.convolution,1])
            else:
                p = prefix+'self_attn.'
                matrix(p+'q_proj', 2*self.query_heads*self.head_width, self.hidden)
                for name in ('k_proj','v_proj'):
                    matrix(p+name, self.kv_heads*self.head_width, self.hidden)
                matrix(p+'o_proj', self.hidden, self.query_heads*self.head_width)
                for name in ('q_norm','k_norm'):
                    vector(p+name+'.weight', self.head_width)
        return tensors

    def validate_checkpoint(self, reader):
        contract = self.tensor_contract()
        for name, (dtype, shape) in contract.items():
            if name not in reader.tensors:
                raise ValueError('Missing architecture tensor: '+name)
            info = reader.tensors[name][2]
            if (info['dtype'],info['shape']) != (dtype,shape):
                raise ValueError('Uncertified tensor layout: '+name)
        # Native sanitize adds 1 to selected norms if *any* convolution is
        # unsanitized. Mixed layouts must not silently use already-stored gamma.
        if any('conv1d.weight' in name and info[2]['shape'][-1]!=1
               for name,info in reader.tensors.items()):
            raise ValueError('Native norm sanitation must be resolved before compilation')
        return {'reachableTensorCount':len(contract),
                'linearLayers':48,'fullAttentionLayers':16,
                'storedBytes':sum(reader.tensors[name][2]['data_offsets'][1]-
                                  reader.tensors[name][2]['data_offsets'][0]
                                  for name in contract),
                'wholeModelCompiled':False,'wholeModelParity':False}

    def compile(self, reader, backend, positions, embeddings, *, progress=None):
        """Resolve every decoder dependency for fixed N, then all last logits.

        Backend methods return scalar bindings, not external activation ports.
        Admission remains the emitter's job after all numerical boundaries have
        been lowered. No architecture-stage success admits a final executable.
        """
        if type(positions) is not int or not 1<=positions<self.context:
            raise ValueError('Context must be fixed in the complete domain')
        self.validate_checkpoint(reader)
        def shape(rows, width):
            if isinstance(rows,EmbeddingRows):
                if rows.positions!=positions or rows.width!=width:
                    raise ValueError('Incomplete causal architecture interface')
                return rows
            rows = tuple(tuple(row) for row in rows)
            if len(rows)!=positions or any(len(row)!=width for row in rows):
                raise ValueError('Incomplete causal architecture interface')
            return rows
        x = shape(embeddings,self.hidden)
        # Validate complete schedule compatibility before emitting a partial
        # first layer. In particular a per-row QMV fallback is forbidden.
        backend.require_complete_schedule(self,positions)
        for index in range(self.layers):
            p = f'language_model.model.layers.{index}.'
            normalized = shape(backend.rms(reader,p+'input_layernorm.weight',x,
                                           epsilon=self.epsilon),self.hidden)
            if (index+1)%self.interval:
                attention = backend.gated_delta(reader,p+'linear_attn.',normalized,self)
            else:
                attention = backend.full_attention(reader,p+'self_attn.',normalized,self)
            residual = shape(backend.add_bf16(x,shape(attention,self.hidden)),self.hidden)
            if index==self.layers-1:
                # No later attention consumes earlier final-layer MLP rows.
                # Preserve all attention dependencies and original N schedules.
                x=backend.terminal_mlp(reader,p,residual,self)
            else:
                normalized = shape(backend.rms(reader,p+'post_attention_layernorm.weight',
                                               residual,epsilon=self.epsilon),self.hidden)
                gate = shape(backend.project(reader,p+'mlp.gate_proj.weight',normalized),self.intermediate)
                up = shape(backend.project(reader,p+'mlp.up_proj.weight',normalized),self.intermediate)
                activated = shape(backend.swiglu_bf16(gate,up),self.intermediate)
                down = shape(backend.project(reader,p+'mlp.down_proj.weight',activated),self.hidden)
                x = shape(backend.add_bf16(residual,down),self.hidden)
            if progress:
                progress({'fixedContext':positions,'completedLayers':index+1,
                          'totalLayers':self.layers,'wholeModelCompiled':False})
        normalized = backend.rms_last(reader,'language_model.model.norm.weight',x,
                                      epsilon=self.epsilon)
        # Keep original N for dispatch, partition counts and MMA coordinates;
        # only outputs exclusive to earlier head positions are omitted.
        backend.final_head_inputs=tuple(normalized[positions-1])
        logits=tuple(backend.project_last(reader,'language_model.lm_head.weight',normalized))
        if len(logits)!=self.vocab:raise ValueError('Every last-position logit required')
        return logits


def generate_context(checkpoint, directory, positions, schedules, *, progress=None):
    """Checkpoint-to-resolved-model closure integration for one domain entry.

    The domain driver must call this for every entry before binary admission.
    Numerical admission is deliberately separate from this compiler closure:
    export preserves pending boundaries for the final numeric lowering gate.
    """
    from qwen_q4_checkpoint import QwenQ4Checkpoint
    from qwen_compile_store import CompileStore
    from qwen_complete_scalar_backend import CompleteScalarBackend
    from qwen_structural_inputs import ScalarInputs
    from qwen_stream_store_export import export_closure
    from qwen_frozen_generation import freeze
    checkpoint=Path(checkpoint)
    directory=Path(directory)
    frozen=freeze(checkpoint,thinking=True,seed=42,max_new_tokens=8192)
    with QwenQ4Checkpoint(checkpoint) as reader:
        architecture=QwenArchitecture.checkpoint(reader)
        checkpoint_contract=architecture.validate_checkpoint(reader)
        if type(positions) is not int or not 1<=positions<architecture.context:
            raise ValueError('Context must be fixed in the complete domain')
        # No compiler database or huge input interface is created until the
        # numerical dispatcher establishes complete architecture coverage.
        CompleteScalarBackend(None,schedules).require_complete_schedule(architecture,positions)
        sources=('qwen_complete_architecture.py','qwen_complete_scalar_backend.py',
                 'qwen_stream_projection.py','qwen_causal_convolution.py',
                 'qwen_qk_normalization.py','qwen_gated_norm.py',
                 'qwen_head_rms.py','qwen_delta_recurrence.py')
        provenance={'checkpointConfigSha256':frozen['sourceHashes']['config.json'],
                    'fixedContext':positions,'dtype':'BF16',
                    'generationOptions':frozen['options'],
                    'architectureSourceHashes':{name:hashlib.sha256(
                        Path(__file__).with_name(name).read_bytes()).hexdigest() for name in sources},
                    'numericalSchedules':schedules.provenance(reader,architecture,positions)}
        directory.mkdir(parents=True,exist_ok=True)
        inputs=ScalarInputs(1,positions*architecture.hidden)
        database=directory/'compiler.sqlite'
        with CompileStore(database,inputs,provenance) as store:
            store.progress=progress
            backend=CompleteScalarBackend(store,schedules)
            embeddings=EmbeddingRows(inputs,positions,architecture.hidden)
            outputs=architecture.compile(reader,backend,positions,embeddings,progress=progress)
        descriptor=directory/'complete-model.json'
        exported=export_closure(database,outputs,descriptor)
        report={'fixedContext':positions,'lastPosition':positions-1,
                'logits':architecture.vocab,'checkpointContract':checkpoint_contract,
                'sharedHeadInputFrontier':list(backend.final_head_inputs),
                'provenance':provenance,'exportedClosure':exported,
                'allDecoderLayersResolved':True,'numericLoweringAdmitted':False,
                'wholeModelCompiled':False,'wholeModelParity':False}
        (directory/'closure-report.json').write_text(json.dumps(report,indent=2)+'\n')
        return descriptor,report
