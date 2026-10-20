"""Fixed-context numerical dispatcher for the complete Qwen adapter.

This is build-time infrastructure. A route describes the native calculation,
not a parity certificate. Registered lowerers must emit scalar producers into
CompileStore; no route or registry is included in the inference executable.
"""
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from qwen_complete_scalar_backend import MissingNumericalSchedule
from qwen_metal_unrolled_qmm import partitions
from qwen_complete_wide_projection import lower as lower_wide
from qwen_complete_qmm_projection import lower as lower_qmm
from qwen_complete_rope import lower as lower_rope, RopeConstants
from qwen_complete_sdpa_vector import lower as lower_vector
from qwen_complete_sdpa_fallback import lower as lower_fallback
from qwen_complete_sdpa_fused import lower as lower_fused
from qwen_complete_block_softmax import lower as lower_block_softmax


@dataclass(frozen=True)
class ProjectionSchedule:
    kind: str
    vectors: int
    width: int
    rows: int
    partitions: int
    vector_tile: int
    reduction_lanes: int


class CompleteScheduleRegistry:
    def __init__(self, quantized_source, *, architecture, lowerers=None, rope_constants=None):
        # Pin the inspected Apple M3 Max numerical backend; do not infer its
        # generation from the marketing number "M3".
        if architecture!='applegpu_g15s':
            raise ValueError('Numerical dispatch is pinned to applegpu_g15s')
        source=Path(quantized_source)
        text=source.read_text()
        required=('get_qmv_batch_limit','arch_gen >= 15','return 13;',
                  'M >= vector_limit','qmm_splitk(',
                  'M >= 2 && use_qmv_wide(mode, d)',
                  'd.get_architecture_gen() >= 15')
        if any(fragment not in text for fragment in required):
            raise ValueError('Native quantized dispatcher does not match the inspected source')
        self.architecture=architecture
        self.source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()
        if self.source_sha256!='36b79607ee01bc213511dcdad590b2dc3b96099300551cbc3e7e6c7e13ba5982':
            raise ValueError('Pinned native quantized dispatcher source changed')
        self.lowerers=dict(lowerers or {})
        self.lowerers.setdefault('affine-qmv-wide-f32-sub8-kl8',lower_wide)
        self.lowerers.setdefault('qmm-bf16',lower_qmm)
        self.lowerers.setdefault('qmm-splitk-bf16',lower_qmm)
        self.lowerers.setdefault('rope',lower_rope)
        self.lowerers.setdefault('sdpa',lower_vector)
        self.lowerers.setdefault('sdpa-fallback',lower_fallback)
        self.lowerers.setdefault('sdpa-fused',lower_fused)
        self.lowerers.setdefault('block-softmax',lower_block_softmax)
        if rope_constants is None:
            candidate=Path(__file__).resolve().parent.parent/'artifacts/qwen-structural-compiler/rotary-native-g15s-v1.bin'
            rope_constants=candidate if candidate.exists() else None
        self.rope_constants=(rope_constants if isinstance(rope_constants,RopeConstants) else
                             RopeConstants(rope_constants) if rope_constants is not None else None)
        if any(not callable(function) or not hasattr(function,'__code__')
               for function in self.lowerers.values()):
            raise ValueError('Compiler lowerers must be identifiable source functions')
        self.positions=None

    def _plan(self, vectors, width, rows):
        if type(vectors) is not int or not 1<=vectors<262144:
            raise ValueError('Fixed complete context domain required')
        if type(width) is not int or width<=4096 or width%512 or type(rows) is not int or rows<1:
            raise ValueError('Only actual complete-model projection geometry is supported')
        # Every reachable text projection has K>4096. For generation15,size s,
        # the native get_qmv_batch_limit is13, independent of its output width.
        if vectors==1:
            return ProjectionSchedule('qmv-fast-512/32/16-ascending-reduction',vectors,width,rows,1,1,32)
        if vectors<13:
            tiles=(vectors+4)//5
            return ProjectionSchedule('affine-qmv-wide-f32-sub8-kl8',vectors,width,rows,1,
                                      (vectors+tiles-1)//tiles,8)
        split=partitions(width,rows,vectors)
        return ProjectionSchedule('qmm-splitk-bf16' if split>1 else 'qmm-bf16',
                                  vectors,width,rows,split,32,0)

    def require(self, architecture, positions):
        if self.positions is not None and self.positions!=positions:
            raise ValueError('Numerical registry cannot change context after binding')
        kinds=set()
        for name,(dtype,shape) in architecture.tensor_contract().items():
            if dtype=='U32' and name.endswith('.weight') and '.embed_tokens.' not in name:
                kinds.add(self._plan(positions,shape[1]*8,shape[0]).kind)
        # QMV has an existing producer generator. Other algorithms cannot be
        # substituted with it simply because they compute the same real dot.
        required=(kinds-{'qmv-fast-512/32/16-ascending-reduction'})|{'rope','sdpa'}
        missing=sorted(required-set(self.lowerers))
        if positions>1 and self.rope_constants is None:
            missing.append('native-rotary-constants')
        if missing:
            raise MissingNumericalSchedule('Complete N='+str(positions)+' lowering missing: '+', '.join(missing))
        self.positions=positions

    def projection(self, reader, name, rows):
        if self.positions is None or len(rows)!=self.positions:
            raise ValueError('Unbound or incomplete numerical batch')
        info=reader.tensors[name][2]
        if info['dtype']!='U32' or len(info['shape'])!=2:
            raise ValueError('Actual Q4 packed tensor required')
        return self._plan(self.positions,info['shape'][1]*8,info['shape'][0]).kind

    def lower_projection(self, store, reader, name, rows, kind, *, output_positions=None):
        actual=self.projection(reader,name,rows)
        if actual!=kind or kind not in self.lowerers:
            raise MissingNumericalSchedule('Incompatible projection lowerer')
        info=reader.tensors[name][2]
        plan=self._plan(self.positions,info['shape'][1]*8,info['shape'][0])
        if output_positions is not None:
            return self.lowerers[kind](store,reader,name,rows,plan,output_positions=output_positions)
        return self.lowerers[kind](store,reader,name,rows,plan)

    def lower_rope(self, store, rows, **geometry):
        return self.lowerers['rope'](store,rows,constants=self.rope_constants,**geometry)

    def lower_sdpa(self, store, q, k, v, **geometry):
        function=self.lowerers['sdpa']
        if function is lower_vector and len(q)>5:
            function=self.lowerers['sdpa-fused' if len(q)>=2048 else 'sdpa-fallback']
        return function(store,q,k,v,**geometry)

    def provenance(self, reader, architecture, positions):
        # Includes all actual projection tensor shapes; no certificate is
        # inferred from a numerical dispatcher or from a successful import.
        plans={name:asdict(self._plan(positions,shape[1]*8,shape[0]))
               for name,(dtype,shape) in architecture.tensor_contract().items()
               if dtype=='U32' and name.endswith('.weight') and '.embed_tokens.' not in name}
        return {'backend':'MLX Metal','architecture':self.architecture,
                'quantizedDispatcherSha256':self.source_sha256,
                'fixedContext':positions,'projections':plans,
                'lowererSourceHashes':{name:hashlib.sha256(Path(function.__code__.co_filename).read_bytes()).hexdigest()
                    for name,function in self.lowerers.items()},
                'rotaryConstants':self.rope_constants.metadata if self.rope_constants is not None else None,
                'wholeModelParity':False}
