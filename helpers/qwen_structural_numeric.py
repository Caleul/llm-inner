"""Automatic typed numeric lowering before Rust admission.

Only explicitly bound numerical contracts may select backend-specific passes.
Unresolved division, FMA, transcendental and normalization boundaries still
fail the Rust gate; closing scalar operations never certifies the complete model.
"""
from qwen_structural_bf16 import lower_document as lower_bf16
from qwen_structural_f32 import lower_document as lower_f32
from qwen_structural_packed import lower_document as lower_packed


METAL_CONTRACT='mlx-metal-ftz-rne-canonical-nan'


def lower(document):
    contract=document.get('numericContract')
    if contract is None:return document
    if contract.get('backend')!=METAL_CONTRACT:
        raise ValueError('Uncertified numerical lowering backend')
    from qwen_structural_rust import validate
    validate(document,allow_numeric=True)
    inputs=contract.get('f32InputCertificates',[])
    result=lower_bf16(document,f32_inputs=inputs)
    return lower_f32(lower_packed(result))
