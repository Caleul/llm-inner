"""Fixed value criterion for the pinned GGUF CPU target, not the former MLX target."""
import numpy as np

ATOL=1e-4
RTOL=1e-4
VOCABULARY=248320

def compare(actual,reference):
    actual=np.asarray(actual,dtype=np.float64)
    reference=np.asarray(reference,dtype=np.float64)
    if actual.shape!=reference.shape or actual.ndim!=1 or actual.size!=VOCABULARY:
        raise ValueError('Complete last-position logit vector required')
    if not np.isfinite(reference).all():raise ValueError('Nonfinite reference logits')
    finite=np.isfinite(actual)
    with np.errstate(invalid='ignore',over='ignore'):
        error=np.abs(actual-reference)
        accepted=finite & (error<=ATOL+RTOL*np.abs(reference))
    indices=np.flatnonzero(~accepted)
    details=[{'logit':int(i),'referenceValue':float(reference[i]),
              'actualValue':float(actual[i]) if finite[i] else None,
              'nonfiniteActual':not bool(finite[i])} for i in indices[:12]]
    return {'criterion':'Absolute plus reference-relative tolerance, every index',
        'atol':ATOL,'rtol':RTOL,'comparisons':VOCABULARY,'divergences':int(indices.size),
        'accepted':not bool(indices.size),'firstDivergences':details,
        'maxAbsoluteError':float(error.max()) if finite.all() else None,
        'referenceArgmax':int(reference.argmax()),'actualArgmax':int(actual.argmax()) if finite.all() else None,
        'fullContextDomainAdmitted':False,'unseenInputsCertified':False}
