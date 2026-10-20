"""Explicit performance sampling; never changes numerical certification coverage."""


def select(input_vectors,expected,indices):
    original=len(input_vectors)
    if len(expected)!=original or original<1:raise ValueError('Matching actual corpus required')
    indices=list(range(original)) if indices is None else list(indices)
    if not indices or len(set(indices))!=len(indices) or any(type(i) is not int or not 0<=i<original for i in indices):raise ValueError('Explicit unique actual corpus indices required')
    return input_vectors[indices],expected[indices],{'sourceCorpusCases':original,'selectedCaseIndices':indices,'sampledPerformanceCorpus':len(indices)!=original}
