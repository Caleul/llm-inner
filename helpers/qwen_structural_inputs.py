"""Implicit compile-time input names for the complete context domain.

N=262143 has 1,342,172,160 embedding coordinates. Their names need not be
materialized in RAM. This descriptor represents original inputs only, and
does not introduce a runtime graph, length decision or external activation.
"""
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ScalarInputs(Sequence):
    first: int
    count: int
    extra: tuple=()

    def __post_init__(self):
        if type(self.first) is not int or self.first<1 or type(self.count) is not int or self.count<1:
            raise ValueError('Positive original scalar input interval required')
        if len(set(self.extra))!=len(self.extra):raise ValueError('Duplicate extra input')
        for name in self.extra:
            index=number(name)
            if index is None or self.first<=index<self.first+self.count:
                raise ValueError('Overlapping or invalid interface port')

    def __len__(self):return self.count+len(self.extra)

    def __contains__(self,name):
        index=number(name)
        return index is not None and (self.first<=index<self.first+self.count or name in self.extra)

    def __getitem__(self,index):
        if isinstance(index,slice):raise ValueError('Do not materialize the original input interval')
        if index<0:index+=len(self)
        if not 0<=index<len(self):raise IndexError(index)
        return f'X{self.first+index}' if index<self.count else self.extra[index-self.count]

    def index(self,name,start=0,stop=None):
        if name not in self:raise ValueError('Input outside original interval')
        value=number(name)
        index=value-self.first if self.first<=value<self.first+self.count else self.count+self.extra.index(name)
        if index<start or (stop is not None and index>=stop):raise ValueError('Input outside index slice')
        return index

    def __add__(self,ports):return ScalarInputs(self.first,self.count,self.extra+tuple(ports))

    @property
    def maximum(self):return max((self.first+self.count-1,*map(number,self.extra)))

    def descriptor(self):
        if self.extra:raise ValueError('Temporary interface survived compilation')
        return {'kind':'scalar-input-range','dtype':'f64','first':self.first,'count':self.count}


def number(name):
    if not isinstance(name,str) or not name.startswith('X') or not name[1:].isdigit():return None
    index=int(name[1:])
    return index if index>0 and name=='X'+str(index) else None


def decode(value):
    if isinstance(value,ScalarInputs):return value
    if isinstance(value,dict):
        if value.get('kind')!='scalar-input-range' or value.get('dtype')!='f64' or set(value)!={'kind','dtype','first','count'}:
            raise ValueError('Invalid original input descriptor')
        return ScalarInputs(value['first'],value['count'])
    names=tuple(item['name'] if isinstance(item,dict) else item for item in value)
    if len(set(names))!=len(names) or any(number(name) is None for name in names):raise ValueError('Invalid original input names')
    if any(isinstance(item,dict) and item.get('dtype')!='f64' for item in value):raise ValueError('Original embedding dtype mismatch')
    return names


@dataclass(frozen=True)
class EmbeddingRows(Sequence):
    """Implicit fixed-N original embeddings, with no absent positions."""
    inputs: ScalarInputs
    positions: int
    width: int

    def __post_init__(self):
        if (not isinstance(self.inputs,ScalarInputs) or self.inputs.extra or
            type(self.positions) is not int or self.positions<1 or
            type(self.width) is not int or self.width<1 or
            self.inputs.count!=self.positions*self.width):
            raise ValueError('Complete fixed embedding geometry required')

    def __len__(self):return self.positions

    def __getitem__(self,index):
        if isinstance(index,slice):raise ValueError('Do not materialize original embedding rows')
        if type(index) is not int:raise TypeError('Integer embedding position required')
        if index<0:index+=self.positions
        if not 0<=index<self.positions:raise IndexError(index)
        return ScalarInputs(self.inputs.first+index*self.width,self.width)
