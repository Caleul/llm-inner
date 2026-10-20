"""Compile-time context bindings and direct dispatch; incomplete coverage stays explicit."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Geometry:
    positions:int
    hidden:int=5120
    vocabulary:int=248320
    maximum:int=262144

    def __post_init__(self):
        if any(type(v) is not int or v<1 for v in (self.positions,self.hidden,self.vocabulary,self.maximum)) or self.positions>=self.maximum:
            raise ValueError('Complete valid context geometry required before substitution')

    @property
    def input_coordinates(self):return self.positions*self.hidden

    @property
    def last_position(self):return self.positions-1

    def causal_keys(self,position):
        if type(position) is not int or not 0<=position<self.positions:raise ValueError('Absent position cannot enter a producer')
        return tuple(range(position+1))


def direct_router(bindings,*,hidden=5120,vocabulary=248320,maximum=262144):
    """Bindings map fixed N to (joint function, all independent entries table).

    The mapping never pads inputs or substitutes another length. A missing
    specialization is an explicit partial-artifact error, not domain admission.
    """
    if not bindings:raise ValueError('At least one actual specialization required')
    assignments=[];declarations=[]
    for n,(joint,entries) in sorted(bindings.items()):
        Geometry(n,hidden,vocabulary,maximum)
        if any(not isinstance(s,str) or not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*',s) for s in (joint,entries)):raise ValueError('Safe compiled symbols required')
        declarations.append(f'static SPEC_N{n}:Specialization=Specialization{{joint:{joint},entries:unsafe{{&{entries}}}}};')
        assignments.append(f'table[{n}]=Some(&SPEC_N{n});')
    source=f'''type LogitEntry=unsafe extern "C" fn(*const f32,usize)->f32;
struct Specialization{{joint:fn(&[f32])->Vec<f32>,entries:&'static [LogitEntry;{vocabulary}]}}
#[derive(Debug,PartialEq)]pub enum ContextError{{InvalidEmbeddings,MissingSpecialization,InvalidLogit}}
'''+''.join(declarations)+f'''
const fn context_table()->[Option<&'static Specialization>;{maximum}]{{let mut table=[None;{maximum}];{''.join(assignments)}table}}
static CONTEXTS:[Option<&'static Specialization>;{maximum}]=context_table();
fn specialization(input:&[f32])->Result<&'static Specialization,ContextError>{{
 if input.is_empty()||input.len()%{hidden}!=0{{return Err(ContextError::InvalidEmbeddings)}}
 let n=input.len()/{hidden};
 if n>={maximum}{{return Err(ContextError::InvalidEmbeddings)}}
 CONTEXTS[n].ok_or(ContextError::MissingSpecialization)
}}
pub fn predict_all(input:&[f32])->Result<Vec<f32>,ContextError>{{let spec=specialization(input)?;Ok((spec.joint)(input))}}
pub fn predict_logit(input:&[f32],row:usize)->Result<f32,ContextError>{{
 if row>={vocabulary}{{return Err(ContextError::InvalidLogit)}}
 let spec=specialization(input)?;Ok(unsafe{{(spec.entries[row])(input.as_ptr(),input.len())}})
}}
'''
    report={'routing':'Direct length-indexed immutable function table','hidden':hidden,'vocabulary':vocabulary,'domain':[1,maximum-1],'exclusiveContextLimit':maximum,'boundLengths':sorted(bindings),'fullDomainBound':len(bindings)==maximum-1,'missingLengthBehavior':'Explicit MissingSpecialization; artifact remains partial','absentEmbeddingPadding':False,'lengthDependentModelDecisionsInRouterOnly':True,'scope':'Dispatch bindings only; separate emitted, compiled and numerical coverage required'}
    return source,report
