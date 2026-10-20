"""Resolve geometry, causal validity and last-position selection before algebra."""
import copy
from qwen_context_specialization import Geometry
from qwen_structural_compiler import literal,literal_value


def specialize(expression, geometry):
    if not isinstance(geometry,Geometry):raise ValueError('Fixed context geometry required')
    def resolve(node):
        if isinstance(node,list):return [resolve(value) for value in node]
        if not isinstance(node,dict):return node
        kind=node.get('kind')
        if kind=='geometry':
            values={'N':geometry.positions,'last_position':geometry.last_position,
                    'hidden':geometry.hidden,'vocabulary':geometry.vocabulary,
                    'input_coordinates':geometry.input_coordinates}
            return {'kind':'literal','dtype':'u64','value':values[node['name']]}
        if kind in ('causal','valid_position'):
            def integer(value):
                if type(value) is int:return value
                resolved=resolve(value)
                if resolved.get('kind')!='literal' or resolved.get('dtype')!='u64':
                    raise ValueError('Compile-time position must be an unsigned integer')
                return literal_value(resolved)
            if kind=='valid_position':return literal(0<=integer(node['position'])<geometry.positions)
            query,key=integer(node['query']),integer(node['key'])
            return literal(0<=key<=query<geometry.positions)
        if kind=='embedding':
            position=resolve(node['position']) if isinstance(node['position'],dict) else node['position']
            if isinstance(position,dict):
                if position.get('kind')!='literal' or position.get('dtype')!='u64':raise ValueError('Unresolved embedding position')
                position=literal_value(position)
            coordinate=node['coordinate']
            if type(position) is not int or not 0<=position<geometry.positions:
                raise ValueError('Absent token embedding cannot enter a producer')
            if type(coordinate) is not int or not 0<=coordinate<geometry.hidden:
                raise ValueError('Invalid hidden coordinate')
            return {'kind':'input','dtype':'f64','name':f'X{position*geometry.hidden+coordinate+1}'}
        if kind=='last_position_output':
            positions=node['positions']
            if len(positions)!=geometry.positions:raise ValueError('Complete causal position outputs required')
            return resolve(positions[geometry.last_position])
        if kind=='branch':
            arms=[]
            for arm in node['arms']:
                condition=resolve(arm['condition'])
                known=literal_value(condition) if condition.get('kind')=='literal' and condition.get('dtype')=='bool' else None
                if known is False:continue
                arms.append({'condition':condition,'value':resolve(arm['value'])})
                if known is True:break
            if not arms:raise ValueError('No valid position branch')
            if len(arms)==1 and arms[0]['condition']==literal(True):return arms[0]['value']
            return {'kind':'branch','dtype':node['dtype'],'arms':arms}
        if kind=='compare':
            operands=[resolve(value) for value in node['args']]
            if all(value.get('kind')=='literal' and value.get('dtype')=='u64' for value in operands):
                left,right=map(literal_value,operands)
                tests={'lt':lambda:left<right,'le':lambda:left<=right,'gt':lambda:left>right,
                    'ge':lambda:left>=right,'eq':lambda:left==right,'ne':lambda:left!=right}
                return literal(tests[node['operator']]())
            return dict(node,args=operands)
        return {key:resolve(value) for key,value in node.items()}
    result=resolve(copy.deepcopy(expression))
    pending=[]
    def audit(value):
        if isinstance(value,dict):
            if value.get('kind') in ('geometry','causal','valid_position','embedding','last_position_output'):
                pending.append(value['kind'])
            for child in value.values():audit(child)
        elif isinstance(value,list):
            for child in value:audit(child)
    audit(result)
    if pending:raise ValueError('Length decision survived specialization')
    return result


def domain(config):
    """Discover the whole exclusive domain; no selected-length delivery mode."""
    text=config.get('text_config',config)
    maximum=text['max_position_embeddings']
    if type(maximum) is not int or maximum<=1:raise ValueError('Valid checkpoint context limit required')
    return range(1,maximum)
