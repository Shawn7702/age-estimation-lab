"""Translate the official FP16 OpenVINO age branch into portable FP32 ONNX."""
import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as H, numpy_helper as N, TensorProto as T

root=ET.parse('age.xml').getroot()
raw=Path('age.bin').read_bytes()
assert hashlib.sha384(raw).hexdigest()=='667b71d543f455e5683c70de8ae6db303e8c2362b1e25d3b2539a2ce80bb689ccedefb79b2111b0b8cb6dafcbb2cc5b4'
assert hashlib.sha384(Path('age.xml').read_bytes()).hexdigest()=='a3c4c149f644a8cbcf81fb9fe5c9eb2500c5a102c6dea8ed9ef748eb60e07a0205371d5a839f26592848433971ea8547'
layers={l.get('id'):l for l in root.find('layers')}
edges={i:{} for i in layers}
for e in root.find('edges'):
    edges[e.get('to-layer')][int(e.get('to-port'))]=e.get('from-layer')
inputs=lambda i:[x for _,x in sorted(edges[i].items())]
attrs=lambda layer:dict(layer.find('data').attrib)
ints=lambda value:[int(x) for x in value.split(',') if x.strip()]
names={}
nodes=[]
inits=[]
def visit(i):
    if i in names:return names[i]
    layer=layers[i]
    op=layer.get('type')
    args=inputs(i)
    dest='n'+i
    if op=='Parameter':dest='data'
    elif op=='Convert':
        a=attrs(layers[args[0]])
        assert layers[args[0]].get('type')=='Const' and a['element_type']=='f16'
        offset,size=int(a['offset']),int(a['size'])
        value=np.frombuffer(raw[offset:offset+size],dtype='<f2').astype(np.float32).reshape(ints(a['shape']))
        inits.append(N.from_array(value,dest))
    else:
        ins=[visit(arg) for arg in args]
        kw={}
        if op in ('Convolution','MaxPool'):
            a=attrs(layer)
            kw=dict(dilations=ints(a['dilations']),strides=ints(a['strides']),pads=ints(a['pads_begin'])+ints(a['pads_end']))
            if op=='MaxPool':kw.update(kernel_shape=ints(a['kernel']),ceil_mode=int(a['rounding_type']=='ceil'))
        ops={'Convolution':'Conv','MaxPool':'MaxPool','Add':'Add','ReLU':'Relu'}
        nodes.append(H.make_node(ops[op],ins,[dest],**kw))
    names[i]=dest
    return dest
age_id=next(i for i,l in layers.items() if l.get('type')=='Result' and l.get('name')=='fc3_a')
nodes.append(H.make_node('Identity',[visit(inputs(age_id)[0])],['age']))
g=H.make_graph(nodes,'OpenVINO age-only conversion',[H.make_tensor_value_info('data',T.FLOAT,[1,3,62,62])],[H.make_tensor_value_info('age',T.FLOAT,[1,1,1,1])],inits)
m=H.make_model(g,opset_imports=[H.make_opsetid('',13)],ir_version=8)
onnx.checker.check_model(m)
onnx.save(m,'publish/age-openvino.onnx')
