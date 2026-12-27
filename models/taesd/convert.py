"""Rebuilds VAEEncoder.mlmodelc and VAEDecoder.mlmodelc from TAESD.

Not needed for normal setup. Requires Python 3.11 and:
    pip install torch==2.7.0 "numpy<2.3" coremltools==9.0 safetensors
Place taesd.py (github.com/madebyollin/taesd) next to this script, then run it
with the folder that holds taesd_encoder.safetensors and
taesd_decoder.safetensors (huggingface.co/madebyollin/taesd).
"""
import sys, torch, coremltools as ct, numpy as np
from safetensors.torch import load_file
from taesd import Encoder, Decoder
S=0.18215
class Enc(torch.nn.Module):
    def __init__(s,m): super().__init__(); s.m=m
    def forward(s,x):
        z=s.m(x*0.5+0.5)/S
        return torch.cat([z, torch.full_like(z,-30.0)],1)   # mean, logvar
class Dec(torch.nn.Module):
    def __init__(s,m): super().__init__(); s.m=m
    def forward(s,z): return s.m(z*S)*2-1
def load(m,f):
    d=load_file(f); own=m.state_dict()
    assert len(d)==len(own),(len(d),len(own),list(d)[:4],list(own)[:4])
    if set(d)!=set(own):
        print("remapping keys", list(d)[:3], list(own)[:3]); 
        import re
        key=lambda k:[int(t) if t.isdigit() else t for t in re.split(r'[.]',k)]
        off=min(int(k.split('.')[1]) for k in d if k.split('.')[0]=='layers')
        d={k.split('.',1)[1]:v for k,v in d.items()}
        if set(d)!=set(own):
            shift=int(min(own,key=lambda k:int(k.split('.')[0])).split('.')[0])-off
            d={f"{int(k.split('.')[0])+shift}.{k.split('.',1)[1]}":v for k,v in d.items()}
    m.load_state_dict(d); return m.eval()
D=sys.argv[1]
for name,net,shape,i,o in[("VAEEncoder",Enc(load(Encoder(),D+"/taesd_encoder.safetensors")),(1,3,384,640),"x","latent"),("VAEDecoder",Dec(load(Decoder(),D+"/taesd_decoder.safetensors")),(1,4,48,80),"z","image")]:
    ex=torch.rand(shape)*2-1
    with torch.no_grad(): t=torch.jit.trace(net,ex)
    m=ct.convert(t,inputs=[ct.TensorType(name=i,shape=shape,dtype=np.float16)],outputs=[ct.TensorType(name=o,dtype=np.float32)],minimum_deployment_target=ct.target.macOS13,compute_precision=ct.precision.FLOAT16,compute_units=ct.ComputeUnit.CPU_AND_GPU)
    m.author="Ollin Boer Bohan (TAESD), converted for AIFilterCam"; m.license="MIT"; m.short_description="TAESD "+("encoder" if name=="VAEEncoder" else "decoder")+" with the ml-stable-diffusion VAE interface"
    m.save(f"{name}.mlpackage")
    import shutil; c=ct.models.utils.compile_model(f"{name}.mlpackage",f"{name}.mlmodelc"); print(name,c)
    with torch.no_grad(): a=net(ex).numpy()
    b=m.predict({i:ex.numpy().astype(np.float16)})[o]; print(name,"max diff vs torch",float(np.abs(a-b).max()),"mean",float(np.abs(a-b).mean()))
