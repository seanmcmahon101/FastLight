import torch
from evaluate_dev import evaluate
from fastlight3.fast import Fast
from fastlight3 import v4,v5
from fastlight3.bench.oidn import OIDN
from fastlight3.regression import measure

with torch.no_grad():
    prior=OIDN()
    net=v5.Model(24)
    net.load_state_dict(torch.load('../models/v5/step-11000.pt',weights_only=True,map_location='cpu'))
    net=net.cuda().eval().to(memory_format=torch.channels_last)
    def infer(a,b):
        extra=prior(a).permute(2,0,1)[None]
        with torch.autocast('cuda',dtype=torch.float16):
            return net(torch.cat([measure(a,b),extra],1))[0].permute(1,2,0)
    methods=dict(v3=Fast('../models/v3/step-12000.pt',32),
        v4=Fast('../models/v4/step-14000.pt',16,v4.Model),v5=infer)
    for k in ['tune','mid','low']:
        evaluate(methods,k,n=6)
    prior.close()
