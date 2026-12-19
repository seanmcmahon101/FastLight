import torch
from evaluate_dev import evaluate
from fastlight3.fast import Fast
from fastlight3 import v4,v6
from fastlight3.regression import measure
from fastlight3.bench.train4 import TRAIN,VAL

with torch.no_grad():
    net=v6.Model(32)
    net.load_state_dict(torch.load('../models/v6/step-20000.pt',weights_only=True,map_location='cpu'))
    net=net.cuda().eval().to(memory_format=torch.channels_last)
    def infer(a,b):
        with torch.autocast('cuda',dtype=torch.float16):
            return net(measure(a,b))[0].permute(1,2,0)
    methods=dict(v3=Fast('../models/v3/step-12000.pt',32),v4=Fast('../models/v4/step-14000.pt',16,v4.Model),v6=infer)
    evaluate(methods,'tune',VAL,n=12)
    evaluate(methods,'tune',TRAIN,n=2)
