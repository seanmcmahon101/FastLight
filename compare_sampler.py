import torch
from fastlight3.preview import Samples
for n in [37,128]:
    x=Samples(n,8,12)
    y=Samples(n,8,12,(100,4,2**20))
    for i in range(4):
        a,b,r=x.trace(i,473,8)
        c,d,s=y.trace(i,473,8)
        print(n,i,int(r-s),float((a-c).abs().max()),float((b-d).abs().max()),float((a-c).abs().mean()),float((b-d).abs().mean()))
