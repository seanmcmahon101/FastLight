"""FastLight 3 contracts, independent oracle, CUDA path and statistics."""
import numpy as np
import pytest
import torch

from fastlight3.network import feature, resolve, box
from fastlight3.reference import measure_reference, reference
from fastlight3.bench.analyze import paired, analyze, SCORES

gpu=pytest.mark.skipif(not torch.cuda.is_available(),reason="needs NVIDIA CUDA")


def inputs(h=37,w=53,k=12):
    gen=torch.Generator().manual_seed(9135)
    a=torch.rand((h,w,3),generator=gen).square()
    p=torch.rand((k,h,w,3),generator=gen).square()
    return a,p


def test_statistics_use_scenes():
    draws=np.array([[0,1],[1,0]])
    t=paired([.01,1],[.02,.5],draws)
    assert t["ratio"]==pytest.approx(1)
    assert t["wins"]==1
    rows=[dict(scene=s,trial=i,method=m,spp=192,**dict.fromkeys(SCORES,q)) for s in ("a","b") for i in (0,1) for m,q in (("quality",.2),("iicv",1.))]
    assert analyze(rows)["ratios"]["quality"]["iicv"]["relmse"]["ratio"]==pytest.approx(.2)
    with pytest.raises(ValueError,match="Incomplete"):
        analyze(rows[:-1])


def test_oracle():
    a,p=inputs(17,21,4)
    d=measure_reference(a,p)
    assert d.shape==(1,24,17,21)
    x=reference(a,p)
    assert x.shape==a.shape and torch.isfinite(x).all()
    x=reference(a,a.expand(4,-1,-1,-1))
    torch.testing.assert_close(x,a,atol=0,rtol=0)


@gpu
@pytest.mark.parametrize("k,h,w",[(2,1,1),(4,3,9),(7,23,15),(12,42,51)])
def test_signature_and_decode(k,h,w):
    from fastlight3.reconstruct import measure,_prepare,_decode
    a,p=inputs(h,w,k)
    oracle=measure_reference(a.double(),p.double()).float().cuda()
    d=measure(a.cuda(),p.cuda())
    torch.testing.assert_close(d,oracle,atol=1.e-5,rtol=2.e-4)
    f,s=_prepare(d)
    torch.testing.assert_close(f.float(),feature(d),atol=.0003,rtol=.0003)
    y=torch.randn(1,17,h,w,device="cuda").half()
    expected=resolve(d,y.float())[0].permute(1,2,0)
    torch.testing.assert_close(_decode(d,s,y),expected,atol=1.e-6,rtol=1.e-5)


@gpu
def test_envelope_permutation_and_agreement():
    from fastlight3.reconstruct import Reconstructor
    net=Reconstructor(check=True)
    a,p=(x.cuda() for x in inputs())
    x=net(a,p)
    b=p.mean(0)
    u=(a-b).abs()*.5
    radius=u+2*box(u.permute(2,0,1)[None],5)[0].permute(1,2,0)
    assert torch.all((x-(a+b)*.5).abs()<=radius+2.e-6)
    assert torch.all(x>=0)
    torch.testing.assert_close(x,net(a,p.flip(0)),atol=.002,rtol=.006)
    z=net(a,a.expand(4,-1,-1,-1))
    torch.testing.assert_close(z,a,atol=0,rtol=0)
    torch.testing.assert_close(net(a*0,p*0),a*0,atol=0,rtol=0)


@gpu
def test_tiled_inference():
    from fastlight3.reconstruct import Reconstructor
    net=Reconstructor()
    a,p=(x.cuda() for x in inputs(177,253,7))
    x=net(a,p)
    tiled=net(a,p,tile=64)
    # Different convolution shapes can select different cuDNN accumulation orders.
    assert (x-tiled).abs().mean().item()<1.e-4
    assert (x-tiled).abs().max().item()<.002


@gpu
def test_odd_strides_and_stream():
    from fastlight3.reconstruct import Reconstructor
    net=Reconstructor()
    a,p=(x.cuda().transpose(-2,-3) for x in inputs())
    y=net(a,p)
    side=torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        result=net(a.contiguous(),p.contiguous())
    side.synchronize()
    torch.testing.assert_close(result,y)


@gpu
def test_guards():
    from fastlight3.reconstruct import Reconstructor
    net=Reconstructor(check=True)
    a,p=(x.cuda() for x in inputs())
    for x,g in [(a,p[:1]),(a,p[:,:4]),(a,p.half()),(a.half(),p),(a.cpu(),p),(a,-p),(a,p*float("nan"))]:
        with pytest.raises(ValueError):
            net(x,g)
    with pytest.raises(ValueError):
        net(a,p,tile=51)


@gpu
def test_against_oracle():
    from fastlight3.reconstruct import Reconstructor
    a,p=inputs()
    x=Reconstructor()(a.cuda(),p.cuda()).cpu()
    y=reference(a,p)
    assert (x-y).abs().mean().item()<.0005
    assert (x-y).abs().max().item()<.005
