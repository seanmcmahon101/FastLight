"""Tests for the optional FastLight 3 mode of the analytic renderer."""
import numpy as np
import torch
import pytest

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason="needs NVIDIA CUDA")


def test_progressive_reset():
    from fastlight3.preview import Renderer
    r=Renderer("dynamic",64,8,126,switch=2,progressive=True)
    y,t=r.render()
    assert t["state"]=="diffuse" and t["history"]==1
    assert r.render()[1]["history"]==2
    x,t=r.render()
    assert t["state"]=="dynamic" and t["history"]==1
    other=Renderer("dynamic",64,8,126,model=r.model)
    other.frame=2
    np.testing.assert_array_equal(other.render()[0],x)
    r.reset("dynamic",126)
    np.testing.assert_array_equal(r.render()[0],y)
    r.progressive=False
    assert r.render()[1]["history"]==1 and r.previous is None


def test_raw_average():
    from fastlight3.preview import Renderer
    r=Renderer("hidden",64,8,126,progressive=True,raw=True)
    raw=[]
    for i in range(3):
        a,parts,_=r.sampler.trace(3,126,i)
        raw.append(.5*(a+parts.mean(0)))
        image,stats=r.render()
        assert stats["history"]==i+1 and stats["raw"] and not stats["geometry"]
        np.testing.assert_allclose(image,torch.stack(raw).mean(0).cpu().numpy(),atol=2.e-6,rtol=1.e-5)


@pytest.mark.parametrize("k",[4,8,12,16,24,32])
def test_group_counts(k):
    from fastlight3.preview import Samples
    data=Samples(32,k,12,(6,4,65536))
    a,parts,rays=data.trace(0,35,12)
    assert 2<=parts.shape[0]<=12
    assert parts.shape[1:]==a.shape==(32,32,3)
    assert torch.isfinite(a).all() and torch.isfinite(parts).all() and int(rays)>32**2
    with pytest.raises(ValueError): data.trace(4,35,12)


def test_visibility_against_full_intersections():
    from fastlight3.preview import Samples
    # Use identical pool, proposals, seeds and all-depth connections. A few
    # nearly grazing paths can diverge at floating-point visibility thresholds.
    original=Samples(128,8,12)
    fast=Samples(128,8,12,(100,4,4*128*128))
    for i in range(4):
        a,b,r=original.trace(i,473,8)
        c,d,s=fast.trace(i,473,8)
        assert float((a-c).abs().mean())<3.e-6
        assert float((b-d).abs().mean())<3.e-6
        assert abs(int(r)-int(s))<.001*int(r)


def test_same_count_as_preview():
    from fastlight3.preview import Renderer
    from study import create
    v2=create("preview",128,8,0)
    v2.reset("glossy",7845)
    m=Renderer("glossy",128,8,7845,matched=True)
    for _ in range(3):
        assert v2.render()[1]["render_rays"]==m.render()[1]["render_rays"]
