"""Independent checks of the path data generator and sampling contract."""
from .capture import *
import sys

def native(setup,seed,spp):
    scene,w,h,_=setup
    n=w*h*spp
    sampler = mi.load_dict(dict(type="independent"))
    sampler.seed(seed,n)
    pix = dr.arange(mi.UInt32,n)//spp
    pos=(mi.Point2f(pix%w,pix//w)+sampler.next_2d())/mi.ScalarVector2f(w,h)
    ray,weight=scene.sensors()[0].sample_ray_differential(0.,0.,pos,sampler.next_2d())
    color,_,_=scene.integrator().sample(scene,sampler,ray)
    rgb=dr.block_reduce(dr.ReduceOp.Add,color*weight,spp)/spp
    return mi.TensorXf(dr.ravel(rgb),shape=(h,w,3)).numpy()

def check_random_numbers():
    spp=8
    for common in (True,False):
        n=32768*spp
        sampler=Streams(n, spp if common else n, 32487)
        draws=np.stack([sampler.next_1d().numpy().reshape(-1,spp) for _ in range(14)])
        if common:
            assert np.all(draws==draws[:,0:1,:])
            assert np.unique(draws[0]).size==spp
        else:
            assert abs(draws.mean()-.5)<.001
            assert np.max(abs(np.corrcoef(draws[0].T)-np.eye(spp)))<.03
        print("shared" if common else "independent","ok")
    # Explicitly test that all lanes in a stream see *different* paths over time.
    v=[]
    for k in range(300):
        rng=Streams(8,8,seed32(234,k))
        v.append([rng.next_1d().numpy() for _ in range(12)])
    assert np.max(abs(np.corrcoef(np.stack(v).transpose(1,0,2).reshape(12,-1))-np.eye(12)))<.09

def check_scene(name,root):
    setup=load(root,name,96,8)
    scene,w,h,limit=setup
    n=32
    pairs=[]
    # Compare blocks of the custom RGB integrator against native Mitsuba path.
    for i in range(n):
        a,bad=render(setup,32,seed32(i,387746),False,16)
        b=native(setup,seed32(i,9685),32)
        if bad or not np.isfinite(b).all():
            raise FloatingPointError(name)
        pairs.append([a,b])
    z=np.array(pairs).astype('float64')
    avg=z.mean(0)
    between=(np.square(avg[0]-avg[1])).mean()
    predicted=z.var(0,ddof=1).sum(0).mean()/n
    d=(z[:,0]-z[:,1]).mean((1,2,3))
    print(name, "native/capture means",avg[1].mean(),avg[0].mean(),
          "mean difference in SE",d.mean()/(d.std(ddof=1)/np.sqrt(n)),
          "image MSE / predicted noise",between/predicted,flush=True)

if __name__=="__main__":
    check_random_numbers()
    for label in ["cornell-box","bathroom","classroom"]:
        check_scene(label,sys.argv[1] if len(sys.argv)>1 else "../gallery")
