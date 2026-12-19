"""FastLight 3 preview. Reuse the v2 primary, light-pool and path kernels.

Capture physical estimates before applying the optional learned reconstruction.
Changing the lighting discards the progressive sample buffers immediately.
"""
from time import perf_counter

import torch
from engine import SCENES, empty, stream_seed
from probe import call, sequence
from .dispatch import run
from .surface import refine

# Connection depth, number of deep candidates, maximum pool size.
DEFAULT_PROFILE=(6,4,65536)


class Samples:
    """Paired samples. A null profile uses the original fixed-arm path kernel."""

    def __init__(self, size=512, spp=8, candidates=12, profile=None):
        if profile is not None and (len(profile)!=3 or not all(type(x)==int for x in profile) or min(profile)<1 or profile[1]>32 or profile[0]>1024):
            raise ValueError("Invalid connection profile")
        self.profile = profile
        if not all(type(x)==int for x in (size,spp,candidates)) or not (8<=size<=1024 and spp in (4,6,8,10,12,16,24,32) and 0<=candidates<=32):
            raise ValueError("Use size 8..1024, spp 4,6,8,10,12,16,24,32 and 0..32 candidates")
        self.size,self.spp,self.candidates=size,spp,candidates
        self.inputs=empty(size*size,16,dtype=torch.float16)
        self.hits=empty(size*size,14)
        self.seq=sequence(spp)
        self.history=empty(size*size,2).zero_()
        self.zero=empty(1).zero_()

    def trace(self,state,seed,frame,*,independent=False):
        """Two streams by default. independent=True is a full-Sobol benchmark control."""
        if state not in range(4):
            raise ValueError("The preview supports only the four analytic rooms")
        w=self.size
        p,half=w*w,self.spp//2
        z=self.zero
        call("primary",p,w,state,stream_seed(seed,frame,22),self.hits,self.inputs)
        m=4*p if self.candidates else 0
        if self.profile and m:
            m = min(m,self.profile[2])
        pool=empty(m,14) if m else z
        if m:
            call("lights",m,w,state,stream_seed(seed,frame,26),pool)
        nrays=p+m
        count_per_chunk=max(1,2**21//p)
        a=empty(w,w,3).zero_()
        parts=empty(half,w,w,3)
        key=stream_seed(seed,frame,24)
        na = self.spp if independent else half
        for start in (0,half):
            for j in range(start,start+half,count_per_chunk):
                k=min(count_per_chunk,start+half-j)
                n=k*p
                values=parts[j-half:j-half+k] if start else empty(k,w,w,3)
                counts=empty(n,dtype=torch.int32)
                if self.profile and m:
                    edges,later,_=self.profile
                    run("room_paths",n,w,state,key,j,na,self.hits,self.seq,values,
                        counts,pool,m,self.candidates,later,edges)
                else:
                    call("paths",n,w,state,key,j,na,1,0,0,0,
                         self.hits,z,z,self.seq,values,z,counts,z,
                         0,pool,m,self.candidates,0,z,z,self.history,1.)
                nrays=nrays+counts.sum()
                if not start:
                    a.add_(values.sum(0))
        if half>12:
            parts=parts.view(8,2,w,w,3).mean(1)
        return a.div_(half),parts,nrays


class Renderer:
    def __init__(self,scene="diffuse",size=512,spp=8,seed=1,switch=0,
                 candidates=12,model=None,progressive=False,profile=DEFAULT_PROFILE,geometry=True,raw=False,matched=False):
        self.sampler=Samples(size,spp,candidates,None if matched else profile)
        self.geometry=geometry and not raw
        self.raw=raw
        self.switch=switch
        self.progressive=progressive
        if model is None and not raw:
            from .reconstruct import Reconstructor
            model=Reconstructor("live")
        self.model=model
        self.reset(scene,seed)

    def reset(self,scene,seed):
        if scene not in SCENES:
            raise ValueError(scene)
        self.scene,self.seed,self.frame=scene,seed,0
        self.age=0
        self.previous=None
        self.last_state=None
        self._progressive=self.progressive

    @torch.no_grad()
    def render(self):
        s=self.sampler
        state=0 if self.scene=="dynamic" and self.frame<self.switch else SCENES.index(self.scene)
        tick=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start=perf_counter()
        a,parts,rays=s.trace(state,self.seed,self.frame)
        if state!=self.last_state or self._progressive!=self.progressive:
            self.previous=None
            self.age=0
        self.age+=1
        if self.progressive:
            if self.previous is None:
                self.previous=a,parts
            else:
                self.previous[0].lerp_(a,1./self.age)
                self.previous[1].lerp_(parts,1./self.age)
                a,parts=self.previous
        tick.record()
        if self.raw:
            estimate=(a+parts.mean(0))*.5
        else:
            estimate=self.model(a,parts)
            if self.geometry:
                estimate=refine(a,parts,estimate,s.hits)
        end.record()
        torch.cuda.synchronize()
        ms=(perf_counter()-start)*1000
        predict=tick.elapsed_time(end)
        rec=dict(frame=self.frame,scene=self.scene,state=SCENES[state],
                 seed=self.seed,spp=s.spp,training_rays=0,render_rays=int(rays),
                 rpp=int(rays)/s.size**2,total_ms=ms,training_ms=0.,
                 inference_ms=predict,trace_other_ms=ms-predict,loss=0.,
                 history=self.age if self.progressive else 1,geometry=self.geometry,raw=self.raw,
                 original_paths=s.profile is None or not s.candidates,profile=s.profile,candidates=s.candidates)
        self.frame+=1
        self.last_state=state
        self._progressive=self.progressive
        return estimate.cpu().numpy(),rec
