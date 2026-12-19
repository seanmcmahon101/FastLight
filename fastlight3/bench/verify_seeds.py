"""Reject repeated 32-bit block keys across both benchmark budgets."""
import numpy as np

def key(*x):
    return int(np.random.SeedSequence(x).generate_state(1)[0])

def verify():
    seen=set()
    def add(seed):
        if seed in seen: raise AssertionError(f"Repeated block key {seed}")
        seen.add(seed)
    for master,spp,trials,ref in ((20261219,192,12,32768),(20261220,48,6,0)):
        for i in range(3,12):
            for t in range(trials):
                buffers=[(spp//8,(0,a)) for a in range(4)]
                buffers+=[(spp//24,(1,b)) for b in range(12)]
                buffers+=[(spp//2,(3,))]
                for length,coords in buffers:
                    for j in range(0,length,8):
                        add(key(key(master,i,t,*coords),j))
            for g in (0,1):
                for j in range(0,ref//2,8):
                    add(key(key(master,i,g,2,1),j))
    if len(seen)!=41778: raise AssertionError(len(seen))
    print(len(seen),"unique keys across both budgets and reference blocks")

if __name__=="__main__":verify()
