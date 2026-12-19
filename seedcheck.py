import numpy as np
def seed(*x): return int(np.random.SeedSequence(x).generate_state(1)[0])
seen={}
def test(k,desc):
    if k in seen:print(k,seen[k],desc)
    seen[k]=desc
for master,n,trials,ref in [(20261219,192,12,32768),(20261220,48,6,0)]:
    for i in range(3,12):
        for t in range(trials):
            for sub in range(17):
                mode=(0,sub) if sub<4 else (1,sub-4) if sub<16 else (3,)
                steps=n//8 if sub<4 else n//24 if sub<16 else n//2
                for j in range(0,steps,8):
                    test(seed(seed(master,i,t,*mode),j),(n,i,t,*mode,j))
        for g in [0,1]:
            for j in range(0,ref//2,8):
                test(seed(seed(master,i,g,2,1),j),(n,i,g,2,j))
print(len(seen))