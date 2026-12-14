// Learn a convex combination of unbiased estimators. Each candidate
// corrects a different spatial band of the *difference*, never raw radiance.
struct Bank { V member[8]; };
D V normalized(V value,float norm){return value*(1.f/fmaxf(norm,1.e-10f));}

extern "C" __global__ void mixture(int N,int size,int s,unsigned long long seed,
    const Hit *hits,const V *a,const V *b,V *out,const Cell *q,const V *integral,
    float coefficient,int learned,Bank *training,V *mean,float eta,float *balance){
    INDEX;
    int x=id%size,y=id/size;
    Hit h=hits[id];
    V sums[6]={};
    float den[6]={};
    for(int j=-4;j<=4;j++){
        int yy=y+j;
        if(yy<0 || yy>=size)continue;
        for(int i=-4;i<=4;i++){
            int xx=x+i;
            if(xx<0 || xx>=size)continue;
            int k=yy*size+xx;
            Hit t=hits[k];
            if(t.kind!=h.kind || t.ks!=h.ks || dot(t.n,h.n)<.94f)continue;
            V dp=t.p-h.p;
            float dz=pos(1.f-dot(t.n,h.n));
            float w=1.f/(1+80*dot(dp,dp)+(10.f+220.f*h.ks)*dz);
            int rad=max(abs(i),abs(j));
            V v=(a[k]-b[k])*w;
            if(rad<=1){sums[0]=sums[0]+v;den[0]+=w;}
            if(rad<=2){sums[1]=sums[1]+v;den[1]+=w;}
            sums[2]=sums[2]+v;den[2]+=w;
            if(abs(i)<=1){sums[3]=sums[3]+v;den[3]+=w;}
            if(abs(j)<=1){sums[4]=sums[4]+v;den[4]+=w;}
            float narrow=1.f/(1.f+1.5f*(i*i+j*j)+1500.f*dz);
            sums[5]=sums[5]+v*narrow;den[5]+=w*narrow;
        }
    }
    V result=grey(0), baseline=mean[id];
    V pred=coefficient!=0?integral[id]*coefficient:grey(0);
    float scale=rsqrtf(.01f+dot(baseline,baseline)/3.f);
    float total=0,independent=0,logit[8],mx=-1.e30f;
    #pragma unroll
    for(int k=0;k<8;k++){
        logit[k]=learned?float(q[16*id+k].m)+float(q[16*id+k+8].m):0.f;
        mx=fmaxf(logit[k],mx);
    }
    #pragma unroll
    for(int k=0;k<8;k++){
        V candidate=k==6?a[id]:(k==7?b[id]:b[id]+normalized(sums[k],den[k]));
        // Previous mean is independent of the new sample, and only labels
        // the NEXT training update. No radiance history in the output.
        training[id].member[k]=(candidate+pred-baseline)*scale;
        float weight=__expf(logit[k]-mx);
        total+=weight;
        if(k==6)independent=weight;
        result=result+candidate*weight;
    }
    out[id]=result*(1.f/total);
    balance[id]=independent/total;
    mean[id]=baseline*(1.f-eta)+((a[id]+b[id])*.5f+pred)*eta;
}

extern "C" __global__ void sample_bank(int N,int size,int s,unsigned long long seed,
                                      const Bank *src,Bank *dst){
    INDEX;
    int i=int(rng.r()*(size*size))%(size*size);
    dst[id]=src[i];
}
