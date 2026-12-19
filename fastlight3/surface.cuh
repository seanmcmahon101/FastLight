// Optional preview postfilter. Analytic primary surface guides are available
// in these four rooms. No such guides are used for external gallery scores.
D float triple(V a){return (a.x+a.y+a.z)*(1.f/3.f);}
D V positive3(V a){return v(pos(a.x),pos(a.y),pos(a.z));}
D V absvec(V a){return v(fabsf(a.x),fabsf(a.y),fabsf(a.z));}

// Fit a plane in image coordinates on each material. Its intercept, unlike a
// normalized average, can follow a gradient up to an occlusion boundary.
extern "C" __global__ void surface_fit(int N,int size,const Hit *hits,
    const V *a,const V *src,V *dst,int step,float bandwidth,float ridge,float base) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=N)return;
    Hit f=hits[p];
    V center=src[p];
    if(f.kind!=1){dst[p]=center;return;}
    int x=p%size,y=p/size;
    float bw=bandwidth/(1+f.ks*.5f);
    V sy={},sxy={},szy={};
    float s=0,sx=0,sz=0,sxx=0,szz=0,sxz=0;
    for(int j=-2;j<=2;j++) {
        int yy=y+step*j;
        if(yy<0||yy>=size) continue;
        for(int i=-2;i<=2;i++){
            int xx=x+step*i;
            if(xx<0||xx>=size) continue;
            int q=yy*size+xx;
            Hit g=hits[q];
            if(g.kind!=f.kind||g.c.x!=f.c.x||g.c.y!=f.c.y)continue;
            V dif=f.p-g.p;
            float geom=pos(1-dot(f.n,g.n))*(32.f+350.f*f.ks)+dot(dif,dif)*18.f;
            if(geom>6.f)continue;
            V z=src[q];
            V delta=z-center;
            float den=bw*(.040f+.5f*triple(z+center))+.00001f;
            float phot=dot(delta,delta)/ (3*den*den);
            float w=__expf(-.32f*(i*i+j*j)-geom)/(1.f+phot+phot*phot*.35f);
            V val=z;
            if(base>0)val=val*(1-base)+a[q]*base;
            sy=sy+val*w;
            sxy=sxy+val*(w*i);
            szy=szy+val*(w*j);
            s+=w; sx+=w*i; sz+=w*j;
            sxx+=w*i*i; szz+=w*j*j; sxz+=w*i*j;
        }
    }
    sxx+=ridge*s;
    szz+=ridge*s;
    float inv=1.f/fmaxf(sxx*szz-sxz*sxz,1.e-12f);
    float u=(szz*sx-sxz*sz)*inv;
    float v=(sxx*sz-sxz*sx)*inv;
    dst[p]=positive3((sy-sxy*u-szy*v)*(1.f/fmaxf(s-u*sx-v*sz,1.e-6f)));
}

// Estimate relative shot noise from the disagreement between streams.
// Blend the fitted illumination only where local uncertainty warrants it.
extern "C" __global__ void gate_fit(int N,int size,const V *a,const V *b,
    const V *guide,const V *src,V *dst,float lo,float hi){
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=N)return;
    int x=p%size,y=p/size;
    float d=0,s=0;
    for(int j=max(-2,-y);j<=min(2,size-y-1);j++){
        for(int i=max(-2,-x);i<=min(2,size-x-1);i++){
            int q=p+j*size+i;
            d+=triple(absvec(a[q]-b[q]));
            s+=.5f*triple(a[q]+b[q])+.01f;
        }
    }
    float w=fminf(1.f,pos((d/s-lo)/(hi-lo)));
    w=w*w*(3-2*w);
    V g=guide[p];
    dst[p]=g+(src[p]-g)*w;
}
