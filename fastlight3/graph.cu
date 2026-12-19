// Pixel signatures from a stack of common-random-number means.
// All reductions here are float32. Only the network consumes low precision.
using V = float3;
__device__ __forceinline__ float sq(float x) { return x*x; }
__device__ __forceinline__ float norm(V a) { return sq(a.x)+sq(a.y)+sq(a.z); }
__device__ __forceinline__ V operator+(V a,V b) { return make_float3(a.x+b.x,a.y+b.y,a.z+b.z); }
__device__ __forceinline__ V operator-(V a,V b) { return make_float3(a.x-b.x,a.y-b.y,a.z-b.z); }
__device__ __forceinline__ V operator*(V a,float f) { return make_float3(a.x*f,a.y*f,a.z*f); }
__device__ __forceinline__ V operator*(V a,V b) { return make_float3(a.x*b.x,a.y*b.y,a.z*b.z); }
__device__ __forceinline__ V root(V a) { return make_float3(sqrtf(a.x),sqrtf(a.y),sqrtf(a.z)); }
__device__ __forceinline__ V xyz(float4 f) { return make_float3(f.x,f.y,f.z); }
__device__ __forceinline__ float grey(V a) { return (a.x+a.y+a.z)*(1.f/3.f); }
__device__ __forceinline__ float4 rgba(V a,float f) { return make_float4(a.x,a.y,a.z,f); }
__device__ __forceinline__ float dot4(float4 t,float4 g) { return t.x*g.x+t.y*g.y+t.z*g.z+t.w*g.w; }

extern "C" __global__ void signature(const V *parts,float4 *features,int n,int k) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=n) return;
    V b={},g={},second={};
    float z[12]={};
    for(int i=0;i<k;++i) {
        V f=parts[i*n+p],r=root(f);
        b=b+f;
        second=second+f*f;
        g=g+r;
        z[i]=grey(r);
    }
    b=b*(1.f/k); g=g*(1.f/k);
    const float u=grey(g);
    float variance=0.f;
    for(int i=0;i<k;++i) {
        z[i]-=u;
        variance+=sq(z[i]);
    }
    float inv=rsqrtf(fmaxf(variance,1e-12f));
    #pragma unroll
    for(int i=0;i<3;i++){
        features[(2+i)*n+p]=make_float4(z[4*i]*inv,z[4*i+1]*inv,z[4*i+2]*inv,z[4*i+3]*inv);
    }
    float vg=fmaxf(0.f,(3*grey(b)-norm(g))/(k-1));
    float vb=fmaxf(0.f,(3*grey(second)/k-norm(b))/(k-1));
    features[p]=rgba(g,vg);
    features[n+p]=rgba(b,vb);
}

// d is NHWC, 24 channels.
extern "C" __global__ void gather(const V *a,const float4 *f,V *d,int w,int h,int rad) {
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w || y>=h)return;
    int n=w*h, p=y*w+x;
    const float4 c=f[p], b=f[n+p];
    const V u=xyz(c),v=xyz(b);
    const float4 f0=f[2*n+p],f1=f[3*n+p],f2=f[4*n+p];
    V an={},bn={},aw={},gw={};
    float wn=0,ww=0,dis=0;
    for(int j=max(-rad,-y);j<=min(rad,h-1-y);++j) {
        for(int i=max(-rad,-x);i<=min(rad,w-1-x);++i) {
            const int q=p+j*w+i;
            const float4 bq=f[n+q],gq=f[q];
            const V z=xyz(gq);
            const float rho=dot4(f0,f[2*n+q])+dot4(f1,f[3*n+q])+dot4(f2,f[4*n+q]);
            const float distance=norm(u-z)/(c.w+gq.w+.00005f*(norm(u)+norm(z))+1.e-12f);
            const float spatial=i*i+j*j;
            const float edge=fmaxf(0.f,1-rho);
            float p1=__expf(-.94f*distance-.082f*spatial-1.65f*edge);
            float p2=__expf(-.20f*distance-.037f*spatial-.58f*edge);
            if(q==p) p1=p2=1;
            an=an+a[q]*p1;
            bn=bn+xyz(bq)*p1;
            aw=aw+a[q]*p2;
            gw=gw+(z*z)*p2;
            dis+=p2*fabsf(grey(a[q])-grey(xyz(bq)));
            wn+=p1;
            ww+=p2;
        }
    }
    d[8*p]=a[p];
    d[8*p+1]=v;
    d[8*p+2]=u*u;
    d[8*p+3]=an*(1.f/wn);
    d[8*p+4]=bn*(1.f/wn);
    d[8*p+5]=aw*(1.f/ww);
    d[8*p+6]=gw*(1.f/ww);
    d[8*p+7]=make_float3(1.f/wn,1.f/ww,sqrtf(b.w));
}
