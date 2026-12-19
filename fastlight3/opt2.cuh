// The two bandwidth-heavy stages around cuDNN, fused to FP32 arithmetic.
// The network alone uses FP16. Pixels are NHWC in the tensor storage.
#include <cuda_fp16.h>

__device__ __forceinline__ V abs3(V a) {return make_float3(fabsf(a.x),fabsf(a.y),fabsf(a.z));}
__device__ __forceinline__ V uniform3(float a){return make_float3(a,a,a);}
__device__ __forceinline__ void triplet(half *out, V a,V b,V floor) {
    V den=a+b+floor, v=a-b;
    out[0]=__float2half(v.x/den.x);
    out[1]=__float2half(v.y/den.y);
    out[2]=__float2half(v.z/den.z);
}
__device__ __forceinline__ V tan3(const half *x) {
    return make_float3(tanhf(float(x[0])),tanhf(float(x[1])),tanhf(float(x[2])));
}

extern "C" __global__ void guide_tiled(const V *d, half *out, V *sig, int w, int h){
    int x=blockIdx.x*blockDim.x+threadIdx.x;
    int y=blockIdx.y*blockDim.y+threadIdx.y;
    // 32 x 8 threads cover a 36 x 12 tile including the 5 x 5 support.
    // Share the two strided RGB fields instead of gathering 25 pairs per pixel.
    __shared__ V a_tile[36*12], b_tile[36*12];
    for(int r=threadIdx.y*32+threadIdx.x;r<36*12;r+=256){
        int sx=int(blockIdx.x)*32+r%36-2;
        int sy=int(blockIdx.y)*8+r/36-2;
        if(unsigned(sx)<unsigned(w) && unsigned(sy)<unsigned(h)){
            int k=8*(sy*w+sx);
            a_tile[r]=d[k]; b_tile[r]=d[k+1];
        }
    }
    __syncthreads();
    if(x>=w || y>=h)return;
    int p=y*w+x;
    V mean={},abs_delta={};
    int n=0,k=0;
    for(int j=max(-2,-y);j<=min(2,h-1-y);j++){
        for(int i=max(-2,-x);i<=min(2,w-1-x);i++){
            int q=(int(threadIdx.y)+2+j)*36+int(threadIdx.x)+2+i;
            V a=a_tile[q],b=b_tile[q];
            abs_delta=abs_delta+abs3(a-b);
            ++n;
            if(abs(i)<=1 && abs(j)<=1){
                mean=mean+(a+b);
                ++k;
            }
        }
    }
    mean=mean*(.5f/k);
    sig[p]=abs_delta*(.5f/n);
    d+=p*8;
    const V a=d[0],b=d[1],g=d[2],an=d[3],bn=d[4],aw=d[5],gw=d[6],meta=d[7];
    V m=(a+b)*.5f;
    float scale=grey(m);
    V floor=mean*.025f+uniform3(.003f*scale+1.e-10f);
    // Keep component evaluation in registers and write five aligned vectors.
    half *dst = out + 40*p;
    __align__(16) half local[40];
    out=local;
    triplet(out+0,a,b,floor);
    triplet(out+3,a,an,floor);
    triplet(out+6,b,bn,floor);
    triplet(out+9,g,gw,floor);
    triplet(out+12,an,aw,floor);
    triplet(out+15,an,bn,floor);
    triplet(out+18,b,g,floor);
    triplet(out+21,aw,gw,floor);
    triplet(out+24,m,mean,floor);
    triplet(out+27,m,uniform3(scale),floor);
    triplet(out+30,an,mean,floor);
    triplet(out+33,gw,mean,floor);
    out[36]=__float2half(meta.x);
    out[37]=__float2half(meta.y);
    out[38]=__float2half(meta.z/(scale+meta.z+1.e-9f));
    out[39]=__float2half(scale/(scale+.1f));
    #pragma unroll
    for (int i=0;i<5;i++)
        reinterpret_cast<uint4*>(dst)[i]=reinterpret_cast<const uint4*>(local)[i];
}

__device__ __forceinline__ float bound(float v,float center,float radius) {
    return fmaxf(0.f,fminf(fmaxf(v,center-radius),center+radius));
}

extern "C" __global__ void decode_fast(const V *d,const V *sig, const half *logits,V *out,int n,int pitch){
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=n)return;
    d+=p*8;
    const V a=d[0],b=d[1],g=d[2],an=d[3],bn=d[4],aw=d[5],gw=d[6];
    V base=(a+b)*.5f,u=(a-b)*.5f,s=sig[p];
    const half *x=logits+p*pitch;
    float maxval=-1.e20f,t=0,weights[8];
    #pragma unroll
    for(int j=0;j<8;j++)maxval=fmaxf(maxval,float(x[j]));
    #pragma unroll
    for(int j=0;j<8;j++){
        weights[j]=__expf(float(x[j])-maxval);
        t+=weights[j];
    }
    V v=aw*weights[0]+an*weights[1]+(aw+g-gw)*weights[2]+(an+b-bn)*weights[3]
          +base*weights[4]+a*weights[5]+b*weights[6]+(an+bn)*(.5f*weights[7]);
    V estimate=v*(1.f/t)+u*tan3(x+8)+s*tan3(x+11)+(an-aw)*tan3(x+14);
    V radius=abs3(u)+s*2.f;
    out[p]=make_float3(bound(estimate.x,base.x,radius.x),
                       bound(estimate.y,base.y,radius.y),
                       bound(estimate.z,base.z,radius.z));
}

// Copy groups of eight FP16 channels. An encoder spatial size of 2M or
// 2M-1 maps to the M coarse rows via floor(y/2) in nearest interpolation.
extern "C" __global__ void skip_fast(const uint4 *__restrict__ high,const uint4 *__restrict__ low,
    uint4 *__restrict__ out,int w,int h,int nh,int nl){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    const int size=nh+nl;
    if(id>=w*h*size)return;
    const int p=id/size,k=id%size;
    if(k<nh)out[id]=high[p*nh+k];
    else{
        const int q=(p/w/2)*((w+1)/2)+(p%w)/2;
        out[id]=low[q*nl+(k-nh)];
    }
}
