// Appended to transport.cu at compilation. Preserve the original transport and reference.
#include <mma.h>
#include <cuda_fp16.h>
namespace wm = nvcuda::wmma;

// Warp-local MLP. Each warp evaluates 16 points. Weights are row-major [out,in].
// Shared activation buffers alternate to avoid read/write hazards between tiles.
template<int K, bool relu>
D void linear64(const half *x, const half *w, half *y){
    using A = wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major>;
    using B = wm::fragment<wm::matrix_b,16,16,16,half,wm::col_major>;
    using C = wm::fragment<wm::accumulator,16,16,16,half>;
    #pragma unroll
    for(int j=0;j<64;j+=16){
        C acc;
        wm::fill_fragment(acc,__float2half(0.f));
        #pragma unroll
        for(int k=0;k<K;k+=16){
            A a; B b;
            wm::load_matrix_sync(a,x+k,K);
            wm::load_matrix_sync(b,w+j*K+k,K);
            wm::mma_sync(acc,a,b,acc);
        }
        if(relu){
            #pragma unroll
            for(int i=0;i<acc.num_elements;i++)
                acc.x[i]=__hmax(acc.x[i],__float2half(0.f));
        }
        wm::store_matrix_sync(y+j,acc,64,wm::mem_row_major);
    }
    __syncwarp();
}

extern "C" __global__ void fused(int n,const half *x,const half *w1,
    const half *w2,const half *w3,half *y){
    __shared__ __align__(32) half temp[4][2048];
    int base=(blockIdx.x*4+threadIdx.x/32)*16;
    if(base>=n)return;
    half *a=temp[threadIdx.x/32], *b=a+1024;
    linear64<16,true>(x+base*16,w1,a);
    linear64<64,true>(a,w2,b);
    linear64<64,false>(b,w3,y+base*64);
}

D void half_inputs(half *dst,Hit h,int scene){
    float t[16];
    features(t,h,scene);
    #pragma unroll
    for(int j=0;j<16;j++)dst[j]=__float2half(t[j]);
}

extern "C" __global__ void primary(int N,int size,int s,unsigned long long seed,
    Hit *hits,half *inputs){
    INDEX;
    Hit h=camera(id,size,s,count);
    hits[id]=h;
    half_inputs(inputs+id*16,h,s);
}

// A piecewise-constant control on the two variates of the first BSDF sample.
// Integrating over the independent Phong/diffuse mixture needs no extra factor.
// The fourth channel predicts mean absolute magnitude for guiding.
struct Cell { half x,y,z,m; };
D V rgb(Cell a){return v(pos(float(a.x)),pos(float(a.y)),pos(float(a.z)));}
extern "C" __global__ void integrate(int N,int size,int s,unsigned long long seed,
    const Cell *q,V *integral,float *cdf,float strength,const Hit *hits,float *priority){
    INDEX;
    V sum=grey(0);
    float total=0, mass[16];
    #pragma unroll
    for(int b=0;b<16;b++){
        Cell a=q[id*16+b];
        sum=sum+rgb(a);
        total+=.005f+pos(float(a.m));
        mass[b]=total;
    }
    integral[id]=hits[id].kind==1?sum*hits[id].c*(1.f/16):grey(0);
    // The fourth output is the conditional relative deviation in adaptive mode.
    priority[id]=hits[id].kind==1?fminf(3.f,fmaxf(.15f,total/16)):.15f;
    #pragma unroll
    for(int b=0;b<16;b++)
        cdf[id*16+b]=(1-strength)*((b+1)*(1.f/16))+strength*(mass[b]/total);
}

// Input is a randomly shifted digital net. The scramble is shared only
// across pixels in the correlated stream. Dimensions beyond 5 are iid.
D float digital(unsigned shift, unsigned sobol){
    return (float((shift^sobol)>>9)+.5f)*0x1p-23f;
}
D V scatter_uv(Hit &h,int s,float lobe,float u,float w,int &count){
    bool glossy=lobe<h.ks;
    V axis=glossy?mirror(h):h.n;
    V ex=unit(cross(fabsf(axis.x)<.8f?v(1,0,0):v(0,1,0),axis));
    float z=glossy?powf(u,1.f/(exponent+1)):sqrtf(u);
    float phi=2*pi*w;
    V dir=unit(axis*z+(ex*cosf(phi)+cross(axis,ex)*sinf(phi))*sqrtf(pos(1-z*z)));
    float cosN=dot(dir,h.n);
    if(cosN<=0){h.kind=0;return grey(0);}
    float weight=glossy?(exponent+2)/(exponent+1)*cosN:1.f;
    h=trace(h.p,dir,s,count);
    return h.kind==1 ? grey(weight):grey(0);
}

// Each full path yields a supervised example AND a rendering-equation transition.
// y is the next vertex. target = f; immediate = D(y); beta = W/c * c(y).
struct Example { half y[16]; V target,immediate,beta; int bin; };
static_assert(sizeof(Example)==72 && sizeof(Hit)==56,"Python buffer layout");

// Prefix apportionment gives each pixel at least one path, and a fixed
// whole-frame budget. Every decision precedes the current path samples.
extern "C" __global__ void schedule(int N,int samples,const double *prefix,
    int *jobs,int *starts){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N)return;
    int extra=N*(samples-1);
    double sum=prefix[N-1];
    int first=i+(i?int(extra*(prefix[i-1]/sum)):0);
    int last=i+1+int(extra*(prefix[i]/sum));
    starts[i]=first;
    if(i==N-1)starts[N]=N*samples;
    for(int j=first;j<last;j++)jobs[j]=i;
}
extern "C" __global__ void average(int N,const V *data,const int *starts,V *out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N)return;
    V a=grey(0);
    for(int j=starts[i];j<starts[i+1];j++)a=a+data[j];
    out[i]=a*(1.f/(starts[i+1]-starts[i]));
}

extern "C" __global__ void paths(int N,int size,int s,unsigned long long seed,
    int offset,int na,int paired,int neural,int guided,int restir,
    const Hit *hits,const Cell *pred,const float *cdf,const unsigned *net,
    V *raw,V *ctrl,int *counts,Example *replay,int active,const Hit *pool,int len,int candidates,
    int adaptive,const int *jobs,const int *starts,float2 *history,float eta){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=N)return;
    int p=size*size,pix=id%p,j=offset+id/p;
    bool shared=paired && j>=na;
    int stream=shared?p:pix;
    int index=shared?j-na:j;
    if(adaptive){
        pix=jobs[id];index=id-starts[pix];stream=shared?p:pix;
        j=shared?index+na:index;
    }
    int count=0;
    RNG shift(seed,stream);
    RNG rng(seed^0x75dafe46421e3347ull,stream);
    rng.state+=(unsigned long long)index*0x6eed0e9da4d94a4full;
    float x[5];
    #pragma unroll
    for(int k=0;k<5;k++)
        x[k]=digital(unsigned(shift.r()*4294967296.f),net[5*index+k]);
    Hit h=hits[pix];
    V d=grey(0);
    if(!restir)d=h.kind==2?power(s):visible(h,lamp(x[3],x[4],s),s,count);
    V color=h.c, g=grey(0), f=grey(0), a=grey(0), beta=grey(0);
    int bin=0;
    float inv=1;
    if(h.kind==1){
        float u=x[0],w=x[1];
        if(guided){
            // Invert the piecewise PDF and remap the fractional part within the cell.
            const float *c=cdf+pix*16;
            #pragma unroll
            for(int k=0;k<15;k++)bin+=int(u>=c[k]);
            float lo=bin==0?0:c[bin-1], hi=bin==15?1:c[bin];
            inv=1.f/(16.f*(hi-lo));
            u=((bin>>2)+(u-lo)/(hi-lo))*.25f;
            w=((bin&3)+w)*.25f;
        }else bin=int(u*4)*4+int(w*4);
        if(active)g=rgb(pred[pix*16+bin]);
        Hit origin=h;
        V thru=scatter_uv(h,s,x[2],u,w,count);
        if(len){
            V connect0=connect(origin,pool,len,s,rng,count,candidates);
            d=d+color*connect0;
            if(h.kind==1){
                beta=thru*h.c;
                f=connected_tail(origin,h,thru,s,pool,len,candidates,rng,count,a);
            }
            // This term has its own proposal, so it is not divided by the guide PDF.
            if(j==0 && neural){
                Example &ex=replay[pix];
                half_inputs(ex.y,h,s);
                ex.target=f+connect0;ex.immediate=a+connect0;ex.beta=beta;ex.bin=bin;
            }
        }else
        if(h.kind==1){
            a=thru*nee(h,s,rng,count);
            beta=thru*h.c;
            Hit z=h;
            V b=bounce(z,s,rng,count);
            f=a+thru*b*tail(z,s,rng,count);
        }
    }
    if(j==0 && neural && (!len || hits[pix].kind!=1)){
        Example &ex=replay[pix];
        half_inputs(ex.y,h,s);
        ex.target=f;ex.immediate=a;ex.beta=beta;ex.bin=bin;
    }
    raw[id]=d+color*f*inv;
    if(j==0 && neural){
        float val=(raw[id].x+raw[id].y+raw[id].z)/3;
        float2 old=history[pix];
        history[pix]=make_float2(old.x+eta*(val-old.x),old.y+eta*(val*val-old.y));
    }
    if(active)ctrl[id]=color*g*inv;
    counts[id]=count;
}

extern "C" __global__ void pack_training(int N,int size,int s,unsigned long long seed,
    int batch,const half *x,const Example *replay,half *input,float *values,int *indices,
    const float2 *history,float *sigma){
    INDEX;
    int i=int(rng.r()*(size*size))%(size*size);
    const Example &ex=replay[i];
    int row=(id/batch)*batch*2+id%batch;
    #pragma unroll
    for(int k=0;k<16;k++){
        input[row*16+k]=x[i*16+k];
        input[(row+batch)*16+k]=ex.y[k];
    }
    V *out=(V *)(values+9*id);
    out[0]=ex.target;out[1]=ex.immediate;out[2]=ex.beta;
    indices[id]=ex.bin;
    float2 m=history[i];
    sigma[id]=fminf(5.f,sqrtf(pos(m.y-m.x*m.x)/(m.x*m.x+.01f)));
}

// Conditional on the geometry and previous frames, E[A]=E[B]=radiance.
// Applying any fixed linear operator K to A-B therefore adds zero in expectation.
extern "C" __global__ void spatial(int N,int size,int s,unsigned long long seed,
    const Hit *hits,const V *a,const V *b,V *out,float portion,float mix){
    INDEX;
    int x=id%size,y=id/size;
    Hit h=hits[id];
    V delta=grey(0);
    float norm=0;
    for(int j=-2;j<=2;j++){
        int yy=y+j;
        if(yy<0 || yy>=size)continue;
        for(int i=-2;i<=2;i++){
            int xx=x+i;
            if(xx<0 || xx>=size)continue;
            int k=yy*size+xx;
            Hit t=hits[k];
            if(t.kind!=h.kind || t.ks!=h.ks || dot(t.n,h.n)<.97f)continue;
            V dp=t.p-h.p;
            float w=1.f/(1+.30f*(i*i+j*j)+120.f*dot(dp,dp)
                          +(12.f+300.f*h.ks)*pos(1-dot(t.n,h.n)));
            delta=delta+(a[k]-b[k])*w;
            norm+=w;
        }
    }
    V ordinary=a[id]*portion+b[id]*(1-portion);
    V shared=b[id]+delta*(1.f/fmaxf(norm,1.e-6f));
    out[id]=ordinary*(1-mix)+shared*mix;
}
