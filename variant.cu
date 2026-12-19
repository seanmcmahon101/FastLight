using V=float3;
__device__ float sq(float x){return x*x;}
__device__ float ss(V a){return a.x*a.x+a.y*a.y+a.z*a.z;}
__device__ V operator+(V a,V b){return make_float3(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ V operator-(V a,V b){return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ V operator*(V a,float f){return make_float3(a.x*f,a.y*f,a.z*f);}
__device__ V operator*(V a,V b){return make_float3(a.x*b.x,a.y*b.y,a.z*b.z);}
__device__ V root(V a){return make_float3(sqrtf(a.x),sqrtf(a.y),sqrtf(a.z));}
__device__ V xyz(float4 f){return make_float3(f.x,f.y,f.z);}
__device__ float grey(V a){return (a.x+a.y+a.z)/3.f;}
__device__ float sat(float x){return fminf(1.f,fmaxf(0.f,x));}
__device__ float4 rgba(V a,float f){return make_float4(a.x,a.y,a.z,f);}
__device__ float dif4(float4 t,float4 g){return sq(t.x-g.x)+sq(t.y-g.y)+sq(t.z-g.z)+sq(t.w-g.w);}

extern "C" __global__ void pilot(const V *a,const V *parts,float4 *desc,int n){
 int p=blockIdx.x*blockDim.x+threadIdx.x;
 if(p>=n) return;
 V m={},gm={};
 float lums[12],raw2=0;
 for(int j=0;j<12;j++) {
  V v=parts[j*n+p];
  m=m+v; raw2+=ss(v);
  V sv=root(v);gm=gm+sv;
  lums[j]=grey(sv);
 }
 m=m*(1.f/12);gm=gm*(1.f/12);
 float mu=grey(gm);
 float var=fmaxf(0.f,(3*grey(m)-ss(gm))/11.f);
 float lumvar=0;
 for(int j=0;j<12;j++)lumvar+=sq(lums[j]-mu);
 float inv=rsqrtf(lumvar+1.e-16f);
 for(int j=0;j<3;j++){
   float4 feature=make_float4((lums[4*j]-mu)*inv,(lums[4*j+1]-mu)*inv,(lums[4*j+2]-mu)*inv,(lums[4*j+3]-mu)*inv);
   desc[(2+j)*n+p]=feature;
 }
 desc[p]=rgba(gm,var);
 desc[n+p]=rgba(m,fmaxf(0.f,(raw2/12-ss(m))/11.f));
}
extern "C" __global__ void patch(const V *a,const float4 *attrs,V *out,int w,int h,int rad,
 float vs,float ms,float shrink,float sp,float mix,float bias,float sym,float mode,float cscale){
 int p=blockIdx.x*blockDim.x+threadIdx.x;
 int n=w*h;
 if(p>=n)return;
 int x=p%w,y=p/w;
 float4 f=attrs[p],mf=attrs[n+p];
 V mu=xyz(f),b=xyz(mf),a0=a[p];
 const float4 g0=attrs[2*n+p],g1=attrs[3*n+p],g2=attrs[4*n+p];
 V sum={},inc={},diff={},asum={};
 float wt=0,sumv=0,sumd=0,sumr=0,sumw2=0;
 for(int j=-rad;j<=rad;j++){
   if(y+j<0||y+j>=h) continue;
   for(int i=-rad;i<=rad;i++){
    if(x+i<0||x+i>=w)continue;
    int q=p+j*w+i;
    float4 fq=attrs[q],mq=attrs[n+q]; V u=xyz(fq);
    float mm=1.e-8f+.5f*(ss(u)+ss(mu));
    float d=ss(mu-u);
    float vc=f.w+fq.w;
    float loss=.5f*(dif4(g0,attrs[2*n+q])+dif4(g1,attrs[3*n+q])+dif4(g2,attrs[4*n+q]));
    float rho=1-loss;
    float vr=vc-2.f*(1-sym)*rho*sqrtf(f.w*fq.w)+.0000001f+mm*.00001f;
    float stat=d/vr;
    float dist=vs*stat+ms*d/mm+cscale*loss;
    float penalty=sp*(i*i+j*j);
    float fx=__expf(-dist-penalty);
    float k=sat(1.f-shrink/(stat+1.e-7f));
    float gi=mix*k;
    V dt=mu*mu-u*u;
    float scale=1;
    if(mode>0) {
      scale=fminf(1.75f,(ss(mu)+1e-5f)/(ss(u)+1e-5f));
      if(mode==1)dt=b-xyz(mq);
      if(mode==2)dt=a[q]*(scale-1.f);
      if(mode==3)gi=fminf(gi,sat(rho*1.25f));
      if(mode==4)gi=mix*sat(rho*1.25f);
      if(mode==5)gi=mix*sat(1.5f*rho-.5f);
    }
    sum=sum+(a[q]+dt*gi)*fx;
    inc=inc+dt*fx;
    wt+=fx;
    sumv+=vr*fx;
    sumd+=d*fx;
    sumr+=k*fx;
    sumw2+=fx*fx;
   }
 }
 V pred=sum*(1.f/wt);
 float conf=sat(1.f/wt);
 float bw=bias>=0?bias:(-bias)*conf;
 out[p]=pred+(b-pred)*bw;
}
