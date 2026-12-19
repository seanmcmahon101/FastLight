using V=float3;
__device__ float sq(float x){return x*x;}
__device__ float ss(V a){return a.x*a.x+a.y*a.y+a.z*a.z;}
__device__ V operator+(V a,V b){return make_float3(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ V operator-(V a,V b){return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ V operator*(V a,float f){return make_float3(a.x*f,a.y*f,a.z*f);}
__device__ V xyz(float4 f){return make_float3(f.x,f.y,f.z);}
__device__ float grey(V a){return (a.x+a.y+a.z)/3.f;}
__device__ float sat(float x){return fminf(1.f,fmaxf(0.f,x));}

extern "C" __global__ void pilot(const V *parts,float4 *desc,int n,int l){
 int p=blockIdx.x*blockDim.x+threadIdx.x;
 if(p>=n) return;
 V m={};float lums[12],e=0,grey2=0;
 for(int j=0;j<12;j++) {
  V v=parts[j*n+p];
  lums[j]=grey(v);
  m=m+v;
  e+=ss(v);
  grey2+=sq(lums[j]);
 }
 m=m*(1.f/12);float mu=grey(m);
 float var=0;
 for(int j=0;j<3;j++) {
   float4 acc=make_float4(lums[4*j]-mu,lums[4*j+1]-mu,lums[4*j+2]-mu,lums[4*j+3]-mu);
   desc[(1+j)*n+p]=acc;
   var+=sq(acc.x)+sq(acc.y)+sq(acc.z)+sq(acc.w);
 }
 desc[p]=make_float4(m.x,m.y,m.z,var/132.f);
}
extern "C" __global__ void patch(const V *a,const float4 *attrs,V *out,int w,int h,int rad,
 float vs,float ms,float shrink,float sp,float mix,float bias,float sym,float mode,float cscale){
 int p=blockIdx.x*blockDim.x+threadIdx.x;
 int n=w*h;
 if(p>=n)return;
 int x=p%w,y=p/w;
 float4 f=attrs[p];
 V mu=xyz(f);
 float4 feats[3];
 for(int c=0;c<3;c++)feats[c]=attrs[(c+1)*n+p];
 V sum={},inc={},diff={},asum={};
 float wt=0,sumv=0,sumd=0,sumr=0,sumw2=0;
 for(int j=-rad;j<=rad;j++){
   if(y+j<0||y+j>=h) continue;
   for(int i=-rad;i<=rad;i++){
    if(x+i<0||x+i>=w)continue;
    int q=p+j*w+i;
    float4 fq=attrs[q]; V u=xyz(fq);
    float mm=1.e-6f+.5f*(ss(u)+ss(mu));
    float d=ss(mu-u)*(1.f/3);
    float v=0;
    for(int c=0;c<3;c++){
       float4 g=attrs[(c+1)*n+q],t=feats[c];
       v+=sq(t.x-g.x)+sq(t.y-g.y)+sq(t.z-g.z)+sq(t.w-g.w);
    }
    v*=1.f/132;
    float vmean=f.w+fq.w;
    float vr=v*(1-sym)+vmean*sym+.0000001f+.00001f*mm;
    float stat=d/vr;
    float dist=vs*stat+ms*(d/(mm+vmean*16));
    float penalty=sp*(i*i+j*j);
    float fx=__expf(-dist-penalty);
    float k=sat(1.f-shrink/(stat+1.e-7f));
    float gi=1.f+mix*(k-1.f);
    V dt=mu-u;
    float f0=fminf(1.f,2.f*sqrtf(vr)*rsqrtf(ss(dt)+1e-10f));
    sum=sum+(a[q]+dt*gi)*fx;
    inc=inc+dt*fx;
    wt+=fx;
    sumv+=v*fx;
    sumd+=d*fx;
    sumr+=k*fx;
    sumw2+=fx*fx;
   }
 }
 V pred=sum*(1.f/wt);
 if(mode>0.f){
  float gain=sat(1.f-shrink*sumv/fmaxf(1e-14f,sumd));
  pred=pred+inc*((gain-1.f)/wt);
 }
 float conf=sat(1.f/wt);
 float bw=bias>=0?bias:(-bias)*conf;
 out[p]=pred+(mu-pred)*bw;
}
