// FastLight. Each thread owns one path. All colours are scene-linear.
#define D __device__ __forceinline__
using V = float3;
D V v(float x, float y, float z){ return make_float3(x,y,z); }
D V grey(float a){ return v(a,a,a); }
D V operator+(V a,V b){ return v(a.x+b.x,a.y+b.y,a.z+b.z); }
D V operator-(V a,V b){ return v(a.x-b.x,a.y-b.y,a.z-b.z); }
D V operator*(V a,V b){ return v(a.x*b.x,a.y*b.y,a.z*b.z); }
D V operator*(V a,float b){ return a*grey(b); }
D float dot(V a,V b){ return a.x*b.x+a.y*b.y+a.z*b.z; }
D V cross(V a,V b){ return v(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x); }
D V unit(V a){ return a*rsqrtf(dot(a,a)); }
D float pos(float x){return fmaxf(x,0.f);}
D float peak(V a){return fmaxf(a.x,fmaxf(a.y,a.z));}
constexpr float pi=3.14159265359f, eps=0.00002f;
struct RNG {
    unsigned long long state;
    D RNG(unsigned long long seed,int id) : state(seed+id*0x9E3779B97F4A7C15ull) {}
    D float r(){
        auto z=(state+=0xd1b54a32d192ed03ull);
        z=(z^(z>>30))*0xbf58476d1ce4e5b9ull;
        z=(z^(z>>27))*0x94d049bb133111ebull;
        return (float(((z^(z>>31))>>41))+.5f)*0x1p-23f;
    }
};
struct Hit {
    V p,n,c,wo;
    float ks; // Phong fraction
    int kind; // 0 escaped, 1 surface, 2 luminaire
};
// The 32 offline training rooms use IDs 4..35. Camera, BRDF and
// path sampling stay identical to evaluation. The geometry differs.
D float dx(int s){
    if(s>=4)return -.56f+.16f*((s-4)%8);
    return s==1?.43f:(s==3?-.55f:-.20f);
}
D V power(int s){
    if(s>=4)return ((s-4)/8)%2?v(8,12,18):v(15,13,11);
    return s==1?v(8,12,18):(s==3?v(32,24,17):v(15,13,11));
}
D V lamp(float u,float w,int s){return v(dx(s)+.64f*(u-.5f),1,-.16f+.54f*(w-.5f));}
D Hit trace(V o,V d,int scene,int &count){
    count++;
    float best=1.e8f;
    Hit h={grey(0),grey(0),grey(0),d*(-1.f),0,0};
    auto test=[&](float t,V n,V c,float ks,int kind=1){
        if(t>eps && t<best){
            best=t;h.p=o+d*t;h.n=n;h.c=c;h.ks=ks;h.kind=kind;
        }
    };
    const V X=v(1,0,0),Y=v(0,1,0),Z=v(0,0,1);
    float gloss=scene==2 || scene>=20?1.f:0.f;
    // Open front. Primary rays enter through z=1.
    float t=(-1-o.z)/d.z;
    V p=o+d*t;
    if(fabsf(p.x)<=1 && fabsf(p.y)<=1) test(t,Z,grey(.72f),.24f*gloss);
    for(int a=-1;a<=1;a+=2){
        t=(a-o.x)/d.x;p=o+d*t;
        if(fabsf(p.y)<=1 && fabsf(p.z)<=1)
            test(t,X*(-a),a<0?v(.74,.135,.075):v(.08,.54,.48),.22f*gloss);
        t=(a-o.y)/d.y;p=o+d*t;
        if(fabsf(p.x)<=1 && fabsf(p.z)<=1){
            bool light=a==1 && fabsf(p.x-dx(scene))<=.32f && fabsf(p.z+.16f)<=.27f;
            test(t,Y*(-a),grey(.74f),a<0?.75f*gloss:0,light?2:1);
        }
    }
    auto ball=[&](V center,float radius,V color,float ks){
        V b=o-center;
        float B=dot(d,b),D2=B*B-dot(b,b)+radius*radius;
        if(D2>0){
            float q=-B-sqrtf(D2);
            if(q>eps && q<best) test(q,unit(b+d*q),color,ks);
        }
    };
    if(scene>=4){
        float r=.23f+.03f*((scene*3)%8);
        float z=-.46f+.125f*((scene*5)%8);
        ball(v(-.50f,r-1,z),r,grey(.83f),.95f*gloss);
        ball(v(.43f,-.57f,-z),.43f,v(.88,.56,.21),.88f*gloss);
    }else{
        ball(v(-.41,-.46,-.27),.54f,grey(.83f),.95f*gloss);
        ball(v(.45,-.65,.35),.35f,v(.88,.56,.21),.88f*gloss);
        ball(v(.52,-.78,-.53),.22f,v(.31,.48,.84),.7f*gloss);
    }
    if(scene==3){ // two-sided baffle under the emitter
        t=(.70f-o.y)/d.y;p=o+d*t;
        if(p.x>=-1 && p.x<.03f && p.z>=-1 && p.z<.43f)
            test(t,Y*(d.y>0?-1:1),grey(.68f),0);
    }
    return h;
}
D Hit camera(int id,int size,int scene,int &count){
    float x=2*((id%size+.5f)/size)-1, y=1-2*((id/size+.5f)/size);
    return trace(v(0,0,3.35f),unit(v(x,y,-2.36f)),scene,count);
}
D V mirror(Hit h){return h.n*(2*dot(h.n,h.wo))-h.wo;}
constexpr float exponent=46.f;
D V direct(Hit h,V light,int s){
    if(h.kind!=1) return grey(0);
    V d=light-h.p;
    float d2=fmaxf(dot(d,d),1.e-12f);
    d=d*rsqrtf(d2);
    float brdf=(1-h.ks)/pi;
    if(h.ks>0) brdf+=h.ks*(exponent+2)/(2*pi)*powf(pos(dot(mirror(h),d)),exponent);
    return h.c*power(s)*(brdf*pos(dot(h.n,d))*pos(d.y)*(.64f*.54f)/d2);
}
D V visible(Hit h,V light,int s,int &count){
    V F=direct(h,light,s);
    if(peak(F)<=0)return grey(0);
    return trace(h.p,unit(light-h.p),s,count).kind==2 ? F:grey(0);
}
D V nee(Hit h,int s,RNG &rng,int &count){
    float u=rng.r(),w=rng.r();
    return visible(h,lamp(u,w,s),s,count);
}
D V bounce(Hit &h,int s,RNG &rng,int &count){
    bool glossy=rng.r()<h.ks;
    V axis=glossy?mirror(h):h.n;
    V ex=unit(cross(fabsf(axis.x)<.8f?v(1,0,0):v(0,1,0),axis));
    float z=glossy?powf(rng.r(),1.f/(exponent+1)):sqrtf(rng.r());
    float phi=2*pi*rng.r();
    V dir=unit(axis*z+(ex*cosf(phi)+cross(axis,ex)*sinf(phi))*sqrtf(pos(1-z*z)));
    float cosN=dot(dir,h.n);
    if(cosN<=0){h.kind=0;return grey(0);}
    V weight=h.c*(glossy?(exponent+2)/(exponent+1)*cosN:1.f);
    h=trace(h.p,dir,s,count);
    // All non-camera emitter hits are already included by next-event estimation.
    return h.kind==1 ? weight:grey(0);
}
D V tail(Hit h,int s,RNG &rng,int &count){
    V L=grey(0),beta=grey(1);
    int depth=0;
    while(h.kind==1){
        L=L+beta*nee(h,s,rng,count);
        if(++depth>=3){
            if(rng.r()>=.75f)break;
            beta=beta*(1/.75f);
        }
        beta=beta*bounce(h,s,rng,count);
    }
    return L;
}
D void features(float *a,Hit h,int scene){
    V wo=h.wo*h.ks;
    V color=h.c;
    V values[]={h.p,h.n,color,wo};
    for(int k=0;k<4;k++){
        a[3*k]=values[k].x;a[3*k+1]=values[k].y;a[3*k+2]=values[k].z;
    }
    a[12]=h.ks;a[13]=dx(scene);a[14]=scene==3;a[15]=1;
}
#define INDEX int id=blockIdx.x*blockDim.x+threadIdx.x; if(id>=N)return; RNG rng(seed,id); int count=0
extern "C" __global__ void reference(int N,int size,int s,unsigned long long seed,V *result){
    INDEX;
    Hit h=camera(id%(size*size),size,s,count);
    result[id]=h.kind==2?power(s):tail(h,s,rng,count);
}
// Initial DI reservoirs. Positive support even if a donor sees no light.
D float target(Hit h,V l,int s){return .02f+peak(direct(h,l,s));}
extern "C" __global__ void initial(int N,int size,int s,unsigned long long seed,Hit *hits,V *reservoir){
    INDEX;
    Hit h=camera(id%(size*size),size,s,count);
    hits[id]=h;
    float sum=0;
    V selected=grey(0);
    for(int i=0;i<4;i++){
        float u=rng.r(),w=rng.r();
        float score=target(h,lamp(u,w,s),s);
        sum+=score;
        if(rng.r()*sum<score)selected=v(u,w,score);
    }
    reservoir[id]=v(selected.x,selected.y,sum/(4*selected.z));
}
extern "C" __global__ void resample(int N,int size,int s,unsigned long long seed,
    Hit *hits,V *current,V *previous,int temporal,V *result,int *rays){
    INDEX;
    Hit h=hits[id];
    count=1; // camera in initial()
    V pick=grey(0);
    float sum=0,chosen=1;
    int base=id-id%size;
    int neighbor=base+(id%size+(rng.r()<.5f?size-1:1))%size;
    for(int k=0;k<2+temporal;k++){
        V sample=k==2?previous[id]:current[k==0?id:neighbor];
        V l=lamp(sample.x,sample.y,s);
        float score=target(h,l,s);
        float weight=score*sample.z;
        sum+=weight;
        if(rng.r()*sum<weight){pick=l;chosen=score;}
    }
    result[id]=h.kind==2?power(s):visible(h,pick,s,count)*(sum/((2+temporal)*chosen));
    rays[id]=count;
}
// mode 0 full PT only, 1 cache integral only, 2 independent correction.
extern "C" __global__ void scatter(int N,int size,int s,unsigned long long seed,
    Hit *hits,int mode,float *inputs,V *weight,V *full,int *rays){
    INDEX;
    Hit h=hits[id%(size*size)];
    V w=h.kind==1?bounce(h,s,rng,count):grey(0);
    if(mode!=0){
        features(inputs+id*16,h,s);
        weight[id]=w;
    }
    if(mode!=1) full[id]=w*tail(h,s,rng,count);
    rays[id]=count;
}
// A stochastic two-step bootstrap and K independent one-step residual samples.
extern "C" __global__ void training(int N,int size,int s,unsigned long long seed,
    int K,float *inputs,V *offset,V *weight,int *rays){
    INDEX;
    Hit h=camera(int(rng.r()*(size*size))%(size*size),size,s,count);
    if(h.kind==1 && rng.r()<.85f){
        Hit y=h;
        if(peak(bounce(y,s,rng,count))>0)h=y;
    }
    features(inputs+id*16,h,s);
    for(int k=0;k<=K;k++){
        int j=k*N+id;
        Hit y=h;
        V a=grey(0),b=grey(0);
        if(y.kind==1){
            a=nee(y,s,rng,count);
            b=bounce(y,s,rng,count);
            if(k==0 && y.kind==1){
                a=a+b*nee(y,s,rng,count);
                b=b*bounce(y,s,rng,count);
            }
        }
        features(inputs+(j+N)*16,y,s);
        offset[j]=a;weight[j]=b;
    }
    rays[id]=count;
}
