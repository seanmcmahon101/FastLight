// One light vertex, reused by independently addressed camera vertices.
// Density ratios are in area measure. Each directed segment receives both
// a camera proposal and a proposal from a cosine-sampled emitter path.
D float cosine_pdf(Hit h,V d){
    float c=pos(dot(h.n,d));
    if(c<=0)return 0;
    float pdf=(1.f-h.ks)*c/pi;
    if(h.ks>0)pdf+=h.ks*(exponent+1)/(2*pi)*powf(pos(dot(mirror(h),d)),exponent);
    return pdf;
}
D float brdf(Hit h,V d){
    float f=(1.f-h.ks)/pi;
    if(h.ks>0)f+=h.ks*(exponent+2)/(2*pi)*powf(pos(dot(mirror(h),d)),exponent);
    return f;
}
extern "C" __global__ void lights(int N,int size,int s,unsigned long long seed,Hit *pool){
    INDEX;
    float a=rng.r(),b=rng.r(),r=sqrtf(rng.r()),phi=2*pi*rng.r();
    V d=v(r*cosf(phi),-sqrtf(pos(1-r*r)),r*sinf(phi));
    pool[id]=trace(lamp(a,b,s),unit(d),s,count);
}
D V proposal(Hit x,Hit y,int s,int candidates){
    if(y.kind!=1)return grey(0);
    V d=y.p-x.p;
    float r2=dot(d,d);
    if(r2<1.e-12f)return grey(0);
    d=d*rsqrtf(r2);
    float cx=dot(x.n,d),cy=-dot(y.n,d);
    if(cx<=0 || cy<=0)return grey(0);
    // p_L = G(light,y)/pi. Reconstruct the emitter plane distance.
    float lightD=(1.f-y.p.y)/fmaxf(y.wo.y,1.e-10f);
    float pL=pos(dot(y.n,y.wo))*pos(y.wo.y)/(pi*lightD*lightD);
    float pC=cosine_pdf(x,d)*cy/r2;
    if(pL<=0 || pC<=0)return grey(0);
    float powerScale=pi*.64f*.54f*(cx*cy/r2)*brdf(x,d)*brdf(y,d*(-1.f));
    return power(s)*y.c*(powerScale*pL/(pC+candidates*pL));
}

D V connect(Hit x,const Hit *pool,int len,int s,RNG &rng,int &count,int candidates){
    // Stream candidates through one reservoir. Its weights already include
    // the MIS denominator, so the final sum is NOT divided by M again.
    float sum=0;
    V chosen=grey(0),end=grey(0);
    for(int i=0;i<candidates;i++){
        Hit y=pool[int(rng.r()*len)%len];
        V a=proposal(x,y,s,candidates);
        float w=peak(a);
        sum+=w;
        if(rng.r()*sum<w){chosen=a;end=y.p;}
    }
    if(sum<=0)return grey(0);
    V d=end-x.p;
    Hit stop=trace(x.p,unit(d),s,count);
    V dist=stop.p-x.p;
    if(stop.kind && dot(dist,dist)<dot(d,d)*(1.f-1.e-4f))return grey(0);
    return chosen*(sum/peak(chosen));
}

D V camera_direct(Hit x,Hit y,int s,RNG &rng,int &count,int candidates){
    float a=rng.r(),b=rng.r();
    V l=lamp(a,b,s);
    V lit=visible(y,l,s,count);
    if(peak(lit)<=0)return grey(0);
    V d=l-y.p;
    float r2=dot(d,d);
    float pL=pos(dot(y.n,d))*pos(d.y)/(pi*r2*r2);
    float pC=cosine_pdf(x,y.wo*(-1.f))*pos(dot(y.n,y.wo))/dot(y.p-x.p,y.p-x.p);
    return lit*(pC/fmaxf(1.e-24f,pC+candidates*pL));
}

// Beginning at the first BSDF hit, roll out with balance weights at every edge.
// A VPL connection at y represents the second bounce and is counted once.
D V connected_tail(Hit prev,Hit y,V thru,int s,const Hit *pool,int len,int candidates,
                   RNG &rng,int &count,V &immediate){
    V result=grey(0);
    int depth=0;
    while(y.kind==1){
        V d=thru*camera_direct(prev,y,s,rng,count,depth==0?candidates:min(4,candidates));
        if(depth==0)immediate=immediate+d;
        result=result+d;
        if(++depth>=3){
            if(rng.r()>=.75f)break;
            thru=thru*(1/.75f);
        }
        result=result+thru*y.c*connect(y,pool,len,s,rng,count,min(4,candidates));
        prev=y;
        thru=thru*bounce(y,s,rng,count);
    }
    return result;
}
