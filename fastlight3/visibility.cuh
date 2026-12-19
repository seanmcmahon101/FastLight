// A shadow query for the four analytic rooms. Both endpoints are inside a
// convex box, so the enclosing walls cannot occlude the OPEN segment.
// This shortcut is invalid for arbitrary meshes or additional interior objects.
// Keep the original near tolerance and the VPL relative endpoint tolerance.
D bool blocked(V o, V e, int scene, int &count, bool vpl) {
    ++count;
    V delta=e-o;
    V d=unit(delta);
    float max_sq=dot(delta,delta)*(vpl ? 1.f-1.e-4f : 1.f);
    auto sphere=[&](V c,float radius){
        V b=o-c;
        float B=dot(d,b), disc=B*B-dot(b,b)+radius*radius;
        float t=-B-sqrtf(pos(disc));
        return disc>0 && t>eps && t*t<max_sq;
    };
    if (sphere(v(-.41f,-.46f,-.27f),.54f)
     || sphere(v(.45f,-.65f,.35f),.35f)
     || sphere(v(.52f,-.78f,-.53f),.22f)) return true;
    if(scene==3){
        float t=(.70f-o.y)/d.y;
        V p=o+d*t;
        return t>eps && t*t<max_sq && p.x>=-1 && p.x<.03f && p.z>=-1 && p.z<.43f;
    }
    return false;
}

D V illumination(Hit x,V l,int s,int &count) {
    V contribution=direct(x,l,s);
    if(peak(contribution)<=0 || blocked(x.p,l,s,count,false)) return grey(0);
    return contribution;
}

// Same weighted reservoir as connect() in connections.cuh. Only the final
// visibility query differs. Candidates use the original area proposal.
D V reservoir(Hit x,const Hit *pool,int len,int s,RNG &rng,int &count,int candidates) {
    float sum=0;
    V value=grey(0), end=grey(0);
    for(int i=0;i<candidates;++i){
        Hit y=pool[int(rng.r()*len)%len];
        V a=proposal(x,y,s,candidates);
        float w=peak(a);
        sum+=w;
        if(rng.r()*sum<w){value=a;end=y.p;}
    }
    if(sum<=0 || blocked(x.p,end,s,count,true))return grey(0);
    return value*(sum/peak(value));
}

// Complementary MIS for the same edge, including the case of pure NEE.
D V continuation(Hit x,Hit y,int s,RNG &rng,int &count,int candidates){
    float a=rng.r(),b=rng.r();
    V l=lamp(a,b,s);
    V lit=illumination(y,l,s,count);
    if(peak(lit)<=0 || candidates==0)return lit;
    V d=l-y.p;
    float r2=dot(d,d);
    float pL=pos(dot(y.n,d))*pos(d.y)/(pi*r2*r2);
    float pC=cosine_pdf(x,y.wo*(-1.f))*pos(dot(y.n,y.wo))/dot(y.p-x.p,y.p-x.p);
    return lit*(pC/fmaxf(1.e-24f,pC+candidates*pL));
}
