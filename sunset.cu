// FastLight 2 Sunset Showcase ("Sunset Solarium")
// Uses FastLight's FP16 Tensor Core WMMA MLP, 16-cell exact directional control,
// Sobol QMC two-stream unbiased spatial mixture, and multi-bounce sky/sun/lantern GI.
#include <mma.h>
#include <cuda_fp16.h>
namespace wm = nvcuda::wmma;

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
D V unit(V a){ return a*rsqrtf(fmaxf(dot(a,a),1.e-16f)); }
D float pos(float x){ return fmaxf(x,0.f); }
D float clampf(float x,float a,float b){ return fminf(fmaxf(x,a),b); }
D float peak(V a){ return fmaxf(a.x,fmaxf(a.y,a.z)); }
D V lerp3(V a,V b,float t){ return a*(1.f-t)+b*t; }
D float smoothstep(float a,float b,float x){
    float t=clampf((x-a)/(b-a),0.f,1.f);
    return t*t*(3.f-2.f*t);
}

constexpr float pi=3.14159265359f, eps=0.00025f;
constexpr float SUN_COS_MAX=0.99925f; // ~2.2 deg angular radius telephoto sunset sun
constexpr float SUN_SOLID_ANGLE=2.f*pi*(1.f-SUN_COS_MAX);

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

// Matches FastLight Hit layout (56 bytes: 14 floats)
struct Hit {
    V p,n,c,wo;
    float ks;   // glossy fraction
    int kind;   // 0 sky, 1 surface, 2 lantern emitter
    // Note: material exponent is encoded per surface via helper
};
static_assert(sizeof(Hit)==56,"Hit layout");

struct Cell { half x,y,z,m; };
struct Example { half y[16]; V target,immediate,beta; int bin; };
static_assert(sizeof(Example)==72,"Example layout");
struct Bank { V member[8]; };

// --- Procedural noise for sunset clouds & subtle stone/water detail ---
D float hash21(float x, float y){
    float h=sinf(x*127.1f+y*311.7f)*43758.5453123f;
    return h-floorf(h);
}
D float vnoise(float x, float y){
    float ix=floorf(x), iy=floorf(y);
    float fx=x-ix, fy=y-iy;
    float ux=fx*fx*(3.f-2.f*fx), uy=fy*fy*(3.f-2.f*fy);
    float a=hash21(ix,iy), b=hash21(ix+1.f,iy);
    float c=hash21(ix,iy+1.f), d=hash21(ix+1.f,iy+1.f);
    return (a+(b-a)*ux)+((c-a)+(a-b-c+d)*ux)*uy;
}
D float fbm(float x, float y){
    float s=0.f, amp=0.5f;
    for(int i=0;i<5;i++){
        s+=amp*vnoise(x,y);
        float nx=x*1.92f-y*0.62f+13.7f;
        float ny=x*0.62f+y*1.92f+7.3f;
        x=nx; y=ny; amp*=0.5f;
    }
    return s;
}

D V sun_dir(){ return unit(v(0.055f, 0.058f, -1.f)); }
D V sun_radiance(){ return v(52.f, 16.5f, 3.2f); }
D V lantern_pos(){ return v(-1.42f, 0.62f, 0.86f); }
constexpr float LANTERN_R=0.125f;
D V lantern_radiance(){ return v(12.f, 4.0f, 0.95f); }

// --- Physically-inspired Sunset Atmosphere + Dramatic Layered Clouds ---
D V sky_env(V d, bool include_sun){
    V sd=sun_dir();
    float h=clampf(d.y, 0.f, 1.f);
    float mu=pos(dot(d,sd));

    // Rich cinematic twilight-to-crimson-gold gradient (unclipped in ACES!)
    V zenith = v(0.022f, 0.040f, 0.16f);
    V upper  = v(0.16f,  0.07f,  0.22f);
    V midsky = v(0.62f,  0.17f,  0.20f);
    V warm   = v(1.55f,  0.38f,  0.08f);

    V col = lerp3(warm, midsky, smoothstep(0.0f, 0.13f, h));
    col = lerp3(col, upper, smoothstep(0.11f, 0.28f, h));
    col = lerp3(col, zenith, smoothstep(0.24f, 0.65f, h));

    if(d.y < 0.f){
        col = lerp3(v(0.85f, 0.24f, 0.07f), v(0.03f, 0.04f, 0.08f), smoothstep(0.f, -0.25f, d.y));
    }

    // Controlled Mie forward-scattering golden glow around the setting sun
    float horizon_fade = expf(-pos(d.y)*6.0f);
    col = col + v(0.95f, 0.28f, 0.06f) * (powf(mu, 7.f) * (0.35f + 0.65f*horizon_fade));
    col = col + v(2.60f, 0.95f, 0.22f) * powf(mu, 48.f);
    col = col + v(7.50f, 3.40f, 0.85f) * powf(mu, 260.f);

    // Dramatic layered sunset clouds visible right through the arch
    if(d.y > 0.012f){
        float dist = 2.6f / (d.y + 0.065f);
        float cx = d.x * dist * 0.28f + 1.4f;
        float cz = d.z * dist * 0.55f - 3.2f;
        float n1 = fbm(cx, cz);
        float n2 = fbm(cx*2.3f + 4.1f, cz*1.9f - 1.7f);
        float billow = n1*0.68f + n2*0.32f;
        float density = smoothstep(0.42f, 0.74f, billow);
        density *= smoothstep(0.012f, 0.075f, d.y) * (1.f - smoothstep(0.45f, 0.85f, d.y));

        // Glowing coral-gold undersides near sun, deep velvet plum-violet silhouettes
        float rim = smoothstep(0.38f, 0.68f, n1) * (0.20f + 0.80f*powf(mu, 2.5f));
        V cloud_shadow = lerp3(v(0.22f, 0.075f, 0.14f), v(0.06f, 0.045f, 0.12f), smoothstep(0.06f, 0.32f, d.y));
        V cloud_lit    = v(2.35f, 0.65f, 0.16f) * (0.35f + 1.15f*powf(mu, 3.5f));
        V cloud_col    = lerp3(cloud_shadow, cloud_lit, clampf(rim, 0.f, 1.f));
        col = lerp3(col, cloud_col, density * 0.88f);
    }

    if(include_sun && dot(d,sd) >= SUN_COS_MAX){
        float edge = smoothstep(SUN_COS_MAX, SUN_COS_MAX + 0.00032f, dot(d,sd));
        col = col + sun_radiance() * (0.40f + 0.60f*edge);
    }
    return col;
}

// --- Water wave normal helper ---
D V ocean_normal(V p, bool pool){
    if(pool){
        // Ultra-calm mirror reflecting basin with subtle ripples around the gold sphere
        float dx = p.x - 0.66f, dz = p.z - 0.42f;
        float r = sqrtf(dx*dx + dz*dz + 1.e-4f);
        float amp = 0.0028f * expf(-r * 1.4f);
        float ph = r * 22.f;
        float c = cosf(ph) * amp;
        float nx = -(dx/r)*c + 0.0010f*sinf(p.x*8.f + p.z*5.f);
        float nz = -(dz/r)*c + 0.0010f*cosf(p.x*5.f - p.z*9.f);
        return unit(v(nx, 1.f, nz));
    }
    // Open sunset sea with gentle multi-scale swells attenuated cleanly with distance
    float dist = sqrtf(p.x*p.x + p.z*p.z);
    float fade = 1.f / (1.f + 0.012f * dist);
    float gx = 0.f, gz = 0.f;
    // Swell 1
    float a1 = p.x*0.95f + p.z*2.35f;
    gx += cosf(a1)*0.022f; gz += cosf(a1)*0.055f;
    // Swell 2
    float a2 = -p.x*1.75f + p.z*4.10f + 1.4f;
    gx += -cosf(a2)*0.016f; gz += cosf(a2)*0.038f;
    // Chop 3
    float a3 = p.x*3.40f + p.z*7.80f + 2.7f;
    gx += cosf(a3)*0.011f; gz += cosf(a3)*0.025f;
    // Fine shimmer 4
    float a4 = -p.x*6.20f + p.z*13.5f + 0.6f;
    gx += -cosf(a4)*0.007f; gz += cosf(a4)*0.015f;
    return unit(v(-gx*fade, 1.f, -gz*fade));
}

// --- Material exponent encoded cleanly from hit properties ---
D float hit_exponent(Hit h){
    if(h.ks >= 0.94f) return 320.f;  // mirror pool / smoked chrome
    if(h.ks >= 0.88f) return 180.f;  // brushed gold / grazing sea
    if(h.ks >= 0.60f) return 110.f;
    if(h.ks >= 0.30f) return 48.f;
    return 24.f;                     // honed warm travertine & alabaster
}

// --- Exact Analytic Sunset Pavilion Ray Intersection ---
D Hit trace(V o, V d, int &count){
    count++;
    float best=1.e8f;
    Hit h={grey(0), grey(0), grey(0), d*(-1.f), 0.f, 0};

    auto test=[&](float t, V n, V c, float ks, int kind=1){
        if(t > eps && t < best){
            best=t; h.p=o+d*t; h.n=n; h.c=c; h.ks=ks; h.kind=kind;
        }
    };

    // Axis-aligned box helper
    auto box=[&](V bmin, V bmax, V col, float ks, int kind=1){
        float tx1=(bmin.x-o.x)/d.x, tx2=(bmax.x-o.x)/d.x;
        float tmin=fminf(tx1,tx2), tmax=fmaxf(tx1,tx2);
        int axis=0; float sign=(tx1<tx2)?-1.f:1.f;
        float ty1=(bmin.y-o.y)/d.y, ty2=(bmax.y-o.y)/d.y;
        float tymin=fminf(ty1,ty2), tymax=fmaxf(ty1,ty2);
        if(tymin>tmin){ tmin=tymin; axis=1; sign=(ty1<ty2)?-1.f:1.f; }
        tmax=fminf(tmax,tymax);
        float tz1=(bmin.z-o.z)/d.z, tz2=(bmax.z-o.z)/d.z;
        float tzmin=fminf(tz1,tz2), tzmax=fmaxf(tz1,tz2);
        if(tzmin>tmin){ tmin=tzmin; axis=2; sign=(tz1<tz2)?-1.f:1.f; }
        tmax=fminf(tmax,tzmax);
        if(tmax > fmaxf(tmin, eps) && tmin > eps && tmin < best){
            V n = axis==0?v(sign,0,0):(axis==1?v(0,sign,0):v(0,0,sign));
            V p = o + d*tmin;
            // Subtle warm travertine stone veining & tile seams
            float vein = 0.94f + 0.06f * sinf(p.x*7.5f + p.y*11.f + sinf(p.z*5.f)*1.4f);
            float seam = 1.f;
            if(axis==1){
                float gx = fabsf(p.x*1.25f - roundf(p.x*1.25f));
                float gz = fabsf(p.z*1.25f - roundf(p.z*1.25f));
                if(gx < 0.008f || gz < 0.008f) seam = 0.80f;
            }
            test(tmin, n, col*(vein*seam), ks, kind);
        }
    };

    // Sphere helper
    auto ball=[&](V center, float radius, V col, float ks, int kind=1){
        V b=o-center;
        float B=dot(d,b), D2=B*B-dot(b,b)+radius*radius;
        if(D2>0.f){
            float q=-B-sqrtf(D2);
            if(q>eps && q<best) test(q, unit(b+d*q), col, ks, kind);
        }
    };

    // 1. Open Sunset Ocean (y = 0, z < -1.55)
    if(fabsf(d.y) > 1.e-6f){
        float t = (0.f - o.y) / d.y;
        if(t > eps && t < best){
            V p = o + d*t;
            if(p.z < -1.55f || fabsf(p.x) > 3.6f){
                V wn = ocean_normal(p, false);
                if(dot(wn, d) > 0.f) wn = wn*(-1.f);
                float cosT = pos(dot(wn, d*(-1.f)));
                float fres = 0.035f + 0.965f * powf(1.f - cosT, 5.f);
                V water_albedo = lerp3(v(0.015f, 0.048f, 0.072f), v(0.95f, 0.88f, 0.82f), fres);
                test(t, wn, water_albedo, clampf(0.18f + 0.80f*fres, 0.18f, 0.96f), 1);
            }
        }
    }

    // 2. Calm Infinity Reflecting Basin inside Terrace (y = 0.085)
    if(fabsf(d.y) > 1.e-6f){
        float t = (0.085f - o.y) / d.y;
        if(t > eps && t < best){
            V p = o + d*t;
            if(fabsf(p.x) <= 1.48f && p.z >= -1.55f && p.z <= 1.55f){
                V wn = ocean_normal(p, true);
                if(dot(wn, d) > 0.f) wn = wn*(-1.f);
                float cosT = pos(dot(wn, d*(-1.f)));
                float fres = 0.04f + 0.96f * powf(1.f - cosT, 5.f);
                V pool_albedo = lerp3(v(0.025f, 0.055f, 0.070f), v(0.97f, 0.92f, 0.88f), fres);
                test(t, wn, pool_albedo, clampf(0.25f + 0.72f*fres, 0.25f, 0.96f), 1);
            }
        }
    }

    V stone      = v(0.79f, 0.67f, 0.55f); // Warm sunlit limestone/travertine
    V dark_stone = v(0.24f, 0.21f, 0.20f); // Dark basalt plinths & basin rim
    V warm_plaster = v(0.84f, 0.70f, 0.56f);

    // 3. Terrace Deck (flanking walkways + foreground deck + infinity coping)
    box(v(-3.6f, -0.25f, -1.72f), v(-1.46f, 0.14f, 4.8f), stone, 0.16f);
    box(v( 1.46f, -0.25f, -1.72f), v( 3.6f, 0.14f, 4.8f), stone, 0.16f);
    box(v(-1.48f, -0.25f,  1.54f), v( 1.48f, 0.14f, 4.8f), stone, 0.18f);
    box(v(-1.48f, -0.25f, -1.72f), v( 1.48f, 0.105f, -1.52f), dark_stone, 0.35f);
    // Pool floor slightly submerged under reflecting basin
    box(v(-1.48f, -0.25f, -1.52f), v( 1.48f, 0.02f, 1.54f), dark_stone, 0.05f);

    // 4. Monumental Sculptural Arched Pavilion Wall (z in [-1.52, -1.04], arch opening R = 1.32)
    {
        float z0 = -1.52f, z1 = -1.04f;
        float R = 1.32f, ay = 1.24f;
        auto in_arch = [&](float x, float y){
            if(y <= ay) return fabsf(x) < R;
            float dy = y - ay;
            return (x*x + dy*dy) < R*R;
        };
        // Front & back wall faces
        for(int side=0; side<2; side++){
            float zf = side==0 ? z1 : z0;
            float t = (zf - o.z) / d.z;
            if(t > eps && t < best){
                V p = o + d*t;
                if(fabsf(p.x) <= 3.6f && p.y >= 0.14f && p.y <= 3.15f && !in_arch(p.x, p.y)){
                    float vein = 0.95f + 0.05f*sinf(p.x*5.f + p.y*8.f);
                    test(t, v(0,0,side==0?1.f:-1.f), warm_plaster*vein, 0.08f);
                }
            }
        }
        // Top of wall
        {
            float t = (3.15f - o.y) / d.y;
            if(t > eps && t < best){
                V p = o + d*t;
                if(fabsf(p.x) <= 3.6f && p.z >= z0 && p.z <= z1)
                    test(t, v(0,1,0), warm_plaster, 0.08f);
            }
        }
        // Inner straight arch piers (x = ±R, y <= ay)
        for(int sgn=-1; sgn<=1; sgn+=2){
            float xf = sgn * R;
            float t = (xf - o.x) / d.x;
            if(t > eps && t < best){
                V p = o + d*t;
                if(p.y >= 0.10f && p.y <= ay && p.z >= z0 && p.z <= z1)
                    test(t, v(-float(sgn),0,0), warm_plaster*0.97f, 0.10f);
            }
        }
        // Inner cylindrical barrel-vault arch soffit (x^2 + (y - ay)^2 = R^2, y >= ay)
        {
            float ox = o.x, oy = o.y - ay;
            float A = d.x*d.x + d.y*d.y;
            float B = ox*d.x + oy*d.y;
            float C = ox*ox + oy*oy - R*R;
            float disc = B*B - A*C;
            if(disc > 0.f && A > 1.e-10f){
                float sq = sqrtf(disc);
                for(int k=0; k<2; k++){
                    float t = (k==0 ? (-B-sq) : (-B+sq)) / A;
                    if(t > eps && t < best){
                        V p = o + d*t;
                        if(p.y >= ay && p.z >= z0 && p.z <= z1){
                            V n = unit(v(-p.x, -(p.y-ay), 0.f)); // inward-facing barrel vault
                            test(t, n, warm_plaster*0.98f, 0.12f);
                        }
                    }
                }
            }
        }
    }

    // 5. Colonnade Pillars + Overhead Slatted Pergola Beams (dramatic sunset shadow bars!)
    for(int sgn=-1; sgn<=1; sgn+=2){
        float cx = sgn * 1.92f;
        for(int i=0; i<3; i++){
            float cz = -0.15f + i*1.12f;
            box(v(cx-0.14f, 0.14f, cz-0.14f), v(cx+0.14f, 2.70f, cz+0.14f), stone, 0.12f);
        }
        // Longitudinal side beams
        box(v(cx-0.16f, 2.68f, -1.10f), v(cx+0.16f, 2.92f, 2.65f), stone, 0.10f);
        // Subtle low side parapet wall
        box(v(sgn*2.48f-0.14f, 0.14f, -1.10f), v(sgn*2.48f+0.14f, 0.72f, 3.6f), warm_plaster, 0.08f);
    }
    // Slatted overhead pergola cross-beams
    for(int i=0; i<7; i++){
        float bz = -0.68f + i*0.52f;
        box(v(-2.12f, 2.74f, bz-0.065f), v(2.12f, 2.89f, bz+0.065f), v(0.54f, 0.36f, 0.24f), 0.14f);
    }

    // 6. Hero Sculptural Foreground Elements
    // Right pedestal + Brushed Warm Gold Mirror Sphere (reflects sunset arch & sky!)
    box(v(0.40f, 0.02f, 0.16f), v(0.92f, 0.16f, 0.68f), dark_stone, 0.32f);
    ball(v(0.66f, 0.51f, 0.42f), 0.35f, v(0.96f, 0.74f, 0.44f), 0.93f);

    // Left pedestal + Matte Warm Alabaster Sculpture Sphere (warm sunset rim + cool twilight shadow!)
    box(v(-1.12f, 0.02f, 0.66f), v(-0.62f, 0.16f, 1.16f), stone*0.92f, 0.16f);
    ball(v(-0.87f, 0.45f, 0.91f), 0.29f, v(0.88f, 0.80f, 0.75f), 0.12f);

    // Small smoked-chrome orb resting on the foreground pool edge
    ball(v(-0.18f, 0.245f, 1.68f), 0.105f, v(0.86f, 0.88f, 0.92f), 0.95f);

    // Cozy warm glowing lantern on left walkway pedestal (illuminates cool shadow side!)
    box(v(-1.58f, 0.14f, 0.70f), v(-1.26f, 0.50f, 1.02f), dark_stone, 0.25f);
    ball(lantern_pos(), LANTERN_R, lantern_radiance(), 0.f, 2);

    // 7. Distant Silhouetted Coastal Headlands / Sea Stacks on the Horizon
    // Cool twilight indigo-charcoal silhouettes
    ball(v(-16.5f, -7.2f, -34.f), 11.2f, v(0.025f, 0.022f, 0.045f), 0.f);
    ball(v(-10.2f, -5.8f, -30.f),  7.0f, v(0.028f, 0.024f, 0.048f), 0.f);
    ball(v(15.2f,  -7.5f, -36.f), 10.6f, v(0.025f, 0.022f, 0.045f), 0.f);
    ball(v(10.0f,  -5.0f, -29.f),  5.6f, v(0.030f, 0.026f, 0.052f), 0.f);

    return h;
}

D V mirror(Hit h){ return h.n*(2.f*dot(h.n,h.wo))-h.wo; }

D float brdf_val(Hit h, V d){
    float expn = hit_exponent(h);
    float f = (1.f - h.ks)/pi;
    if(h.ks > 0.f) f += h.ks*(expn+2.f)/(2.f*pi)*powf(pos(dot(mirror(h),d)),expn);
    return f;
}
D float brdf_pdf(Hit h, V d){
    float c = pos(dot(h.n,d));
    if(c <= 0.f) return 0.f;
    float expn = hit_exponent(h);
    float pdf = (1.f - h.ks)*c/pi;
    if(h.ks > 0.f) pdf += h.ks*(expn+1.f)/(2.f*pi)*powf(pos(dot(mirror(h),d)),expn);
    return pdf;
}

// --- Direct Illumination: MIS Sun Disc + Warm Lantern NEE ---
D V direct_sunset(Hit h, float u1, float u2, RNG &rng, int &count){
    if(h.kind != 1) return grey(0);
    V total = grey(0);

    // 1. Sample Sun Disc solid angle with balance-heuristic MIS against BSDF bounce
    {
        V sd = sun_dir();
        V ex = unit(cross(v(0,1,0), sd));
        V ey = cross(sd, ex);
        float cos_t = 1.f - u1*(1.f - SUN_COS_MAX);
        float sin_t = sqrtf(pos(1.f - cos_t*cos_t));
        float phi = 2.f*pi*u2;
        V dir = unit(sd*cos_t + (ex*cosf(phi) + ey*sinf(phi))*sin_t);
        float cosN = dot(h.n, dir);
        if(cosN > 0.f){
            float f = brdf_val(h, dir);
            if(f > 0.f){
                Hit occ = trace(h.p, dir, count);
                if(occ.kind == 0){
                    float pdf_sun = 1.f / SUN_SOLID_ANGLE;
                    float pdf_bsdf = brdf_pdf(h, dir);
                    float mis = pdf_sun / (pdf_sun + pdf_bsdf);
                    total = total + h.c * sun_radiance() * (f * cosN * SUN_SOLID_ANGLE * mis);
                }
            }
        }
    }

    // 2. Sample Warm Amber Lantern Sphere
    {
        V lc = lantern_pos();
        V toL = lc - h.p;
        float dist2 = dot(toL, toL);
        if(dist2 > LANTERN_R*LANTERN_R*1.05f){
            float dist = sqrtf(dist2);
            V axis = toL * (1.f/dist);
            float cos_max = sqrtf(pos(1.f - (LANTERN_R*LANTERN_R)/dist2));
            float omega = 2.f*pi*(1.f - cos_max);
            V ex = unit(cross(fabsf(axis.x)<0.8f?v(1,0,0):v(0,1,0), axis));
            V ey = cross(axis, ex);
            float cos_t = 1.f - rng.r()*(1.f - cos_max);
            float sin_t = sqrtf(pos(1.f - cos_t*cos_t));
            float phi = 2.f*pi*rng.r();
            V dir = unit(axis*cos_t + (ex*cosf(phi) + ey*sinf(phi))*sin_t);
            float cosN = dot(h.n, dir);
            if(cosN > 0.f){
                float f = brdf_val(h, dir);
                if(f > 0.f){
                    Hit occ = trace(h.p, dir, count);
                    if(occ.kind == 2){
                        total = total + h.c * lantern_radiance() * (f * cosN * omega);
                    }
                }
            }
        }
    }
    return total;
}

D V scatter_uv(Hit &h, float lobe, float u, float w, int &count, V &out_dir, float &out_pdf){
    bool glossy = lobe < h.ks;
    float expn = hit_exponent(h);
    V axis = glossy ? mirror(h) : h.n;
    V ex = unit(cross(fabsf(axis.x)<.8f?v(1,0,0):v(0,1,0), axis));
    float z = glossy ? powf(u, 1.f/(expn+1.f)) : sqrtf(u);
    float phi = 2.f*pi*w;
    V dir = unit(axis*z + (ex*cosf(phi) + cross(axis,ex)*sinf(phi))*sqrtf(pos(1.f-z*z)));
    out_dir = dir;
    float cosN = dot(dir, h.n);
    if(cosN <= 0.f){ h.kind=0; out_pdf=0.f; return grey(0); }
    out_pdf = brdf_pdf(h, dir);
    float weight = glossy ? (expn+2.f)/(expn+1.f)*cosN : 1.f;
    h = trace(h.p, dir, count);
    return grey(weight);
}

// Sky + MIS sun contribution when a continuation ray escapes to the sky dome
D V escaped_sky(V dir, float pdf_bsdf){
    V L = sky_env(dir, false);
    if(dot(dir, sun_dir()) >= SUN_COS_MAX && pdf_bsdf > 0.f){
        float pdf_sun = 1.f / SUN_SOLID_ANGLE;
        float mis = pdf_bsdf / (pdf_bsdf + pdf_sun);
        L = L + sun_radiance() * mis;
    }
    return L;
}

D V tail_sunset(Hit h, RNG &rng, int &count){
    V L = grey(0), beta = grey(1);
    int depth = 0;
    while(h.kind == 1 && depth < 6){
        L = L + beta * direct_sunset(h, rng.r(), rng.r(), rng, count);
        if(++depth >= 3){
            if(rng.r() >= 0.78f) break;
            beta = beta * (1.f / 0.78f);
        }
        V dir; float pdf;
        V color = h.c;
        V w = scatter_uv(h, rng.r(), rng.r(), rng.r(), count, dir, pdf);
        beta = beta * color * w;
        if(h.kind == 0){
            L = L + beta * escaped_sky(dir, pdf);
            break;
        }
        if(h.kind == 2) break; // lantern accounted for by NEE
    }
    return L;
}

// --- FastLight 16-feature encoding for the FP16 WMMA MLP (bounded for FP16 stability) ---
D void half_inputs(half *dst, Hit h){
    V wo = h.wo * h.ks;
    float t[16] = {
        tanhf(h.p.x*0.35f), tanhf(h.p.y*0.45f), tanhf(h.p.z*0.25f),
        h.n.x, h.n.y, h.n.z,
        clampf(h.c.x, 0.f, 1.f), clampf(h.c.y, 0.f, 1.f), clampf(h.c.z, 0.f, 1.f),
        wo.x, wo.y, wo.z,
        h.ks, float(h.kind==1), tanhf(h.p.z*0.08f), 1.f
    };
    #pragma unroll
    for(int j=0;j<16;j++) dst[j]=__float2half(isfinite(t[j]) ? t[j] : 0.f);
}

// --- FastLight's Warp-Local FP16 Tensor Core WMMA MLP (verbatim from probe.cu) ---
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

// --- Camera & Primary Hit Kernel (16:9 widescreen with sub-pixel AA jitter) ---
D V cam_ray(int px, int py, int W, int H, float jx, float jy){
    float aspect = float(W) / float(H);
    float u = (2.f * ((px + jx) / W) - 1.f) * aspect;
    float v_ndc = 1.f - 2.f * ((py + jy) / H);
    V pos = v(0.f, 1.06f, 3.68f);
    V fwd = unit(v(0.f, 0.94f, -4.f) - pos);
    V right = unit(cross(fwd, v(0,1,0)));
    V up = cross(right, fwd);
    float tanHalf = 0.43f; // ~46 deg vertical FOV
    return unit(fwd + right*(u*tanHalf) + up*(v_ndc*tanHalf));
}

extern "C" __global__ void primary(int N, int W, int H, unsigned long long seed,
    float jx, float jy, Hit *hits, half *inputs, V *primary_sky){
    int id = blockIdx.x*blockDim.x+threadIdx.x;
    if(id >= N) return;
    int px = id % W, py = id / W;
    int count = 0;
    V dir = cam_ray(px, py, W, H, jx, jy);
    Hit h = trace(v(0.f, 1.06f, 3.68f), dir, count);
    hits[id] = h;
    half_inputs(inputs + id*16, h);
    if(h.kind == 0){
        primary_sky[id] = sky_env(dir, true);
    } else if(h.kind == 2){
        primary_sky[id] = h.c;
    } else {
        // Subtle warm golden aerial perspective haze for very distant coastal headlands
        float dist = sqrtf(dot(h.p - v(0.f, 1.06f, 3.68f), h.p - v(0.f, 1.06f, 3.68f)));
        if(dist > 15.f){
            float fog = clampf(1.f - expf(-(dist - 15.f)*0.042f), 0.f, 0.72f);
            V haze = sky_env(unit(v(dir.x, fmaxf(dir.y, 0.02f), dir.z)), false);
            h.c = lerp3(h.c, haze*0.35f, fog);
            hits[id] = h;
        }
        primary_sky[id] = grey(0);
    }
}

D float safe_pos(half a){
    float f = float(a);
    return isfinite(f) ? clampf(f, 0.f, 12.f) : 0.f;
}
D V rgb(Cell a){ return v(safe_pos(a.x), safe_pos(a.y), safe_pos(a.z)); }

extern "C" __global__ void integrate(int N, const Cell *q, V *integral, const Hit *hits){
    int id = blockIdx.x*blockDim.x+threadIdx.x;
    if(id >= N) return;
    V sum = grey(0);
    #pragma unroll
    for(int b=0; b<16; b++) sum = sum + rgb(q[id*16+b]);
    integral[id] = hits[id].kind==1 ? sum * hits[id].c * (1.f/16.f) : grey(0);
}

D float digital(unsigned shift, unsigned sobol){
    return (float((shift^sobol)>>9)+.5f)*0x1p-23f;
}

extern "C" __global__ void paths(int N, int p, unsigned long long seed,
    int offset, int na, int neural, const Hit *hits, const Cell *pred,
    const unsigned *net, const V *primary_sky, V *raw, V *ctrl, int *counts,
    Example *replay, int active, float2 *history, float eta){
    int id = blockIdx.x*blockDim.x+threadIdx.x;
    if(id >= N) return;
    int pix = id % p, j = offset + id / p;
    bool shared = j >= na;
    int stream = shared ? p : pix;
    int index = shared ? j - na : j;
    int count = 0;

    RNG shift(seed, stream);
    RNG rng(seed ^ 0x75dafe46421e3347ull, stream);
    rng.state += (unsigned long long)index * 0x6eed0e9da4d94a4full;

    float x[5];
    #pragma unroll
    for(int k=0; k<5; k++)
        x[k] = digital(unsigned(shift.r()*4294967296.f), net[5*index+k]);

    Hit h = hits[pix];
    V d = grey(0), g = grey(0), f = grey(0), imm = grey(0), beta = grey(0);
    V color = h.c;
    int bin = 0;

    if(h.kind != 1){
        d = primary_sky[pix];
    } else {
        d = direct_sunset(h, x[3], x[4], rng, count);
        float u = x[0], w = x[1];
        bin = int(u*4.f)*4 + int(w*4.f);
        if(active) g = rgb(pred[pix*16 + bin]);
        V dir; float pdf;
        V thru = scatter_uv(h, x[2], u, w, count, dir, pdf);
        if(h.kind == 0){
            f = thru * escaped_sky(dir, pdf);
            imm = f;
        } else if(h.kind == 1){
            imm = thru * direct_sunset(h, rng.r(), rng.r(), rng, count);
            beta = thru * h.c;
            Hit z = h;
            V d2; float pdf2;
            V b = scatter_uv(z, rng.r(), rng.r(), rng.r(), count, d2, pdf2);
            V sub = (z.kind == 0) ? escaped_sky(d2, pdf2) : (z.kind == 1 ? tail_sunset(z, rng, count) : grey(0));
            f = imm + thru * h.c * b * sub;
        }
    }

    if(j == 0 && neural){
        Example &ex = replay[pix];
        half_inputs(ex.y, h);
        // Clamp online training targets only (rendered estimator remains unbiased!)
        auto clamp_hdr = [](V c){
            return v(
                isfinite(c.x)?clampf(c.x,0.f,8.f):0.f,
                isfinite(c.y)?clampf(c.y,0.f,8.f):0.f,
                isfinite(c.z)?clampf(c.z,0.f,8.f):0.f
            );
        };
        ex.target = clamp_hdr(f); ex.immediate = clamp_hdr(imm); ex.beta = clamp_hdr(beta); ex.bin = bin;
    }

    V total = d + color * f;
    raw[id] = total;
    if(j == 0 && neural){
        float val = (total.x + total.y + total.z) / 3.f;
        float2 old = history[pix];
        history[pix] = make_float2(old.x + eta*(val - old.x), old.y + eta*(val*val - old.y));
    }
    if(active) ctrl[id] = color * g;
    counts[id] = count;
}

extern "C" __global__ void pack_training(int N, int p, unsigned long long seed,
    int batch, const half *x, const Example *replay, half *input, float *values,
    int *indices, const float2 *history, float *sigma){
    int id = blockIdx.x*blockDim.x+threadIdx.x;
    if(id >= N) return;
    RNG rng(seed, id);
    int i = int(rng.r() * p) % p;
    const Example &ex = replay[i];
    int row = (id/batch)*batch*2 + id%batch;
    #pragma unroll
    for(int k=0; k<16; k++){
        input[row*16+k] = x[i*16+k];
        input[(row+batch)*16+k] = ex.y[k];
    }
    V *out = (V *)(values + 9*id);
    out[0] = ex.target; out[1] = ex.immediate; out[2] = ex.beta;
    indices[id] = ex.bin;
    float2 m = history[i];
    sigma[id] = fminf(5.f, sqrtf(pos(m.y - m.x*m.x)/(m.x*m.x + .01f)));
}

extern "C" __global__ void sample_bank(int N, int p, unsigned long long seed,
    const Bank *bank, V *out){
    int id = blockIdx.x*blockDim.x+threadIdx.x;
    if(id >= N) return;
    RNG rng(seed, id);
    int i = int(rng.r() * p) % p;
    #pragma unroll
    for(int k=0; k<8; k++) out[id*8+k] = bank[i].member[k];
}

// FastLight 2's Unbiased Two-Stream Learned Spatial Mixture (adapted for W x H)
D V normalized(V value, float norm){ return value*(1.f/fmaxf(norm, 1.e-10f)); }

extern "C" __global__ void mixture(int N, int W, int H,
    const Hit *hits, const V *a, const V *b, V *out, const Cell *q, const V *integral,
    float coefficient, int learned, Bank *training, V *mean, float eta, float *balance){
    int id = blockIdx.x*blockDim.x+threadIdx.x;
    if(id >= N) return;
    int x = id % W, y = id / W;
    Hit h = hits[id];
    V sums[6] = {};
    float den[6] = {};

    if(h.kind == 1){
        for(int j=-4; j<=4; j++){
            int yy = y + j;
            if(yy < 0 || yy >= H) continue;
            for(int i=-4; i<=4; i++){
                int xx = x + i;
                if(xx < 0 || xx >= W) continue;
                int k = yy*W + xx;
                Hit t = hits[k];
                if(t.kind != h.kind || fabsf(t.ks - h.ks) > 0.15f || dot(t.n, h.n) < 0.94f) continue;
                V dp = t.p - h.p;
                float dz = pos(1.f - dot(t.n, h.n));
                float w = 1.f / (1.f + 45.f*dot(dp,dp) + (10.f + 220.f*h.ks)*dz);
                int rad = max(abs(i), abs(j));
                V diff = (a[k] - b[k]) * w;
                if(rad <= 1){ sums[0] = sums[0] + diff; den[0] += w; }
                if(rad <= 2){ sums[1] = sums[1] + diff; den[1] += w; }
                sums[2] = sums[2] + diff; den[2] += w;
                if(abs(i) <= 1){ sums[3] = sums[3] + diff; den[3] += w; }
                if(abs(j) <= 1){ sums[4] = sums[4] + diff; den[4] += w; }
                float narrow = 1.f / (1.f + 1.5f*(i*i + j*j) + 1500.f*dz);
                sums[5] = sums[5] + diff*narrow; den[5] += w*narrow;
            }
        }
    }

    V result = grey(0), baseline = mean[id];
    V pred = (coefficient != 0.f && h.kind == 1) ? integral[id]*coefficient : grey(0);
    float scale = rsqrtf(0.01f + dot(baseline, baseline)/3.f);
    float total = 0.f, independent = 0.f, logit[8], mx = -1.e30f;
    #pragma unroll
    for(int k=0; k<8; k++){
        float l = (learned && h.kind == 1) ? float(q[16*id+k].m) + float(q[16*id+k+8].m) : 0.f;
        logit[k] = isfinite(l) ? clampf(l, -12.f, 12.f) : 0.f;
        mx = fmaxf(logit[k], mx);
    }
    #pragma unroll
    for(int k=0; k<8; k++){
        V candidate = (h.kind != 1 || k == 6) ? a[id] : (k == 7 ? b[id] : b[id] + normalized(sums[k], den[k]));
        V err = (candidate + pred - baseline) * scale;
        training[id].member[k] = v(
            isfinite(err.x)?clampf(err.x,-8.f,8.f):0.f,
            isfinite(err.y)?clampf(err.y,-8.f,8.f):0.f,
            isfinite(err.z)?clampf(err.z,-8.f,8.f):0.f
        );
        float weight = __expf(logit[k] - mx);
        total += weight;
        if(k == 6) independent = weight;
        result = result + candidate * weight;
    }
    out[id] = result * (1.f / total);
    balance[id] = independent / total;
    mean[id] = baseline*(1.f - eta) + ((a[id] + b[id])*0.5f + pred)*eta;
}
