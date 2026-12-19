// Back et al. SIGGRAPH Asia 2023, official CRN mode with a 15x15 window.
// Compile against CGLab-GIST/input-dependent-uncorrelated-weighting@7a04d92.
#include <cfloat>
#include "denoiser.cu"
#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

// Caller owns CUDA memory. The parameter search reduces on the default
// stream and synchronizes internally, exactly as in upstream runDenoiser.
API int iduw_gpu(float* out, float* buf, float* y, float* z, int w, int h, int spp) {
    dim3 threads(16,16), grid(iDivUp(w,16),iDivUp(h,16));
    const float gamma = applyParameterSelection(threads,grid,buf,y,z,w,h,15,spp/8);
    KernelDenoising<<<grid,threads>>>(out,y,z,w,h,15,spp/4,gamma);
    return (int)cudaGetLastError();
}

API int iduw_host(float* out, float* y, float* z, int w, int h, int spp) {
    const int n = w*h*3;
    Denoiser impl(w,h,15,4);
    std::vector<std::vector<float>> a,b;
    std::vector<float> result(n);
    for(int i=0;i<4;i++){
        a.emplace_back(y+n*i,y+n*(i+1));
        b.emplace_back(z+n*i,z+n*(i+1));
    }
    impl.allocMemory();
    impl.runDenoiser(result,a,b,spp,false);
    impl.deallocMemory();
    std::copy(result.begin(),result.end(),out);
    return (int)cudaGetLastError();
}
