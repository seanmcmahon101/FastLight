// External benchmark, compiled against CGLab-GIST/imperfect-cv 7db1b4a.
// The upstream source is included as-is, including its 25-neighbour LDL solve.
// One instance at a time: the original implementation uses file-scope storage.
#include "iicv.cu"
#include <algorithm>

#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
static IICV *instance = nullptr;

API int init_buffers(int w, int h) {
    if (instance || w < SEARCH_WINSIZE || h < SEARCH_WINSIZE) return -1;
    instance = new IICV(w, h);
    instance->alloc_cuda_mem(w, h);
    cudaDeviceSetCacheConfig(cudaFuncCachePreferL1);
    cudaMemcpy(d_corrColBuf,h_corrColBuf,NUM_BUF*sizeof(cudaTextureObject_t),cudaMemcpyHostToDevice);
    cudaMemcpy(d_corrBuf,h_corrBuf,NUM_BUF_REDUCED*sizeof(cudaTextureObject_t),cudaMemcpyHostToDevice);
    return (int)cudaGetLastError();
}

API int release_buffers() {
    if (!instance) return -1;
    instance->free_cuda_mem();
    cudaFree(d_corrColBuf); // the original tester only frees d_corrBuf
    delete instance;
    instance = nullptr;
    cudaDeviceSetCacheConfig(cudaFuncCachePreferNone);
    return (int)cudaGetLastError();
}

// Literal upstream run (host inputs and outputs) for fidelity checks.
API int run_host(float4 *out, float4 *a, float4 *b, float4 *parts) {
    if (!instance) return -1;
    const int n=instance->xSize*instance->ySize;
    std::vector<float4> output(n), ai(a,a+n), bi(b,b+n);
    std::vector<std::vector<float4>> buffers;
    for (int i=0;i<NUM_BUF;i++)
        buffers.emplace_back(parts+i*n,parts+(i+1)*n);
    instance->runIICV(output, ai, bi, buffers);
    std::copy(output.begin(),output.end(),out);
    return (int)cudaGetLastError();
}

// Device-resident run. Same math, threads and kernels. Avoid CPU transfers,
// explicit synchronizations and host-side events from the original tester.
API int run_gpu(float4 *out, float4 *a, float4 *b, float4 *parts, cudaStream_t stream) {
    if (!instance) return -1;
    const int w=instance->xSize, h=instance->ySize;
    const size_t bytes=w*sizeof(float4);
    dim3 t(8,4), g(iDivUp(w,8),iDivUp(h,4));
    for(int i=0;i<NUM_BUF;i++){
        cudaError_t status=cudaMemcpy2DToArrayAsync(d_src_corrColBuf[i],0,0,parts+i*w*h,
                              bytes,bytes,h,cudaMemcpyDeviceToDevice,stream);
        if(status!=cudaSuccess) return status;
    }
    color2greyKernel<<<g,t,0,stream>>>(d_tmpImg,d_corrColBuf,b,w,h);
    for(int i=0;i<NUM_BUF_REDUCED;i++){
        cudaError_t status=cudaMemcpy2DToArrayAsync(d_src_corrBuf[i],0,0,d_tmpImg+i*w*h,
                              bytes,bytes,h,cudaMemcpyDeviceToDevice,stream);
        if(status!=cudaSuccess) return status;
    }
    selectNeighborsKernel<<<g,t,0,stream>>>(b,d_neighbors,w,h);
    computeVarianceKernel<<<g,t,0,stream>>>(d_corrBuf,d_varCorr,w,h);
    bilateralKernel<<<g,t,0,stream>>>(a,b,d_varCorr,d_neighbors,d_filteredImg,w,h);
    estErrKernel<<<g,t,0,stream>>>(d_varImg,a,d_filteredImg,d_errInde,w,h);
    cvKernel<<<g,t,0,stream>>>(a,d_errInde,b,d_corrBuf,d_neighbors,out,w,h);
    return (int)cudaGetLastError();
}
