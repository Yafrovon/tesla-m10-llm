#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include "strata/kernels/dp4a.hpp"
__device__ __forceinline__ int old_q8p_dot4(uint32_t v, uint32_t u) {
    int t = (int) (int8_t) (v) * (int) (int8_t) (u);
    t += (int) (int8_t) (v >> 8) * (int) (int8_t) (u >> 8);
    t += (int) (int8_t) (v >> 16) * (int) (int8_t) (u >> 16);
    t += ((int32_t) v >> 24) * ((int32_t) u >> 24);
    return t;
}
__device__ __forceinline__ int old_kq_dot4(uint32_t v, uint32_t u) {
    int t = (int) (int8_t) (v) * (int) (int8_t) (u);
    t += (int) (int8_t) (v >> 8) * (int) (int8_t) (u >> 8);
    t += (int) (int8_t) (v >> 16) * (int) (int8_t) (u >> 16);
    t += ((int32_t) v >> 24) * ((int32_t) u >> 24);
    return t;
}
__device__ __forceinline__ int old_kq_dot8_4(uint32_t w, uint32_t u0, uint32_t u1) {
    int t = (int) (w & 15u) * (int) (int8_t) u0;
    t += (int) ((w >> 4) & 15u) * (int) (int8_t) (u0 >> 8);
    t += (int) ((w >> 8) & 15u) * (int) (int8_t) (u0 >> 16);
    t += (int) ((w >> 12) & 15u) * ((int32_t) u0 >> 24);
    t += (int) ((w >> 16) & 15u) * (int) (int8_t) u1;
    t += (int) ((w >> 20) & 15u) * (int) (int8_t) (u1 >> 8);
    t += (int) ((w >> 24) & 15u) * (int) (int8_t) (u1 >> 16);
    t += (int) (w >> 28) * ((int32_t) u1 >> 24);
    return t;
}
__device__ __forceinline__ int old_kq_dot8_6(uint32_t w, uint32_t h, uint32_t u0, uint32_t u1) {
    int t = (int) ((w & 15u) | ((h & 3u) << 4)) * (int) (int8_t) u0;
    t += (int) (((w >> 4) & 15u) | (((h >> 2) & 3u) << 4)) * (int) (int8_t) (u0 >> 8);
    t += (int) (((w >> 8) & 15u) | (((h >> 4) & 3u) << 4)) * (int) (int8_t) (u0 >> 16);
    t += (int) (((w >> 12) & 15u) | (((h >> 6) & 3u) << 4)) * ((int32_t) u0 >> 24);
    t += (int) (((w >> 16) & 15u) | (((h >> 8) & 3u) << 4)) * (int) (int8_t) u1;
    t += (int) (((w >> 20) & 15u) | (((h >> 10) & 3u) << 4)) * (int) (int8_t) (u1 >> 8);
    t += (int) (((w >> 24) & 15u) | (((h >> 12) & 3u) << 4)) * (int) (int8_t) (u1 >> 16);
    t += (int) ((w >> 28) | (((h >> 14) & 3u) << 4)) * ((int32_t) u1 >> 24);
    return t;
}
__device__ __forceinline__ int new_q8p_dot4(uint32_t v, uint32_t u) {
    // P1: the same four signed byte products through Maxwell's vmad byte selectors (dp4a.hpp).
    return STRATA_DP4A((int) v, (int) u, 0);
}
__device__ __forceinline__ int new_kq_dot4(uint32_t v, uint32_t u) {
    // P1: the same four signed byte products through Maxwell's vmad byte selectors (dp4a.hpp).
    return STRATA_DP4A((int) v, (int) u, 0);
}
__device__ __forceinline__ int new_kq_dot8_4(uint32_t w, uint32_t u0, uint32_t u1) {
    // P1: two vmad byte-selector dots (one per activation word) after spreading the 8 nibbles into bytes.
    const uint32_t lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
    const uint32_t w0 = __byte_perm(lo, hi, 0x5140);   // nibbles 0..3
    const uint32_t w1 = __byte_perm(lo, hi, 0x7362);   // nibbles 4..7
    return STRATA_DP4A((int) w0, (int) u0, 0) + STRATA_DP4A((int) w1, (int) u1, 0);
}
__device__ __forceinline__ int new_kq_dot8_6(uint32_t w, uint32_t h, uint32_t u0, uint32_t u1) {
    // P1: same two vmad dots as kq_dot8_4, with the high 2 bits of each weight OR'd into its byte first.
    const uint32_t lo = w & 0x0F0F0F0Fu, hi = (w >> 4) & 0x0F0F0F0Fu;
    uint32_t w0 = __byte_perm(lo, hi, 0x5140);
    uint32_t w1 = __byte_perm(lo, hi, 0x7362);
    w0 |= ((h & 0x00000003u) | ((h & 0x0000000Cu) << 6) | ((h & 0x00000030u) << 12) | ((h & 0x000000C0u) << 18)) << 4;
    w1 |= (((h & 0x00000300u) >> 8) | ((h & 0x00000C00u) >> 2) | ((h & 0x00003000u) << 4) | ((h & 0x0000C000u) << 10)) << 4;
    return STRATA_DP4A((int) w0, (int) u0, 0) + STRATA_DP4A((int) w1, (int) u1, 0);
}

#define CUDA(x) do{cudaError_t e=(x);if(e!=cudaSuccess){std::fprintf(stderr,"CUDA failure %s %s\n",#x,cudaGetErrorString(e)); return 2;}}while(0)
__device__ uint32_t seq(uint32_t z){
    z^=z>>16;z*=0x7feb352dU;z^=z>>15;z*=0x846ca68bU;return z^(z>>16);
}
__global__ void compare(unsigned* errors){
    uint32_t i=blockIdx.x*blockDim.x+threadIdx.x;
    uint32_t a=seq(i),b=seq(i+10939),c=seq(i+36764),h=seq(i+78541);
    if(i<65536){a=(i&255)*0x01010101u;b=(i>>8)*0x01010101u;c=~b;h=i;}
    else if(i<131072){h=i-65536;a=(i&1)?0xffffffffu:0;b=0x807f00ffu;c=0xff00807fu;}
    int q=0,r4=0,r6=0;
    for(int j=0;j<8;++j){
        int v=(int)((j>=4?c:b)>>((j%4)*8))&255;
        if(v>=128)v-=256;
        int lo=(a>>(4*j))&15;
        r4+=lo*v;r6+=(lo+int(((h>>(2*j))&3u)*16u))*v;
        if(j<4){int u=(a>>(8*j))&255;if(u>=128)u-=256;q+=u*v;}
    }
    const int ref[4]={q,q,r4,r6};
    const int orig[4]={old_q8p_dot4(a,b),old_kq_dot4(a,b),old_kq_dot8_4(a,b,c),old_kq_dot8_6(a,h,b,c)};
    const int mod[4]={new_q8p_dot4(a,b),new_kq_dot4(a,b),new_kq_dot8_4(a,b,c),new_kq_dot8_6(a,h,b,c)};
    for(int k=0;k<4;++k){
        if(orig[k]!=ref[k])atomicAdd(errors+k,1u);
        if(mod[k]!=ref[k])atomicAdd(errors+k+4,1u);
        if(mod[k]!=orig[k])atomicAdd(errors+k+8,1u);
    }
}
int main(){
    int n=0;CUDA(cudaGetDeviceCount(&n)); if(n!=9)return 3;
    unsigned total=0;
    for(int i=0;i<n;++i){
        cudaDeviceProp dev{};CUDA(cudaGetDeviceProperties(&dev,i));
        if((i<8 && dev.major!=5)||(i==8 && dev.major!=7))return 4;
        CUDA(cudaSetDevice(i));unsigned* p=nullptr;unsigned err[12]={};
        CUDA(cudaMalloc((void**)&p,sizeof(err)));CUDA(cudaMemset(p,0,sizeof(err)));
        compare<<<4096,256>>>(p);CUDA(cudaGetLastError());CUDA(cudaDeviceSynchronize());
        CUDA(cudaMemcpy(err,p,sizeof(err),cudaMemcpyDeviceToHost));CUDA(cudaFree(p));
        unsigned bad=0;for(auto v:err)bad+=v;
        total+=bad;std::printf("GPU %d %s sm_%d%d inputs 1048576 functions 4 errors %u\n",i,dev.name,dev.major,dev.minor,bad);

        if(bad)return 5;
    }
    return total?6:0;
}
