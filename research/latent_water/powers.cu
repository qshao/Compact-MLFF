// Symmetric Cartesian moment accumulation and its position adjoint.
// One thread per edge. The exponent loops follow combinations_with_replacement.
#include <cuda_runtime.h>
#include <cstdint>

template<bool backward>
__global__ void accumulate(int n, int rows, const int64_t *index,
    const double *u, const double *w, double *mom, double *du, double *dw) {
    const int e = blockIdx.x*blockDim.x + threadIdx.x;
    if (e >= n) return;
    const int64_t row = index[e];
    if (row < 0 || row >= rows) {
        if (backward) dw[e] = NAN;
        else atomicAdd(mom, NAN);
        return;
    }
    double x[5], y[5], z[5];
    x[0] = y[0] = z[0] = 1;
    #pragma unroll
    for(int p=1; p<=4; ++p) {
        x[p] = x[p-1]*u[3*e];
        y[p] = y[p-1]*u[3*e+1];
        z[p] = z[p-1]*u[3*e+2];
    }
    double gx=0, gy=0, gz=0, gw=0;
    int pos=35*row;
    #pragma unroll
    for(int l=0; l<=4; ++l) {
        #pragma unroll
        for(int a=l; a>=0; --a) {
            #pragma unroll
            for(int b=l-a; b>=0; --b) {
                const int c=l-a-b;
                const double val=x[a]*y[b]*z[c];
                if (backward) {
                    const double g=mom[pos];
                    gw += g*val;
                    if (a) gx += g*a*x[a-1]*y[b]*z[c];
                    if (b) gy += g*b*x[a]*y[b-1]*z[c];
                    if (c) gz += g*c*x[a]*y[b]*z[c-1];
                } else if (w[e]!=0.) {
                    atomicAdd(mom+pos,w[e]*val);
                }
                ++pos;
            }
        }
    }
    if (backward) {
        du[3*e]=gx*w[e]; du[3*e+1]=gy*w[e]; du[3*e+2]=gz*w[e];
        dw[e]=gw;
    }
}

extern "C" int powers(int backward, int n, int rows, const int64_t *index,
    const double *u, const double *w, double *mom, double *du, double *dw,
    cudaStream_t stream) {
    int blocks=(n+127)/128;
    if (backward) accumulate<true><<<blocks,128,0,stream>>>(n,rows,index,u,w,mom,du,dw);
    else accumulate<false><<<blocks,128,0,stream>>>(n,rows,index,u,w,mom,du,dw);
    return cudaGetLastError();
}
