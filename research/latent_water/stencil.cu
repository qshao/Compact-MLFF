// Adjoint of torch-pme 0.6.0 six-node Lagrange assignment, fixed periodic cell.
// Each block owns one atom. The three fields use the same stencil.
#include <cuda_runtime.h>
#include <cstdint>

__device__ double derivative(int j, double x) {
    // Derivative of the nodal product. Avoid divisions by x-node at grid points.
    double p = 1., d = 0.;
    #pragma unroll
    for(int k=0;k<6;++k) if(k!=j){
        double t=x+2-k;
        d=(d*t+p)/(j-k);
        p=p*t/(j-k);
    }
    return d;
}

template<bool adjoint>
__global__ void stencil(int n,int c,int nx,int ny,int nz,
    const double* u,const double* w,const double* q,double* mesh,
    double* du,double* dq) {
    const int i=blockIdx.x, t=threadIdx.x;
    __shared__ double dw[18];
    if(adjoint && t<18){
        double v=u[3*i+t%3];
        dw[t]=derivative(t/3,v-floor(v));
    }
    __syncthreads();
    if(t>=216)return;
    int a=t/36,b=t/6%6,d=t%6;
    int x=(int(floor(u[3*i]))+a-2)&(nx-1);
    int y=(int(floor(u[3*i+1]))+b-2)&(ny-1);
    int z=(int(floor(u[3*i+2]))+d-2)&(nz-1);
    double wx=w[3*(a*n+i)],wy=w[3*(b*n+i)+1],wz=w[3*(d*n+i)+2];
    double v=wx*wy*wz, h=0;
    for(int k=0;k<c;++k){
        auto index=((int64_t(k)*nx+x)*ny+y)*nz+z;
        if(adjoint){
            atomicAdd(dq+i*c+k,v*mesh[index]);
            h+=q[i*c+k]*mesh[index];
        }else atomicAdd(mesh+index,v*q[i*c+k]);
    }
    if(adjoint){
        atomicAdd(du+3*i,h*dw[3*a]*wy*wz);
        atomicAdd(du+3*i+1,h*wx*dw[3*b+1]*wz);
        atomicAdd(du+3*i+2,h*wx*wy*dw[3*d+2]);
    }
}

extern "C" int assign_mesh(int backward,int n,int c,int nx,int ny,int nz,
    const double* u,const double* w,const double* q,double* mesh,
    double* du,double* dq,cudaStream_t stream){
    if(backward)stencil<true><<<n,224,0,stream>>>(n,c,nx,ny,nz,u,w,q,mesh,du,dq);
    else stencil<false><<<n,224,0,stream>>>(n,c,nx,ny,nz,u,w,q,mesh,du,dq);
    return cudaGetLastError();
}
