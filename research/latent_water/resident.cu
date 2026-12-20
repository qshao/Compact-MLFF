// Thin bridge to the framework's existing velocity-Verlet kernel.
#include "device.cu"
using namespace compact;

__global__ void reset_control(Control *s){
    if(!threadIdx.x){*s=Control{};s->scale=1.;}
}
__global__ void flag(const Control *s,int *bad){
    if(!threadIdx.x)*bad=s->bad||s->rebuild;
}
extern "C" int verlet(int n,int mode,double dt,double factor,double skin,
        double* x,double* v,double* mass,double* anchor,Result* forces,
        Control* state,int* bad,cudaStream_t stream){
    static_assert(sizeof(Control)<=64 && sizeof(Result)==12*sizeof(double));
    State a{};
    a.x=x;a.v=v;a.mass=mass;a.anchor=anchor;a.forces=forces;
    a.n=n;a.dt=dt;a.factor=factor;a.kernel=4;
    a.threshold2=skin*skin*.25;a.state=state;
    for(double& height:a.box.height)height=skin;
    if(mode==0)reset_control<<<1,1,0,stream>>>(state);
    else if(mode==3)flag<<<1,1,0,stream>>>(state,bad);
    else kick<<<(n+127)/128,128,0,stream>>>(a,mode==1);
    return cudaGetLastError();
}
