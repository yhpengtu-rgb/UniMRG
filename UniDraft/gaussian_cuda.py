"""Lazy fused Gaussian coupling; all modes use the same numerical kernel."""

import os
import torch

cpp = r"""
#include <torch/extension.h>
std::vector<torch::Tensor> gaussian_couple_cuda(torch::Tensor x,torch::Tensor mq,torch::Tensor sq,torch::Tensor mp,torch::Tensor sp,torch::Tensor u,int mode);
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("couple",&gaussian_couple_cuda);}
"""
cuda = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <math_constants.h>
__device__ double cdf(double z){return normcdf(z);}
__device__ double clamp01(double x){return fmin(1.,fmax(0.,x));}
__device__ double G(double z,double d,double r){return cdf((z-d)/r)-cdf(z);}
__device__ void roots(double d,double r,double& low,double& high){
 double inv=1./(r*r),a=.5*(1.-inv),b=d*inv,c=-.5*d*d*inv-log(r);
 double disc=fmax(0.,d*d*inv+2.*(1.-inv)*log(r));double v=-.5*(b+copysign(sqrt(disc),b));
 double z1=v/a,z2=c/v;low=fmin(z1,z2);high=fmax(z1,z2);
}
__device__ double overlap(double mp,double sp,double mq,double sq){
 double d=(mp-mq)/sq,r=sp/sq;if(sp==sq)return 2.*cdf(-fabs(d)/2.);
 double lo,hi;roots(d,r,lo,hi);double gl=G(lo,d,r),gh=G(hi,d,r);return clamp01(1.-fabs(gh-gl));
}
__device__ double residual(double mp,double sp,double mq,double sq,double u){
 if(sp==sq)return CUDART_NAN;
 double d=(mp-mq)/sq,r=sp/sq,lo,hi;roots(d,r,lo,hi);double gl=G(lo,d,r),gh=G(hi,d,r),left_mass=fmax(0.,gl),mass,total,base;
 if(sp>sq){total=fmax(0.,gl-gh);mass=u*total;if(mass<left_mass){hi=lo;lo=-CUDART_INF;base=0.;}else{lo=hi;hi=CUDART_INF;mass-=left_mass;base=gh;}}
 else{total=fmax(0.,gh-gl);mass=u*total;base=gl;}
 if(!(total>0.)||!isfinite(total))return CUDART_NAN;
 double lower=cdf((lo-d)/r),upper=cdf((hi-d)/r),goal=base+mass;
 for(int i=0;i<44;i++){
  double w=.5*(lower+upper),z=d+r*normcdfinv(fmin(1.-1e-16,fmax(1e-16,w)));double value=w-cdf(z);
  if(value<goal)lower=w;else upper=w;
 }
 double w=fmin(1.-1e-16,fmax(1e-16,.5*(lower+upper)));return mp+sp*normcdfinv(w);
}
__global__ void couple_kernel(const float* x,const float* mq,const float* sq,const float* mp,const float* sp,const double* uniforms,float* out,bool* accepted,bool* composed,int channels,int mode){
 int row=blockIdx.x,lane=threadIdx.x;bool valid=lane<channels;int at=row*channels+lane;int offset=row*(2*channels+1);
 double xx=valid?x[at]:0.,qm=valid?mq[at]:0.,qs=valid?sq[at]:1.,pm=valid?mp[at]:0.,ps=valid?sp[at]:1.;double z=(xx-qm)/qs,d=(pm-qm)/qs,dot=z*d,distance=d*d;
 double product=1.,var_product=1.;
 if(mode!=0){for(int stride=16;stride;stride/=2){dot+=__shfl_down_sync(0xffffffff,dot,stride);distance+=__shfl_down_sync(0xffffffff,distance,stride);}dot=__shfl_sync(0xffffffff,dot,0);distance=__shfl_sync(0xffffffff,distance,0);}
 if(mode==2){product=valid?overlap(pm,ps,qm,qs):1.;var_product=valid?overlap(pm,ps,pm,qs):1.;for(int stride=16;stride;stride/=2){product*=__shfl_down_sync(0xffffffff,product,stride);var_product*=__shfl_down_sync(0xffffffff,var_product,stride);}product=__shfl_sync(0xffffffff,product,0);var_product=__shfl_sync(0xffffffff,var_product,0);}
 double bound=mode==2?fmax(0.,2.*cdf(-.5*sqrt(distance))+var_product-1.):0.;bool compose=mode==1||(mode==2&&bound>product+1e-12),mean_copy=true;double value=xx;
 if(compose){mean_copy=log(uniforms[offset])<fmin(0.,dot-.5*distance);if(!mean_copy)value=pm+qs*(z-(distance>0.?2.*dot*d/distance:0.));qm=pm;}
 bool coordinate_copy=true;
 if(valid){
  double logratio=log(qs/ps)+.5*((value-qm)/qs)*((value-qm)/qs)-.5*((value-pm)/ps)*((value-pm)/ps);
  coordinate_copy=log(uniforms[offset+1+lane])<fmin(0.,logratio);
  if(!coordinate_copy){if(qs==ps)value=pm+qm-value;else value=residual(pm,ps,qm,qs,uniforms[offset+1+channels+lane]);}
  out[at]=float(value);
 }
 bool all=__all_sync(0xffffffff,coordinate_copy);if(lane==0){accepted[row]=mean_copy&&all;composed[row]=compose;}
}
std::vector<torch::Tensor> gaussian_couple_cuda(torch::Tensor x,torch::Tensor mq,torch::Tensor sq,torch::Tensor mp,torch::Tensor sp,torch::Tensor u,int mode){
 TORCH_CHECK(x.is_cuda()&&x.scalar_type()==torch::kFloat32&&x.dim()==2&&x.is_contiguous(),"contiguous float CUDA samples required");
 TORCH_CHECK(mq.device()==x.device()&&sq.device()==x.device()&&mp.device()==x.device()&&sp.device()==x.device()&&u.device()==x.device(),"same CUDA device required");
 TORCH_CHECK(mode>=0&&mode<=2,"invalid coupling mode");
 TORCH_CHECK(mq.sizes()==x.sizes()&&sq.sizes()==x.sizes()&&mp.sizes()==x.sizes()&&sp.sizes()==x.sizes(),"parameter shapes must match samples");
 TORCH_CHECK(mq.scalar_type()==torch::kFloat32&&sq.scalar_type()==torch::kFloat32&&mp.scalar_type()==torch::kFloat32&&sp.scalar_type()==torch::kFloat32,"float Gaussian parameters required");
 TORCH_CHECK(mq.is_contiguous()&&sq.is_contiguous()&&mp.is_contiguous()&&sp.is_contiguous(),"contiguous parameters required");
 int n=x.size(0),d=x.size(1);TORCH_CHECK(d>0&&d<=32,"one warp supports 1 to 32 dimensions");
 TORCH_CHECK(u.is_cuda()&&u.scalar_type()==torch::kFloat64&&u.is_contiguous()&&u.size(0)==n&&u.size(1)==2*d+1,"independent uniform per vector and coordinate required");
 const c10::cuda::CUDAGuard guard(x.device());auto out=torch::empty_like(x);auto accept=torch::empty({n},x.options().dtype(torch::kBool));auto compose=torch::empty_like(accept);auto stream=at::cuda::getCurrentCUDAStream();
 couple_kernel<<<n,32,0,stream>>>(x.data_ptr<float>(),mq.data_ptr<float>(),sq.data_ptr<float>(),mp.data_ptr<float>(),sp.data_ptr<float>(),u.data_ptr<double>(),out.data_ptr<float>(),accept.data_ptr<bool>(),compose.data_ptr<bool>(),d,mode);C10_CUDA_KERNEL_LAUNCH_CHECK();return {out,accept,compose};
}
"""

_module = None


def _load():
    global _module
    if _module is None:
        from torch.utils.cpp_extension import load_inline

        os.environ.setdefault("MAX_JOBS", "2")
        _module = load_inline(
            name="unidraft_gaussian_coupling",
            cpp_sources=cpp,
            cuda_sources=cuda,
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _module


def cuda_couple(
    sample, qmean, qstd, pmean, pstd, accept_generator=None, residual_generator=None, mode=2
):
    if not sample.is_cuda:
        raise ValueError("Fused Gaussian coupling requires CUDA")
    fields = [v.expand_as(sample).float().contiguous() for v in (sample, qmean, qstd, pmean, pstd)]
    n, channels = sample.shape
    uniforms = torch.rand(
        (n, 2 * channels + 1), device=sample.device, dtype=torch.float64, generator=accept_generator
    )
    output, accepted, _ = _load().couple(*fields, uniforms, mode)
    return output, accepted
