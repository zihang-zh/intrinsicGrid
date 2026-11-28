// Gradient of the chroma prior with black-protection targets (igrid/training/priors.py).
// Tags 1/2 use fixed black/white targets; tag 3 uses observed RGB. Untagged rows use chroma.
// Original observation buffers and edge priors are never modified.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/block/block_reduce.cuh>

constexpr int threads=256;
__device__ void values(int row,const float* rho,const float* rgb,const float* q,
    const float* iw,const float* qhat,const int8_t* tag,float white,float black,float eps,
    float* r,float* error,float& denom,float& weight) {
    float observed[3],od=1e-5f;denom=1e-5f;
    for(int c=0;c<3;++c) {
        r[c]=expf(fminf(4.f,fmaxf(-12.f,rho[3*row+c])));denom+=r[c];
        observed[c]=rgb[3*row+c]/(q[row]+eps);od+=observed[c];
    }
    for(int c=0;c<3;++c) error[c]=(tag[row]>0) ? r[c]-(tag[row]==3?observed[c]:(tag[row]==1?white:black)) : r[c]/denom-observed[c]/od;
    weight=qhat[row]*iw[row]/(q[row]+eps);
}

__global__ void reduce_loss(int n,int capacity,const int32_t* rows,const float* rho,const float* rgb,
    const float* q,const float* iw,const float* qhat,const int8_t* tag,float white,float black,float eps,float* stats) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;float num=0.f,w=0.f;
    if(i<n) {
        int row=rows[i];
        if(row>=0&&row<capacity) {
            float r[3],e[3],d;values(row,rho,rgb,q,iw,qhat,tag,white,black,eps,r,e,d,w);
            for(int c=0;c<3;++c) num+=w*e[c]*e[c];
        }
    }
    using Reduce=cub::BlockReduce<float,threads>;
    __shared__ typename Reduce::TempStorage tmp;
    float a=Reduce(tmp).Sum(num);if(threadIdx.x==0)atomicAdd(stats,a);
    __syncthreads();float b=Reduce(tmp).Sum(w);if(threadIdx.x==0)atomicAdd(stats+1,b);
}

__global__ void backward(int n,int capacity,const int32_t* rows,const float* rho,const float* rgb,
    const float* q,const float* iw,const float* qhat,const int8_t* tag,float white,float black,float eps,
    float coefficient,const float* stats,float* grad) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    int row=rows[i];if(row<0||row>=capacity)return;
    float r[3],e[3],d,w;values(row,rho,rgb,q,iw,qhat,tag,white,black,eps,r,e,d,w);
    float dot=0.f;for(int c=0;c<3;++c)dot+=e[c]*r[c]/d;
    float scale=2.f*coefficient*w/(stats[1]+eps);
    for(int c=0;c<3;++c) {
        float raw=rho[3*row+c];
        if(raw>=-12.f&&raw<=4.f)atomicAdd(grad+3*row+c,r[c]*(scale*((tag[row]>0)?e[c]:(e[c]-dot)/d)));
    }
}

torch::Tensor run(torch::Tensor rho,torch::Tensor rgb,torch::Tensor q,torch::Tensor iw,
    torch::Tensor qhat,torch::Tensor rows,torch::Tensor tag,torch::Tensor grad,
    double white,double black,double coefficient,double eps) {
    TORCH_CHECK(rho.is_cuda()&&rho.dim()==2&&rho.size(1)==3,"Expected CUDA RGB rows");
    c10::cuda::CUDAGuard guard(rho.device());int capacity=rho.size(0),n=rows.numel();
    for(auto t:{rho,rgb,q,iw,qhat,grad})TORCH_CHECK(t.is_cuda()&&t.device()==rho.device()&&t.is_contiguous()&&t.scalar_type()==torch::kFloat32,"Expected contiguous float32 buffers on the same GPU");
    TORCH_CHECK(rgb.sizes()==rho.sizes()&&grad.sizes()==rho.sizes()&&q.numel()==capacity&&iw.numel()==capacity&&qhat.numel()==capacity,"Invalid buffer shapes");
    TORCH_CHECK(rows.is_cuda()&&rows.device()==rho.device()&&rows.is_contiguous()&&rows.dim()==1&&rows.scalar_type()==torch::kInt32,"Expected int32 sampled rows");
    TORCH_CHECK(tag.is_cuda()&&tag.device()==rho.device()&&tag.is_contiguous()&&tag.scalar_type()==torch::kInt8&&tag.numel()==capacity,"Expected int8 replacement tags");
    TORCH_CHECK(eps>0&&coefficient>=0&&white>0&&white<=1&&black>0&&black<=1,"Invalid objective parameters");
    auto stats=torch::zeros({2},rho.options());auto stream=at::cuda::getCurrentCUDAStream();
    if(n) {
        reduce_loss<<<(n+threads-1)/threads,threads,0,stream>>>(n,capacity,rows.data_ptr<int32_t>(),rho.data_ptr<float>(),rgb.data_ptr<float>(),q.data_ptr<float>(),iw.data_ptr<float>(),qhat.data_ptr<float>(),tag.data_ptr<int8_t>(),white,black,eps,stats.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        backward<<<(n+threads-1)/threads,threads,0,stream>>>(n,capacity,rows.data_ptr<int32_t>(),rho.data_ptr<float>(),rgb.data_ptr<float>(),q.data_ptr<float>(),iw.data_ptr<float>(),qhat.data_ptr<float>(),tag.data_ptr<int8_t>(),white,black,eps,coefficient,stats.data_ptr<float>(),grad.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return stats;
}
void register_chroma_buffer(pybind11::module_& m) { m.def("chroma_buffer_backward", &run); }
