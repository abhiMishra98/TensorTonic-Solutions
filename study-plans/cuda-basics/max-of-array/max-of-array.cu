#include <cuda_runtime.h>
#include <float.h>

__device__ float myAtomicCAS(float *result, float val)
{
    int *addr = (int *)result;
    int old = *addr;
    int assumed;

    do{
       assumed = old;
       float old_float = __int_as_float(assumed);
            if (old_float >= val)
            break;
       old = atomicCAS(addr,assumed, __float_as_int(val));
    }while(old != assumed);

    return __int_as_float(old);
}

__global__ void max_kernel(const float* input, float* result, int N) {
    // Write code here
    int idx = threadIdx.x;
    int tIdx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__  float sInput[256];
    if(tIdx < N){
        sInput[idx] = input[tIdx];
    }else{
        sInput[idx] = -FLT_MAX;
    }

    for(int stride = blockDim.x/2 ; stride > 0 ; stride >>= 1){
        if(idx < stride){
          if(sInput[stride + idx] > sInput[idx]){
                sInput[idx] = sInput[idx + stride];
            }
        }
     __syncthreads();
    }

    if(idx == 0){
        myAtomicCAS(result, sInput[0]);
    }
}



extern "C" void solve(const float* input, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    float neg_inf = -FLT_MAX;
    cudaMemcpy(result, &neg_inf, sizeof(float), cudaMemcpyHostToDevice);
    max_kernel<<<blocks, threads>>>(input, result, N);
    cudaDeviceSynchronize();
}
