#include <cuda_runtime.h>
#include <float.h>
__global__ void sum_kernel(const float* input, float* result, int N) {
    // Write code here
    int idx = threadIdx.x;
    int tIdx = idx + blockIdx.x * blockDim.x;

    __shared__ float sData[256];
    
    if(tIdx < N){
        sData[idx] = input[tIdx];    
    }else{
        sData[idx] = 0.0f;
    }

    __syncthreads();

    for(int stride = blockDim.x/2 ; stride > 0 ; stride >>= 1){
        if(idx < stride){
            sData[idx] += sData[idx + stride];
            // atomicAdd(sum, sData[idx + stride]); //Using atomic add was wrong
            // Also, you get a hint of not using it by thinking that if per block atomic operations raise to 256 
            // threads, then we have highhh contention
        }
         __syncthreads();
    }
   

    if(idx == 0){
        atomicAdd(result, sData[0]);
    }
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaMemset(result, 0, sizeof(float));
    sum_kernel<<<blocks, threads>>>(input, result, N);
    cudaDeviceSynchronize();
}
