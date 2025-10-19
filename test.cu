#include <cuda_runtime.h>
#include <iostream>

__global__ void testKernel() {
    printf("CUDA kernel running!\n");
}

int main() {
    testKernel<<<1, 1>>>();
    cudaDeviceSynchronize();
    std::cout << "Done.\n";
    return 0;
}
