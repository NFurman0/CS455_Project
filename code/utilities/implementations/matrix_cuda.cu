//define kernel functions and extern "C" functions that call them (whose signatures should go in matrix_cuda.h)
//the functions exposed should work regardless of if MPI is being used
#include "matrix_utilities.h"

//macro to check that an operation succeeds, aborting on failures
#define checkCudaErrors(expression) do {cudaError_t error = expression; if(error != cudaSuccess) {printf("Cuda Error: %s\n", cudaGetErrorString(error)); exit(1);}} while(0);

extern "C" {
    void cuda_launch_mat_mul(Matrix *A, Matrix *B, Matrix *C, bool transpose_a, bool transpose_b, int row_offset, int rows_to_do);
}

__global__ void mat_mul(float *A, float *B, float *C, 
    int a_rows, int a_cols, int b_cols, int c_rows, int c_cols, 
    bool transpose_a, bool transpose_b, int row_offset
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int real_c_row = x + row_offset;
    int inner_dim = (transpose_a)? a_rows : a_cols;

    if(x < c_rows && y < c_cols) {
        int c_index = x * c_cols + y;
        C[c_index] = 0;
        for(int k = 0; k < inner_dim; k++) {
            int a_index = (transpose_a)? (k * a_cols + real_c_row) : (real_c_row * a_cols + k);
            int b_index = (transpose_b)? (y * b_cols + k) : (k * b_cols + y);
            C[c_index] += A[a_index] * B[b_index];
        }
    }
}


void cuda_launch_mat_mul(Matrix *A, Matrix *B, Matrix *C, bool transpose_a, bool transpose_b, int row_offset, int rows_to_do) {
    dim3 blockdims(4, 8);
    int block_rows = (rows_to_do + blockdims.x - 1) / blockdims.x;
    int block_cols = (C->cols + blockdims.y - 1) / blockdims.y;
    dim3 griddims(block_rows, block_cols);

    int a_size_bytes = A->rows * A->cols * sizeof(float);
    int b_size_bytes = B->rows * B->cols * sizeof(float);
    int c_size_bytes = C->rows * C->cols * sizeof(float);
    float *device_A, *device_B, *device_C;

    checkCudaErrors(cudaMalloc(&device_A, a_size_bytes));
    checkCudaErrors(cudaMalloc(&device_B, b_size_bytes));
    checkCudaErrors(cudaMalloc(&device_C, c_size_bytes));

    checkCudaErrors(cudaMemcpy(device_A, A->data, a_size_bytes, cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(device_B, B->data, b_size_bytes, cudaMemcpyHostToDevice));

    mat_mul<<<griddims, blockdims>>>(device_A, device_B, device_C, 
        A->rows, A->cols, B->cols, C->rows, C->cols, 
        transpose_a, transpose_b, row_offset
    );
    checkCudaErrors(cudaGetLastError());

    checkCudaErrors(cudaMemcpy(C->data, device_C, c_size_bytes, cudaMemcpyDeviceToHost));

    checkCudaErrors(cudaFree(device_A));
    checkCudaErrors(cudaFree(device_B));
    checkCudaErrors(cudaFree(device_C));
}
