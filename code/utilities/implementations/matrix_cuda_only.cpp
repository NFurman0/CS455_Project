//define the functions from matrix_utilities.h so that they don't use MPI but do use the functions defined by matrix_cuda.h
//this is basically just a wrapper for the functions from matrix_cuda.h so those functions can stay mpi-agnostic
#include "matrix_utilities.h"

extern "C" {
    void cuda_launch_mat_mul(Matrix *A, Matrix *B, Matrix *C, bool transpose_a, bool transpose_b, int row_offset, int rows_to_do);
}

/**
 * Standard matrix multiplication. If transpose_a is true then it must treat A as transposed, same with b
 */
void Matrix::multiply(Matrix *A, Matrix *B, Matrix *C, bool transpose_a, bool transpose_b) {
    cuda_launch_mat_mul(A, B, C, transpose_a, transpose_b, 0, C->rows);
}