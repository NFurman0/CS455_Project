//define the functions from matrix_utilities.h so that they don't use MPI but do use the functions defined by matrix_cuda.h
//this is basically just a wrapper for the functions from matrix_cuda.h so those functions can stay mpi-agnostic
#include "matrix_utilities.h"

extern "C" {
    void cuda_launch_mat_mul(Matrix *A, Matrix *B, Matrix *C, bool transpose_a, bool transpose_b, int row_offset, int rows_to_do);
    void cuda_launch_elm_mul(Matrix *A, Matrix *B, Matrix *C, bool use_a_as_output);
    void cuda_launch_elm_add(Matrix *A, Matrix *B, Matrix *C, bool use_a_as_output);
}

/**
 * Standard matrix multiplication. If transpose_a is true then it must treat A as transposed, same with b
 */
void Matrix::multiply(Matrix *A, Matrix *B, Matrix *C, bool transpose_a, bool transpose_b) {
    cuda_launch_mat_mul(A, B, C, transpose_a, transpose_b, 0, C->rows);
}

/**
 * Multiplies each of the elements from A and B, placing the result into either C or A based on the bool.
 * Must use the rows/columns for the output matrix, so its ok if shape(A) != shape(B),
 * but A.rows and B.rows must both be greater than or equal to the output rows, same for cols
 */
void Matrix::element_mult(Matrix *A, Matrix *B, Matrix *C, bool use_a_for_output) {
    cuda_launch_elm_mul(A, B, C, use_a_for_output);
}

/**
 * Adds each of the elements from A and B, placing the result into either C or A based on the bool.
 * Must use the rows/columns for the output matrix, so its ok if shape(A) != shape(B),
 * but A.rows and B.rows must both be greater than or equal to the output rows, same for cols
 */
void Matrix::element_add(Matrix *A, Matrix *B, Matrix *C, bool use_a_for_output) {
    cuda_launch_elm_add(A, B, C, use_a_for_output);
}