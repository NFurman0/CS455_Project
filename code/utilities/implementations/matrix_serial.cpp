//defines the matrix functions using neither MPI nor cuda.
#include "matrix_utilities.h"

/**
 * Standard matrix multiplication. If transpose_a is true then it must treat A as transposed, same with b
 */
void Matrix::multiply(Matrix *A, Matrix *B, Matrix *C, bool transpose_a, bool transpose_b) {
    int a_rows = (transpose_a)? A->cols : A->rows;
    int a_cols = (transpose_a)? A->rows : A->cols;
    int b_rows = (transpose_b)? B->cols : B->rows;
    int b_cols = (transpose_b)? B->rows : B->cols;

    if(a_rows != C->rows || b_cols != C->cols || a_cols != b_rows) {
        printf("Error: mismatched matrix shapes when multiplying: A[%d][%d], B[%d][%d], C[%d][%d], a^T=%d, b^T=%d\n", 
            A->rows, A->cols, B->rows, B->cols, C->rows, C->cols, transpose_a, transpose_b
        );
        exit(1);
    }

    for(int i = 0; i < C->rows; i++) {
        for(int j = 0; j < C->cols; j++) {
            int c_index = i * C->cols + j;
            C->data[c_index] = 0;
            for(int k = 0; k < a_cols; k++) {
                int a_index = (transpose_a)? (k * A->cols + i) : (i * A->cols + k);
                int b_index = (transpose_b)? (j * B->cols + k) : (k * B->cols + j);
                C->data[c_index] += A->data[a_index] * B->data[b_index];
            }
        }
    }
}

/**
 * Multiplies each of the elements from A and B, placing the result into either C or A based on the bool.
 * Must use the rows/columns for the output matrix, so its ok if shape(A) != shape(B),
 * but A.rows and B.rows must both be greater than or equal to the output rows, same for cols
 */
void Matrix::element_mult(Matrix *A, Matrix *B, Matrix *C, bool use_a_for_output) {
    if(A->rows != B->rows || A->cols != B->cols || (!use_a_for_output && (C->rows != A->rows || C->cols != A->cols))) {
        printf("Error: mismatched matrix shapes for element-mult: A[%d][%d], B[%d][%d], C[%d][%d], using C: %d\n", 
            A->rows, A->cols, B->rows, B->cols, (use_a_for_output)? 0 : C->rows, (use_a_for_output)? 0 : C->cols, !use_a_for_output
        );
        exit(1);
    }

    Matrix *output = (use_a_for_output)? A : C;

    for(int i = 0; i < output->rows * output->cols; i++) {
        output->data[i] = A->data[i] * B->data[i];
    }
}

/**
 * Adds each of the elements from A and B, placing the result into either C or A based on the bool.
 * Must use the rows/columns for the output matrix, so its ok if shape(A) != shape(B),
 * but A.rows and B.rows must both be greater than or equal to the output rows, same for cols
 */
void Matrix::element_add(Matrix *A, Matrix *B, Matrix *C, bool use_a_for_output) {
    if(A->rows != B->rows || A->cols != B->cols || (!use_a_for_output && (C->rows != A->rows || C->cols != A->cols))) {
        printf("Error: mismatched matrix shapes for element-add: A[%d][%d], B[%d][%d], C[%d][%d], using C: %d\n", 
            A->rows, A->cols, B->rows, B->cols, (use_a_for_output)? 0 : C->rows, (use_a_for_output)? 0 : C->cols, !use_a_for_output
        );
        exit(1);
    }

    Matrix *output = (use_a_for_output)? A : C;

    for(int i = 0; i < output->rows * output->cols; i++) {
        output->data[i] = A->data[i] + B->data[i];
    }
}