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
