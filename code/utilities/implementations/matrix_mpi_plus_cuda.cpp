//distribute with mpi and call the cuda code defined in matrix_cuda.cu
#include "mpi_globals.h"
#include "matrix_utilities.h"

extern "C" {
    void cuda_launch_mat_mul(Matrix *A, Matrix *B, Matrix *C, bool transpose_a, bool transpose_b, int row_offset, int rows_to_do);
    void cuda_launch_elm_mul(Matrix *A, Matrix *B, Matrix *C, bool use_a_as_output);
    void cuda_launch_elm_add(Matrix *A, Matrix *B, Matrix *C, bool use_a_as_output);
}

void mpi_work_funcs::mat_mul(Matrix *A, Matrix *B, Matrix *C, bool transpose_a, bool transpose_b) {
    //broadcast everything needed to the workers
    MPI_Bcast(&C->rows, 1, MPI_INT, ROOT, Project_MPI::world);
    MPI_Bcast(&C->cols, 1, MPI_INT, ROOT, Project_MPI::world);
    MPI_Bcast(&B->rows, 1, MPI_INT, ROOT, Project_MPI::world);
    MPI_Bcast(&B->cols, 1, MPI_INT, ROOT, Project_MPI::world);
    MPI_Bcast(&A->rows, 1, MPI_INT, ROOT, Project_MPI::world);
    MPI_Bcast(&A->cols, 1, MPI_INT, ROOT, Project_MPI::world);
    MPI_Bcast(B->data, B->rows * B->cols, MPI_FLOAT, ROOT, Project_MPI::world);
    MPI_Bcast(A->data, A->rows * A->cols, MPI_FLOAT, ROOT, Project_MPI::world);
    MPI_Bcast(&transpose_a, 1, MPI_CXX_BOOL, ROOT, Project_MPI::world);
    MPI_Bcast(&transpose_b, 1, MPI_CXX_BOOL, ROOT, Project_MPI::world);

    int my_rows = C->rows / Project_MPI::num_procs;
    //remainder rows will be handled by ROOT. Not ideal but num_procs should evenly divide the rows of all matrices most of the time anyway. 
    int remainder_rows = C->rows % Project_MPI::num_procs;
    int my_work = my_rows * C->cols;
    
    cuda_launch_mat_mul(A, B, C, transpose_a, transpose_b, my_rows * Project_MPI::rank, my_rows);

    if(Project_MPI::rank == ROOT) {
        MPI_Gather(MPI_IN_PLACE, my_work, MPI_FLOAT, C->data, my_work, MPI_FLOAT, ROOT, Project_MPI::world);
    }
    else {
        MPI_Gather(C->data, my_work, MPI_FLOAT, C->data, my_work, MPI_FLOAT, ROOT, Project_MPI::world);
    }

    if(Project_MPI::rank == ROOT && remainder_rows > 0) { //calculate the remainder rows
        int start_row = my_rows * Project_MPI::num_procs;
        
        //pretend C's data starts at start_row
        float *original_pointer = C->data;
        C->data = C->data + (start_row * C->cols);

        cuda_launch_mat_mul(A, B, C, transpose_a, transpose_b, start_row, remainder_rows);

        C->data = original_pointer; //restore the rest of C
    }
}


void mpi_work_funcs::element_mult(Matrix *A, Matrix *B, Matrix *C, bool use_a_for_output) {
    MPI_Bcast(&use_a_for_output, 1, MPI_CXX_BOOL, ROOT, Project_MPI::world);
    MPI_Bcast(&A->rows, 1, MPI_INT, ROOT, Project_MPI::world);
    MPI_Bcast(&A->cols, 1, MPI_INT, ROOT, Project_MPI::world);
    Matrix *output = (use_a_for_output)? A : C;

    int my_work = A->rows * A->cols / Project_MPI::num_procs;

    if(Project_MPI::rank == ROOT) {
        MPI_Scatter(A->data, my_work, MPI_FLOAT, MPI_IN_PLACE, my_work, MPI_FLOAT, ROOT, Project_MPI::world);
        MPI_Scatter(B->data, my_work, MPI_FLOAT, MPI_IN_PLACE, my_work, MPI_FLOAT, ROOT, Project_MPI::world);
    }
    else {
        MPI_Scatter(A->data, my_work, MPI_FLOAT, A->data, my_work, MPI_FLOAT, ROOT, Project_MPI::world);
        MPI_Scatter(B->data, my_work, MPI_FLOAT, B->data, my_work, MPI_FLOAT, ROOT, Project_MPI::world);
    }

    cuda_launch_elm_mul(A, B, C, use_a_for_output);

    if(Project_MPI::rank == ROOT) {
        MPI_Gather(MPI_IN_PLACE, my_work, MPI_FLOAT, output->data, my_work, MPI_FLOAT, ROOT, Project_MPI::world);
    }
    else {
        MPI_Gather(output->data, my_work, MPI_FLOAT, output->data, my_work, MPI_FLOAT, ROOT, Project_MPI::world);
    }
}


void mpi_work_funcs::element_add(Matrix *A, Matrix *B, Matrix *C, bool use_a_for_output) {
    MPI_Bcast(&use_a_for_output, 1, MPI_CXX_BOOL, ROOT, Project_MPI::world);
    MPI_Bcast(&A->rows, 1, MPI_INT, ROOT, Project_MPI::world);
    MPI_Bcast(&A->cols, 1, MPI_INT, ROOT, Project_MPI::world);
    Matrix *output = (use_a_for_output)? A : C;

    int my_work = A->rows * A->cols / Project_MPI::num_procs;

    if(Project_MPI::rank == ROOT) {
        MPI_Scatter(A->data, my_work, MPI_FLOAT, MPI_IN_PLACE, my_work, MPI_FLOAT, ROOT, Project_MPI::world);
        MPI_Scatter(B->data, my_work, MPI_FLOAT, MPI_IN_PLACE, my_work, MPI_FLOAT, ROOT, Project_MPI::world);
    }
    else {
        MPI_Scatter(A->data, my_work, MPI_FLOAT, A->data, my_work, MPI_FLOAT, ROOT, Project_MPI::world);
        MPI_Scatter(B->data, my_work, MPI_FLOAT, B->data, my_work, MPI_FLOAT, ROOT, Project_MPI::world);
    }

    cuda_launch_elm_add(A, B, C, use_a_for_output);

    if(Project_MPI::rank == ROOT) {
        MPI_Gather(MPI_IN_PLACE, my_work, MPI_FLOAT, output->data, my_work, MPI_FLOAT, ROOT, Project_MPI::world);
    }
    else {
        MPI_Gather(output->data, my_work, MPI_FLOAT, output->data, my_work, MPI_FLOAT, ROOT, Project_MPI::world);
    }
}
/**
 * Standard matrix multiplication. If transpose_a is true then it must treat A as transposed, same with b
 */
void Matrix::multiply(Matrix *A, Matrix *B, Matrix *C, bool transpose_a, bool transpose_b) {
    mpi_instruction_type instruction = mpi_instruction_type::multiply;

    MPI_Bcast(&instruction, 1, MPI_INT, ROOT, Project_MPI::world);

    mpi_work_funcs::mat_mul(A, B, C, transpose_a, transpose_b);
}

/**
 * Multiplies each of the elements from A and B, placing the result into either C or A based on the bool.
 * Must use the rows/columns for the output matrix, so its ok if shape(A) != shape(B),
 * but A.rows and B.rows must both be greater than or equal to the output rows, same for cols
 */
void Matrix::element_mult(Matrix *A, Matrix *B, Matrix *C, bool use_a_for_output) {
    mpi_instruction_type instruction = mpi_instruction_type::element_mult;

    MPI_Bcast(&instruction, 1, MPI_INT, ROOT, Project_MPI::world);

    mpi_work_funcs::element_mult(A, B, C, use_a_for_output);
}

/**
 * Adds each of the elements from A and B, placing the result into either C or A based on the bool.
 * Must use the rows/columns for the output matrix, so its ok if shape(A) != shape(B),
 * but A.rows and B.rows must both be greater than or equal to the output rows, same for cols
 */
void Matrix::element_add(Matrix *A, Matrix *B, Matrix *C, bool use_a_for_output) {
    mpi_instruction_type instruction = mpi_instruction_type::element_add;

    MPI_Bcast(&instruction, 1, MPI_INT, ROOT, Project_MPI::world);

    mpi_work_funcs::element_add(A, B, C, use_a_for_output);
}
