//distribute with mpi and call the cuda code defined in matrix_cuda.cu
#include "mpi_globals.h"
#include "matrix_utilities.h"

extern "C" {
    void cuda_launch_mat_mul(Matrix *A, Matrix *B, Matrix *C, bool transpose_a, bool transpose_b, int row_offset, int rows_to_do);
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
        int original_rows = C->rows;

        C->data = C->data + (start_row * C->cols);
        C->rows = remainder_rows;

        cuda_launch_mat_mul(A, B, C, transpose_a, transpose_b, start_row, remainder_rows);

        C->data = original_pointer; //restore the rest of C
        C->rows = original_rows;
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
