//defines globals that hold my_rank, num_procs, etc. which need to be global since 
//the Matrix utility function signatures don't take MPI arguments

#include <mpi.h>
#include "matrix_utilities.h"

#ifndef MPI_GLOBALS_H
#define MPI_GLOBALS_H

#define ROOT 0

namespace Project_MPI {
    extern int rank;
    extern int num_procs;
    const MPI_Comm world = MPI_COMM_WORLD;
}

//enum used to broadcast the operation to execute from ROOT to the workers
enum mpi_instruction_type: int {
    invalid_instruction,
    terminate_program,
    multiply,
    element_mult,
    element_add,
};

//signatures for the mpi functions
//the parameters passed to these are just buffers, ROOT will broadcast the necessary values
namespace mpi_work_funcs {
    void mat_mul(Matrix *A, Matrix *B, Matrix *C, bool transpose_a, bool transpose_b);
    void element_mult(Matrix *A, Matrix *B, Matrix *C, bool use_a_for_output);
    void element_add(Matrix *A, Matrix *B, Matrix *C, bool use_a_for_output);
}


#endif