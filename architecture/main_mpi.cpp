//this file is just a wrapper for main_logic when MPI is being used
//main_no_mpi.cpp is the equivalent but for when MPI is not being used

#include <mpi.h>
#include "main_logic.h"
#include "mpi_globals.h"
#include "matrix_utilities.h"

namespace Project_MPI { //temporary initialization, we set the actual values in main and then these are never altered
    int rank = 0;
    int num_procs = 0;
}

/**
 * MPI worker nodes will use MPI_Recv to wait until ROOT sends a message.
 * The message will tell them to execute a matrix function, or to end the program
 */
void await_summons() {
    //initialize local Matrices with adequate size for all operations
    Matrix dummy_a(CONTEXT_WINDOW, TOKEN_COUNT); //the largest matrix is the output of the LM head
    Matrix dummy_b(CONTEXT_WINDOW, TOKEN_COUNT); 
    Matrix dummy_c(CONTEXT_WINDOW, TOKEN_COUNT);

    float stddev_buffer[CONTEXT_WINDOW];

    //loop recieving commands from ROOT until it says the program is done
    mpi_instruction_type next_instruction = mpi_instruction_type::invalid_instruction;

    while(next_instruction != mpi_instruction_type::terminate_program) {
        MPI_Bcast(&next_instruction, 1, MPI_INT, ROOT, Project_MPI::world); //block until ROOT broadcasts the next instruction

        //this should be a switch but switch statements are ugly and use like twice as many lines for the same code
        if(next_instruction == mpi_instruction_type::multiply) mpi_work_funcs::mat_mul(&dummy_a, &dummy_b, &dummy_c, false, false);
        else if(next_instruction == mpi_instruction_type::element_mult) mpi_work_funcs::element_mult(&dummy_a, &dummy_b, &dummy_c, false);
        else if(next_instruction == mpi_instruction_type::element_add) mpi_work_funcs::element_add(&dummy_a, &dummy_b, &dummy_c, false);
        else if(next_instruction != mpi_instruction_type::terminate_program) {
            printf("Error: invalid instruction recieved.\n");
            exit(1);
        }
        //else the instruction is terminate_program so the loop will break
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    MPI_Comm_size(Project_MPI::world, &Project_MPI::num_procs);
    MPI_Comm_rank(Project_MPI::world, &Project_MPI::rank);

    if(Project_MPI::rank == ROOT) {
        main_logic(argc, argv); //run the logic, summoning the workers as needed
        //program is done, tell the workers they can stop
        mpi_instruction_type kill_msg = mpi_instruction_type::terminate_program;
        MPI_Bcast(&kill_msg, 1, MPI_INT, ROOT, Project_MPI::world);
    }
    else await_summons(); //wait until ROOT needs a parallelizable operation performed

    MPI_Finalize();
    return 0;
}