//this file is just a wrapper for main_logic when MPI is not being used
//main_mpi.cpp is the equivalent but for when MPI is being used
//this file is necessary despite being a pure wrapper since if main_logic.h defines a main function then main_mpi.cpp couldn't work

#include "main_logic.h"

int main(int argc, char **argv) {
    main_logic(argc, argv);
}