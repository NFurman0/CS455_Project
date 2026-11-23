#include "architecture_globals.h"
#include "matrix_utilities.h"

#ifndef POSITIONAL_MATRIX_H
#define POSITIONAL_MATRIX_H

class PositionalMatrix {
    private:
        Matrix matrix;
    public:
        Matrix output;

        PositionalMatrix(): matrix(CONTEXT_WINDOW, ARCHITECTURE_D), output(CONTEXT_WINDOW, ARCHITECTURE_D) {
            Matrix::initialize_with_normal_dist(&this->matrix, 0, 0.02);
        }

        PositionalMatrix(std::string folderpath): matrix(CONTEXT_WINDOW, ARCHITECTURE_D), output(CONTEXT_WINDOW, ARCHITECTURE_D) {
            Matrix::deserialize_matrix(&this->matrix, folderpath + "/positional_matrix.bin");
        }

        void serialize(std::string folderpath) {
            Matrix::serialize_matrix(&this->matrix, folderpath + "/positional_matrix.bin");
        }

        void apply(Matrix *X) {
            this->output.rows = X->rows; //truncate rows to match X
            this->matrix.rows = X->rows; //pretend to only have X rows for matrix addition
            Matrix::element_add(X, &this->matrix, &this->output, false);
        }

        //No calculate gradient function. Gradient is the error_vector (only affects the positions used).
        void backprop(Matrix *error_vector) {
            //this->matrix.rows is still set to the number of input tokens, which is what we want
            Matrix::stochastic_gradient_descent(&this->matrix, error_vector, LEARN_RATE);
            //needs to be restored in case we then serialize the matrix
            this->matrix.rows = CONTEXT_WINDOW;
        }
};


#endif