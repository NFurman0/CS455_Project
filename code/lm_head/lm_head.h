#include <optional>
#include "matrix_utilities.h"
#include "architecture_globals.h"
#include "embedding_matrix.h"

#ifndef LM_HEAD_H
#define LM_HEAD_H

class LM_Head {
    private:
        Matrix *matrix;
        Matrix *prev_input;
        std::optional<Matrix> gradient;

        void init_training() {
            gradient.emplace(TOKEN_COUNT, ARCHITECTURE_D);
        }
    public:
        Matrix output;

        LM_Head(bool training, EmbeddingMatrix *tied_mat): output(CONTEXT_WINDOW, TOKEN_COUNT) {
            if(training) {
                init_training();
                this->matrix = tied_mat->tie_weights(&this->gradient.value());
            }
            else this->matrix = tied_mat->tie_weights(nullptr);
        }

        void apply(Matrix *X) {
            this->output.rows = X->rows;
            Matrix::multiply(X, this->matrix, &this->output, false, true); //transposed because our matrix is just the embed matrix transposed
            this->prev_input = X;
        }

        void backprop(Matrix *error_vector_before, Matrix *error_vector_after) {
            //the proper formula for dLM_head is this->prev_input transposed times error_vector_before,
            //however since this is tied to the embedding matrix we really want dLM_head transposed
            //so we use (A*B)^T = B^T * A^T -> (A^T * B)^T = B^T * A
            Matrix::multiply(error_vector_before, this->prev_input, &this->gradient.value(), true, false);
            Matrix::multiply(error_vector_before, this->matrix, error_vector_after, false, false);
            //no gradient descent is applied here, the gradient gets used when calculating final gradients for the embed matrix
        }

};


#endif