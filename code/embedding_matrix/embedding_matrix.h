#include <optional>
#include "architecture_globals.h"
#include "matrix_utilities.h"
#include "tokenizer.h"

#ifndef EMBEDDING_MATRIX_H
#define EMBEDDING_MATRIX_H

class EmbeddingMatrix {
    private:
        Matrix matrix;

        std::optional<Matrix> gradient;
        Matrix *tied_gradient;

        TokenVector *prev_input;
    public:
        Matrix output;

        EmbeddingMatrix(bool training): matrix(TOKEN_COUNT, ARCHITECTURE_D), output(CONTEXT_WINDOW, ARCHITECTURE_D) {
            if(training) {
                gradient.emplace(TOKEN_COUNT, ARCHITECTURE_D);
            }

            Matrix::initialize_with_normal_dist(&this->matrix, 0, 0.02);
        }

        EmbeddingMatrix(bool training, std::string folderpath): matrix(TOKEN_COUNT, ARCHITECTURE_D), output(CONTEXT_WINDOW, ARCHITECTURE_D) {
            if(training) {
                gradient.emplace(TOKEN_COUNT, ARCHITECTURE_D);
            }
            Matrix::deserialize_matrix(&this->matrix, folderpath + "/embedding_matrix.bin");
        }

        void serialize(std::string folderpath) {
            Matrix::serialize_matrix(&this->matrix, folderpath + "/embedding_matrix.bin");
        }

        void apply(TokenVector *t) {
            this->output.rows = t->length(); //set rows to the size of this input (this is fine since it has CONTEXT_WINDOW capacity which is bigger)

            for(int i = 0; i < this->output.rows; i++) {
                u_int16_t token = t->get(i);

                for(int j = 0; j < this->output.cols; j++) {
                    this->output.data[i * this->output.cols + j] = this->matrix.data[token * this->matrix.cols + j];
                }
            }

            this->prev_input = t;
        }

        void backprop(Matrix *error_vector) {
            Matrix::construct_embed_gradient(this->prev_input, error_vector, &this->gradient.value());
            Matrix::element_add(&this->gradient.value(), this->tied_gradient, nullptr, true);
            Matrix::stochastic_gradient_descent(&this->matrix, &this->gradient.value(), LEARN_RATE);
        }

        Matrix* tie_weights(Matrix *gradient) {
            this->tied_gradient = gradient;
            return &this->matrix;
        }
};


#endif