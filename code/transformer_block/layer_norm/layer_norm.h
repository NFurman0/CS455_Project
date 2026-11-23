#include <optional>
#include <cmath>
#include "matrix_utilities.h"
#include "architecture_globals.h"

#ifndef LAYER_NORM_H
#define LAYER_NORM_H


class Layer_Norm {
    private:
        //standard deviations if in training mode
        float std_devs[CONTEXT_WINDOW];

        //intermediate calculations during backprop
        std::optional<Matrix> row_mean1; //raw row_mean of error_before
        std::optional<Matrix> row_mean2; //row_mean of error_before .* output

        void init_training() {
            this->row_mean1.emplace(CONTEXT_WINDOW, ARCHITECTURE_D);
            this->row_mean2.emplace(CONTEXT_WINDOW, ARCHITECTURE_D);
        }
    public:
        Matrix *output;

        Layer_Norm(bool training) {
            if(training) init_training();
        }

        void apply(Matrix *X) {
            Matrix::row_wise_normalize(X, this->std_devs);
            this->output = X; //the only layer that modifies input within the transformer is layer_norm, so caching this is safe
        }

        void backprop(Matrix *error_vector_before, Matrix *error_vector_after) {
            this->row_mean1.value().rows = this->output->rows; //downgrade row count from CONTEXT_WINDOW to num_input_tokens
            this->row_mean2.value().rows = this->output->rows;
            Matrix::clone_into_b(error_vector_before, &this->row_mean1.value());
            Matrix::clone_into_b(error_vector_before, &this->row_mean2.value());
            Matrix::clone_into_b(error_vector_before, error_vector_after);

            //calculate the first intermediary matrix
            Matrix::overwrite_with_negative_row_wise_mean(&this->row_mean1.value());

            //calculate the second intermediary matrix
            Matrix::element_mult(&this->row_mean2.value(), this->output, nullptr, true);
            Matrix::overwrite_with_negative_row_wise_mean(&this->row_mean2.value());
            Matrix::element_mult(&this->row_mean2.value(), this->output, nullptr, true);
            
            //add into error_vec_after
            Matrix::element_add(error_vector_after, &this->row_mean1.value(), nullptr, true);
            Matrix::element_add(error_vector_after, &this->row_mean2.value(), nullptr, true);

            for(int i = 0; i < this->output->rows; i++) this->std_devs[i] = 1 / this->std_devs[i];
            Matrix::row_wise_scale(error_vector_after, this->std_devs);
        }

};


#endif