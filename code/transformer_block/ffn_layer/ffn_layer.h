#include <optional>
#include <array>
#include <cmath>
#include "matrix_utilities.h"
#include "architecture_globals.h"

#ifndef FFN_LAYER_H
#define FFN_LAYER_H


class FFN_Layer {
    private:
        //trainable weights
        Matrix w_gate;
        Matrix w_down;

        //temporary results during forward pass
        Matrix G;
        Matrix R;

        Matrix *prev_input; //cached X value for use in backprop

        //gradients if in training mode
        std::optional<Matrix> dw_gate;
        std::optional<Matrix> dw_down;
        std::optional<Matrix> intermediate_error;

        void init_training() {
            this->dw_gate.emplace(ARCHITECTURE_D, GREATER_ARCHITECTURE_D);
            this->dw_down.emplace(GREATER_ARCHITECTURE_D, ARCHITECTURE_D);
            this->intermediate_error.emplace(CONTEXT_WINDOW, GREATER_ARCHITECTURE_D);
        }
    public:
        Matrix output;

        FFN_Layer(bool training): w_gate(ARCHITECTURE_D, GREATER_ARCHITECTURE_D), w_down(GREATER_ARCHITECTURE_D, ARCHITECTURE_D),
            G(CONTEXT_WINDOW, GREATER_ARCHITECTURE_D), R(CONTEXT_WINDOW, GREATER_ARCHITECTURE_D), output(CONTEXT_WINDOW, ARCHITECTURE_D)
        {
            if(training) this->init_training();

            Matrix::initialize_with_normal_dist(&this->w_gate, 0, 0.02);
            Matrix::initialize_with_normal_dist(&this->w_down, 0, 0.02 / sqrtf32(2 * TRANSFORMER_STACK_SIZE));
        }

        FFN_Layer(bool training, std::string folderpath): w_gate(ARCHITECTURE_D, GREATER_ARCHITECTURE_D), w_down(GREATER_ARCHITECTURE_D, ARCHITECTURE_D),
            G(CONTEXT_WINDOW, GREATER_ARCHITECTURE_D), R(CONTEXT_WINDOW, GREATER_ARCHITECTURE_D), output(CONTEXT_WINDOW, ARCHITECTURE_D)
        {
            if(training) this->init_training();

            Matrix::deserialize_matrix(&this->w_gate, folderpath + "/ffn_gate.bin");
            Matrix::deserialize_matrix(&this->w_down, folderpath + "/ffn_down.bin");
        }

        void serialize(std::string folderpath) {
            Matrix::serialize_matrix(&this->w_gate, folderpath + "/ffn_gate.bin");
            Matrix::serialize_matrix(&this->w_down, folderpath + "/ffn_down.bin");
        }

        void apply(Matrix *X) {
            this->G.rows = X->rows;
            this->R.rows = X->rows;
            this->output.rows = X->rows;
            
            Matrix::multiply(X, &this->w_gate, &this->G, false, false);
            Matrix::relu(&this->G, &this->R);
            Matrix::multiply(&this->R, &this->w_down, &this->output, false, false);

            Matrix::element_add(&this->output, X, nullptr, true); //residual connection

            this->prev_input = X;
        }

        void backprop(Matrix *error_vector_before, Matrix *error_vector_after) {
            this->intermediate_error.value().rows = this->prev_input->rows;

            //calc dW_down
            Matrix::multiply(&this->R, error_vector_before, &this->dw_down.value(), true, false);

            //intermediate error of size #tok by #greater_d
            Matrix::multiply(error_vector_before, &this->w_down, &this->intermediate_error.value(), false, true);

            Matrix::relu_deriv(&this->G, &this->intermediate_error.value()); //apply derivate of relu on the intermediate error

            //calc dW_gate
            Matrix::multiply(this->prev_input, &this->intermediate_error.value(), &this->dw_gate.value(), true, false);

            //Error in calculation
            Matrix::multiply(&this->intermediate_error.value(), &this->w_gate, error_vector_after, false, true);

            Matrix::element_add(error_vector_after, error_vector_before, nullptr, true); //residual connection

            //calculations done, now do gradient descent
            Matrix::stochastic_gradient_descent(&this->w_down, &this->dw_down.value(), LEARN_RATE);
            Matrix::stochastic_gradient_descent(&this->w_gate, &this->dw_gate.value(), LEARN_RATE);
        }

};


#endif