#include <optional>
#include <array>
#include <cmath>
#include "matrix_utilities.h"
#include "architecture_globals.h"

#ifndef MHA_LAYER_H
#define MHA_LAYER_H


class MHA_Layer {
    private:
        //trainable weights
        Matrix *w_queries[ATTENTION_HEADS];
        Matrix *w_keys[ATTENTION_HEADS];
        Matrix *w_values[ATTENTION_HEADS];
        Matrix w_output;

        //temporary results during forward pass
        Matrix *Q[ATTENTION_HEADS];
        Matrix *K[ATTENTION_HEADS];
        Matrix *V[ATTENTION_HEADS];
        Matrix *A[ATTENTION_HEADS]; //gets masked and then softmaxxed, both in-place
        Matrix *H[ATTENTION_HEADS];
        Matrix H_full;

        Matrix *prev_input; //cached X value for use in backprop

        //gradients if in training mode
        std::optional<std::array<Matrix *, ATTENTION_HEADS>> dw_queries;
        std::optional<std::array<Matrix *, ATTENTION_HEADS>> dw_keys;
        std::optional<std::array<Matrix *, ATTENTION_HEADS>> dw_values;

        std::optional<Matrix> dw_output;

        std::optional<Matrix> intermediate_error1;
        std::optional<std::array<Matrix *, ATTENTION_HEADS>> intermediate_error1_slices;

        std::optional<Matrix> intermediate_error2;

        std::optional<std::array<Matrix *, ATTENTION_HEADS>> dQs;
        std::optional<std::array<Matrix *, ATTENTION_HEADS>> dKs;
        std::optional<std::array<Matrix *, ATTENTION_HEADS>> dVs;

        std::optional<Matrix> temp; //used how temp in the diagram is
        std::optional<Matrix> temp2; //not in the diagram, used as an intermediary for the addends dH_i
        std::optional<Matrix> dH_i;

        void init_matrices() {
            for(int i = 0; i < ATTENTION_HEADS; i++) {
                this->w_queries[i] = new Matrix(ARCHITECTURE_D, ATTENTION_D);
                this->w_keys[i] = new Matrix(ARCHITECTURE_D, ATTENTION_D);
                this->w_values[i] = new Matrix(ARCHITECTURE_D, ATTENTION_D);

                this->Q[i] = new Matrix(CONTEXT_WINDOW, ATTENTION_D);
                this->K[i] = new Matrix(CONTEXT_WINDOW, ATTENTION_D);
                this->V[i] = new Matrix(CONTEXT_WINDOW, ATTENTION_D);
                this->A[i] = new Matrix(CONTEXT_WINDOW, CONTEXT_WINDOW);
                this->H[i] = new Matrix(CONTEXT_WINDOW, ATTENTION_D);
            }
        }

        void init_training() {
            this->dw_queries.emplace(std::array<Matrix *, ATTENTION_HEADS>());
            this->dw_keys.emplace(std::array<Matrix *, ATTENTION_HEADS>());
            this->dw_values.emplace(std::array<Matrix *, ATTENTION_HEADS>());

            this->dw_output.emplace(ARCHITECTURE_D, ARCHITECTURE_D);

            this->intermediate_error1.emplace(CONTEXT_WINDOW, ARCHITECTURE_D);
            this->intermediate_error1_slices.emplace(std::array<Matrix *, ATTENTION_HEADS>());
            this->intermediate_error2.emplace(CONTEXT_WINDOW, CONTEXT_WINDOW);

            this->dQs.emplace(std::array<Matrix *, ATTENTION_HEADS>());
            this->dKs.emplace(std::array<Matrix *, ATTENTION_HEADS>());
            this->dVs.emplace(std::array<Matrix *, ATTENTION_HEADS>());

            this->temp.emplace(CONTEXT_WINDOW, CONTEXT_WINDOW);
            this->temp2.emplace(CONTEXT_WINDOW, ARCHITECTURE_D);
            this->dH_i.emplace(CONTEXT_WINDOW, ARCHITECTURE_D);

            for(int i = 0; i < ATTENTION_HEADS; i++) {
                this->dw_queries.value()[i] = new Matrix(ARCHITECTURE_D, ATTENTION_D);
                this->dw_keys.value()[i] = new Matrix(ARCHITECTURE_D, ATTENTION_D);
                this->dw_values.value()[i] = new Matrix(ARCHITECTURE_D, ATTENTION_D);

                this->intermediate_error1_slices.value()[i] = new Matrix(CONTEXT_WINDOW, ATTENTION_D);

                this->dQs.value()[i] = new Matrix(CONTEXT_WINDOW, ATTENTION_D);
                this->dKs.value()[i] = new Matrix(CONTEXT_WINDOW, ATTENTION_D);
                this->dVs.value()[i] = new Matrix(CONTEXT_WINDOW, ATTENTION_D);
            }
        }
    public:
        Matrix output;

        MHA_Layer(bool training): 
            w_output(ARCHITECTURE_D, ARCHITECTURE_D), H_full(CONTEXT_WINDOW, ARCHITECTURE_D), output(CONTEXT_WINDOW, ARCHITECTURE_D)
        {
            init_matrices();
            if(training) this->init_training();

            Matrix::initialize_with_normal_dist(&this->w_output, 0, 0.02 / sqrtf32(2 * TRANSFORMER_STACK_SIZE));
            for(int i = 0; i < ATTENTION_HEADS; i++) {
                Matrix::initialize_with_normal_dist(this->w_queries[i], 0, 0.02);
                Matrix::initialize_with_normal_dist(this->w_keys[i], 0, 0.02);
                Matrix::initialize_with_normal_dist(this->w_values[i], 0, 0.02);
            }
        }

        MHA_Layer(bool training, std::string folderpath): 
            w_output(ARCHITECTURE_D, ARCHITECTURE_D), H_full(CONTEXT_WINDOW, ARCHITECTURE_D), output(CONTEXT_WINDOW, ARCHITECTURE_D)
        {
            init_matrices();
            if(training) this->init_training();

            for(int i = 0; i < ATTENTION_HEADS; i++) {
                Matrix::deserialize_matrix(this->w_queries[i], folderpath + "/mha_queries_" + std::to_string(i) + ".bin");
                Matrix::deserialize_matrix(this->w_keys[i], folderpath + "/mha_keys_" + std::to_string(i) + ".bin");
                Matrix::deserialize_matrix(this->w_values[i], folderpath + "/mha_values_" + std::to_string(i) + ".bin");
            }
            Matrix::deserialize_matrix(&this->w_output, folderpath + "/mha_output.bin");
        }

        ~MHA_Layer() {
            for(int i = 0; i < ATTENTION_HEADS; i++) {
                delete this->w_queries[i];
                delete this->w_keys[i];
                delete this->w_values[i];

                delete this->Q[i];
                delete this->K[i];
                delete this->V[i];
                delete this->A[i];
                delete this->H[i];
            }

            if(this->dw_queries.has_value()) { //training = true
                for(int i = 0; i < ATTENTION_HEADS; i++) {
                    delete this->dw_queries.value()[i];
                    delete this->dw_keys.value()[i];
                    delete this->dw_values.value()[i];

                    delete this->intermediate_error1_slices.value()[i];

                    delete this->dQs.value()[i];
                    delete this->dKs.value()[i];
                    delete this->dVs.value()[i];

                }
            }
        }

        void serialize(std::string folderpath) {
            for(int i = 0; i < ATTENTION_HEADS; i++) {
                Matrix::serialize_matrix(this->w_queries[i], folderpath + "/mha_queries_" + std::to_string(i) + ".bin");
                Matrix::serialize_matrix(this->w_keys[i], folderpath + "/mha_keys_" + std::to_string(i) + ".bin");
                Matrix::serialize_matrix(this->w_values[i], folderpath + "/mha_values_" + std::to_string(i) + ".bin");
            }
            Matrix::serialize_matrix(&this->w_output, folderpath + "/mha_output.bin");
        }

        void apply(Matrix *X) {
            this->H_full.rows = X->rows; //truncate each of our arrays to input size
            this->output.rows = X->rows;

            float a_scale = 1/sqrtf32(ARCHITECTURE_D / ATTENTION_HEADS);
            //This for loop could be done parallely since each head is independent
            //However that requires CUDA streams and I don't want to do that rn
            for(int i = 0; i < ATTENTION_HEADS; i++) {
                this->Q[i]->rows = X->rows; 
                this->K[i]->rows = X->rows;
                this->V[i]->rows = X->rows;
                this->A[i]->rows = X->rows;
                this->A[i]->cols = X->rows;
                this->H[i]->rows = X->rows;

                //calculate Q, K, V
                Matrix::multiply(X, this->w_queries[i], this->Q[i], false, false);
                Matrix::multiply(X, this->w_keys[i], this->K[i], false, false);
                Matrix::multiply(X, this->w_values[i], this->V[i], false, false);

                //Calculate A, S, P
                Matrix::multiply(this->Q[i], this->K[i], this->A[i], false, true);
                Matrix::multiply_scalar(this->A[i], a_scale);
                Matrix::causal_mask(this->A[i]);
                Matrix::row_wise_softmax(this->A[i]);

                //Calculate H_partials
                Matrix::multiply(this->A[i], this->V[i], this->H[i], false, false);
            }
            Matrix::col_concat(&this->H_full, this->H);
            Matrix::multiply(&this->H_full, &this->w_output, &this->output, false, false);
            Matrix::element_add(&this->output, X, nullptr, true); //residual connection

            this->prev_input = X;
        }

        void backprop(Matrix *error_vector_before, Matrix *error_vector_after) {
            float a_scale = 1/sqrtf32(ARCHITECTURE_D / ATTENTION_HEADS);
            this->intermediate_error1.value().rows = this->prev_input->rows;
            this->intermediate_error2.value().rows = this->prev_input->rows;
            this->intermediate_error2.value().cols = this->prev_input->rows;
            this->temp.value().rows = this->prev_input->rows;
            this->temp.value().cols = this->prev_input->rows;
            this->temp2.value().rows = this->prev_input->rows;
            this->dH_i.value().rows = this->prev_input->rows;

            //calculate dW_o
            Matrix::multiply(&this->H_full, error_vector_before, &this->dw_output.value(), true, false);

            //calculate intermediate error 1
            Matrix::multiply(error_vector_before, &this->w_output, &this->intermediate_error1.value(), false, true);

            //split the gradients for independent processing of each head
            Matrix::col_slice(&this->intermediate_error1.value(), this->intermediate_error1_slices.value());
            
            //this loop could also be done in parallel but it would lowkey suck to write that code
            for(int i = 0; i < ATTENTION_HEADS; i++) {
                this->intermediate_error1_slices.value()[i]->rows = this->prev_input->rows;

                this->dQs.value()[i]->rows = this->prev_input->rows;
                this->dKs.value()[i]->rows = this->prev_input->rows;
                this->dVs.value()[i]->rows = this->prev_input->rows;

                //calculate dV[i] and dW_v[i]
                Matrix::multiply(this->A[i], this->intermediate_error1_slices.value()[i], this->dVs.value()[i], true, false);
                Matrix::multiply(this->prev_input, this->dVs.value()[i], this->dw_values.value()[i], true, false);

                //calc intermediate error 2
                Matrix::multiply(this->intermediate_error1_slices.value()[i], this->V[i], &this->intermediate_error2.value(), false, true);

                //calc temp
                Matrix::element_mult(&this->intermediate_error2.value(), this->A[i], &this->temp.value(), false);
                Matrix::overwrite_with_row_wise_sum(&this->temp.value());
                Matrix::multiply_scalar(&this->temp.value(), -1);

                //recalc intermediate error 2
                Matrix::element_add(&this->intermediate_error2.value(), &this->temp.value(), nullptr, true);
                Matrix::element_mult(&this->intermediate_error2.value(), this->A[i], nullptr, true);

                //calc dQ[i] and dW_q[i]
                Matrix::multiply(&this->intermediate_error2.value(), this->K[i], this->dQs.value()[i], false, false);
                Matrix::multiply_scalar(this->dQs.value()[i], a_scale);
                Matrix::multiply(this->prev_input, this->dQs.value()[i], this->dw_queries.value()[i], true, false);

                //calc dK[i] and dW_k[i]
                Matrix::multiply(&this->intermediate_error2.value(), this->Q[i], this->dKs.value()[i], true, false);
                Matrix::multiply_scalar(this->dKs.value()[i], a_scale);
                Matrix::multiply(this->prev_input, this->dKs.value()[i], this->dw_keys.value()[i], true, false);

                //calc the intermediaries and then add them one by one into dH[i]
                Matrix *h_destination = (i == 0)? error_vector_after : &this->dH_i.value(); //since the 0th one should go directly into h_full

                Matrix::multiply(this->dQs.value()[i], this->w_queries[i], h_destination, false, true); //first intermediary goes in directly
                Matrix::multiply(this->dKs.value()[i], this->w_keys[i], &this->temp2.value(), false, true);
                Matrix::element_add(h_destination, &this->temp2.value(), nullptr, true); //add in the second intermediary
                Matrix::multiply(this->dVs.value()[i], this->w_values[i], &this->temp2.value(), false, true);
                Matrix::element_add(h_destination, &this->temp2.value(), nullptr, true); //add in the last intermediary

                //add the current dH into dH_full
                if(i != 0) Matrix::element_add(error_vector_after, h_destination, nullptr, true);

                //all calculations done for this iteration, now perform gradient descent
                Matrix::stochastic_gradient_descent(this->w_queries[i], this->dw_queries.value()[i], LEARN_RATE);
                Matrix::stochastic_gradient_descent(this->w_keys[i], this->dw_keys.value()[i], LEARN_RATE);
                Matrix::stochastic_gradient_descent(this->w_values[i], this->dw_values.value()[i], LEARN_RATE);
            }
            //gradient descent for w_output
            Matrix::stochastic_gradient_descent(&this->w_output, &this->dw_output.value(), LEARN_RATE);

            //residual connection
            Matrix::element_add(error_vector_after, error_vector_before, nullptr, true);
        }

};


#endif