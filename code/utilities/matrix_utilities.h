#include <fstream>
#include <array>
#include <limits>
#include <cstring>
#include <random>
#include "architecture_globals.h"
#include "tokenizer.h"

#ifndef MATRIX_UTILITIES_H
#define MATRIX_UTILITIES_H

class Matrix {
    public:
        int rows, cols;
        float *data;

        Matrix(int rows, int cols) {
            this->rows = rows;
            this->cols = cols;
            this->data = new float[rows * cols]; //this never gets increased so Matrices should be initialized with their maximum possible dimensions.
        }
        ~Matrix() {
            //Matrix::debug(this);
            delete[] this->data;
        }

        static void debug(Matrix *A) {
            printf("Debugging matrix with shape: %d, %d\n", A->rows, A->cols);

            for(int i = 0; i < std::min(A->rows, 10); i++) {
                for(int j = 0; j < A->cols; j++) {
                    printf(" %f ", A->data[i * A->cols + j]);
                }
                printf("\n");
            }
        }

        /**
         * Initializes each element in the matrix to a random number sampled from a normal distribution with the corresponding mean and stddev
         * Uses cuRAND for cuda code and std::normal_distribution with a mersenne twister in the non-cuda versions.
         */
        static void initialize_with_normal_dist(Matrix *A, float mean, float standard_deviation) {
            std::random_device hardware_random;
            std::mt19937 mersenne_twister(hardware_random());
            std::normal_distribution<float> dist(mean, standard_deviation);

            for(int i = 0; i < A->rows * A->cols; i++) {
                A->data[i] = dist(mersenne_twister);
            }
        }

        /**
         * Standard matrix multiplication. If transpose_a is true then it must treat A as transposed, same with b
         */
        static void multiply(Matrix *A, Matrix *B, Matrix *C, bool transpose_a, bool transpose_b);

        /**
         * Multiplies each of the elements from A and B, placing the result into either C or A based on the bool.
         * Must use the rows/columns for the output matrix, so its ok if shape(A) != shape(B),
         * but A.rows and B.rows must both be greater than or equal to the output rows, same for cols
         */
        static void element_mult(Matrix *A, Matrix *B, Matrix *C, bool use_a_for_output) {
            if(A->rows != B->rows || A->cols != B->cols || (!use_a_for_output && (C->rows != A->rows || C->cols != A->cols))) {
                printf("Error: mismatched matrix shapes for element-add: A[%d][%d], B[%d][%d], C[%d][%d], using C: %d\n", 
                    A->rows, A->cols, B->rows, B->cols, (use_a_for_output)? 0 : C->rows, (use_a_for_output)? 0 : C->cols, !use_a_for_output
                );
                exit(1);
            }

            Matrix *output = (use_a_for_output)? A : C;

            for(int i = 0; i < output->rows * output->cols; i++) {
                output->data[i] = A->data[i] * B->data[i];
            }
        }

        /**
         * Adds each of the elements from A and B, placing the result into either C or A based on the bool.
         * Must use the rows/columns for the output matrix, so its ok if shape(A) != shape(B),
         * but A.rows and B.rows must both be greater than or equal to the output rows, same for cols
         */
        static void element_add(Matrix *A, Matrix *B, Matrix *C, bool use_a_for_output) {
            if(A->rows != B->rows || A->cols != B->cols || (!use_a_for_output && (C->rows != A->rows || C->cols != A->cols))) {
                printf("Error: mismatched matrix shapes for element-add: A[%d][%d], B[%d][%d], C[%d][%d], using C: %d\n", 
                    A->rows, A->cols, B->rows, B->cols, (use_a_for_output)? 0 : C->rows, (use_a_for_output)? 0 : C->cols, !use_a_for_output
                );
                exit(1);
            }

            Matrix *output = (use_a_for_output)? A : C;

            for(int i = 0; i < output->rows * output->cols; i++) {
                output->data[i] = A->data[i] + B->data[i];
            }
        }

        /**
         * Multiplies each element in the matrix with the scalar.
         */
        static void multiply_scalar(Matrix *A, float s) {
            for(int i = 0; i < A->rows * A->cols; i++) {
                A->data[i] *= s;
            }
        }

        /**
         * For all elements, replaces them with -inf if the column index is greater than the row index
         */
        static void causal_mask(Matrix *A) {
            for(int i = 0; i < A->rows; i++) {
                for(int j = i + 1; j < A->cols; j++) {
                    A->data[i * A->cols + j] = -1 * std::numeric_limits<float>::infinity();
                }
            }
        }

        /**
         * For each element x in the matrix replaces it with exp(x)
         * Then computes the sum of each row, and divides each element in the row with its row-sum
         */
        static void row_wise_softmax(Matrix *A) {
            for(int i = 0; i < A->rows; i++) {
                float sum = 0;
                int row_idx = i * A->cols;

                for(int j = 0; j < A->cols; j++) { //set each element in the row to exp(itself)
                    float *elm = A->data + row_idx + j;
                    *elm = std::expf(*elm) + EPSILON;
                    sum += *elm;
                }
                //scale to make the probabilities sum to 1

                for(int j = 0; j < A->cols; j++) {
                    if(A->data[row_idx + j] / sum != A->data[row_idx + j] / sum) {
                        printf("nan from %f / %f.\n", A->data[row_idx + j], sum);
                        exit(1);
                    }
                    A->data[row_idx + j] /= sum;
                }
            }
        }

        /**
         * Sets each element in B to max(a, 0), A and B must be the same shape.
         */
        static void relu(Matrix *A, Matrix *B) {
            if(A->rows != B->rows || A->cols != B->cols) {
                printf("Error: mismatched matrix shapes for relu: A[%d][%d], B[%d][%d]\n", 
                    A->rows, A->cols, B->rows, B->cols
                );
                exit(1);
            }

            for(int i = 0; i < A->rows * A->cols; i++) {
                B->data[i] = std::max(0.0f, A->data[i]);
            }
        }

        /**
         * Sets each element in B to 0 where A is <= 0
         */
        static void relu_deriv(Matrix *A, Matrix *B) {
            if(A->rows != B->rows || A->cols != B->cols) {
                printf("Error: mismatched matrix shapes for relu: A[%d][%d], B[%d][%d]\n", 
                    A->rows, A->cols, B->rows, B->cols
                );
                exit(1);
            }

            for(int i = 0; i < A->rows * A->cols; i++) {
                if(A->data[i] <= 0) B->data[i] = 0;
            }
        }

        /**
         * Calculate the sums of each row, then overwrites each element in the row with that sum.
         */
        static void overwrite_with_row_wise_sum(Matrix *A) {
            for(int i = 0; i < A->rows; i++) {
                float sum = 0;
                for(int j = 0; j < A->cols; j++) sum += A->data[i * A->cols + j];
                
                for(int j = 0; j < A->cols; j++) A->data[i * A->cols + j] = sum;
            }
        }

        /**
         * Calculates the means of each row, then overwrites each element in the row with that mean * -1.
         */
        static void overwrite_with_negative_row_wise_mean(Matrix *A) {
            for(int i = 0; i < A->rows; i++) {
                float mean = 0;
                for(int j = 0; j < A->cols; j++) mean += A->data[i * A->cols + j];
                mean = -mean / A->cols;
                
                for(int j = 0; j < A->cols; j++) A->data[i * A->cols + j] = mean;
            }
        }

        /**
         * Calculates the mean and variance of each row. Then calculates the std_dev as the square root of the variance + EPSILON
         * stores the std_devs in the array (only stores A.rows many, the last items in the array will not be overwritten so may contain junk data), 
         * then for each element subtract the mean of its row and divide it by the std_dev for its row.
         */
        static void row_wise_normalize(Matrix *A, float std_devs[CONTEXT_WINDOW]) {
            for(int i = 0; i < A->rows; i++) {
                //calc row-mean
                float mean = 0;
                for(int j = 0; j < A->cols; j++) mean += A->data[i * A->cols + j];
                mean /= A->cols;

                //calc row-std_dev
                float variance = 0;
                for(int j = 0; j < A->cols; j++) variance += std::powf((A->data[i * A->cols + j] - mean), 2);
                variance /= A->cols;

                std_devs[i] = std::sqrtf(variance + EPSILON);

                //normalize row
                for(int j = 0; j < A->cols; j++) A->data[i * A->cols + j] = (A->data[i * A->cols + j] - mean) / std_devs[i];
            }
        }

        /**
         * Multiplies each element in row i with scalars[i]. There must be at least as many scalars as rows (extra scalars will go unused).
         */
        static void row_wise_scale(Matrix *A, float scalars[CONTEXT_WINDOW]) {
            float *current = scalars-1;
            for(int i = 0; i < A->rows * A->cols; i++) {
                if(i % A->cols == 0) current++; //increment the scalar pointer at the start of each row

                A->data[i] *= *current;
            }
        }

        /**
         * Calculates each row i of output by taking the sum of rows j in error_vector where t[j] = i
         */
        static void construct_embed_gradient(TokenVector *t, Matrix *error_vector, Matrix *output) {
            if(error_vector->cols != output->cols) {
                printf("Error: mismatched matrix shapes for embed-construction: error[%d][%d], output[%d][%d]\n", 
                    error_vector->rows, error_vector->cols, output->rows, output->cols
                );
                exit(1);
            }

            //start by setting the output to 0
            for(int i = 0; i < output->rows * output->cols; i++) output->data[i] = 0;

            //for each token in t, add error_vector[token] to output[token]
            for(int i = 0; i < t->length(); i++) {
                u_int8_t token = t->get(i);
                //validate
                if(token >= output->rows) {
                    printf("Error: token out of bounds for error_vector: error rows: %d, token: %d\n", 
                        error_vector->rows, token
                    );
                    exit(1);
                }

                for(int j = 0; j < output->cols; j++) {
                    output->data[token * output->cols + j] += error_vector->data[i * output->cols + j];
                }
            }
        }

        /**
         * Copies the elements of A into B
         */
        static void clone_into_b(Matrix *A, Matrix *B) {
            if(A->rows != B->rows || A->cols != B->cols) {
                std::cerr << "Error copying matrix: shape (" << A->rows << "," << A->cols << ") != shape (" << B->rows << "," << B->cols << ")";
                exit(1);
            }

            std::memcpy(B->data, A->data, sizeof(float) * A->rows * A->cols);
        }

        /**
         * Concatenates each Matrix pointed to by the input into the output (column-wise). 
         * Shape of input should be output_rows by (output_cols / ATTENTION_HEADS)
         */
        static void col_concat(Matrix *output, Matrix *input[ATTENTION_HEADS]) {
            int full_row_elms = output->cols;
            int col_stride = input[0]->cols;

            for(int i = 0; i < output->rows; i++) {
                for(int j = 0; j < ATTENTION_HEADS; j++) {
                    std::memcpy(&output->data[i*full_row_elms + j*col_stride], &input[j]->data[i * col_stride], sizeof(float) * col_stride);
                }
            }
        }

        /**
         * Copies the values in input into the matrices pointed to by output as if input was sliced columnwise.
         * input.cols must be divisible by ATTENTION_HEADS
         */
        static void col_slice(Matrix *input, std::array<Matrix*, ATTENTION_HEADS> output) {
            int full_row_size = input->cols;
            int output_row_size = output[0]->cols;

            for(int j = 0; j < ATTENTION_HEADS; j++) {
                for(int i = 0; i < input->rows; i++) {
                    std::memcpy(&output[j]->data[i * output_row_size], &input->data[i*full_row_size + j*output_row_size], sizeof(float) * output_row_size);
                }
            }
        }

        /**
         * Takes the gradients, scales by -learning_rate, and then adds the result into A. This process alters the gradient passed
         */
        static void stochastic_gradient_descent(Matrix *A, Matrix *gradient, float learning_rate) {
            Matrix::multiply_scalar(gradient, -learning_rate);
            Matrix::element_add(A, gradient, nullptr, true);
        }

        /**
         * Stores the rows, columns, and each element of matrix A into a .bin file pointed to by filepath
         */
        static void serialize_matrix(Matrix *A, std::string filepath) {
            std::ofstream output_file(filepath, std::ios::binary);
            if(!output_file.is_open()) {
                printf("Error: failed to open output file for serialization. Weights lost. Filepath:{%s}\n", filepath.c_str());
                return;
            }

            output_file.write(reinterpret_cast<const char *>(&A->rows), sizeof(int));
            output_file.write(reinterpret_cast<const char *>(&A->cols), sizeof(int));

            int num_elms = A->rows * A->cols;

            for(int i = 0; i < num_elms; i++) {
                output_file.write(reinterpret_cast<const char *>(&A->data[i]), sizeof(float));
            }
        }

        /**
         * Restores each element of Matrix A from the filepath provided. 
         * Exits if the shape of A and the shape from the file do not match.
         */
        static void deserialize_matrix(Matrix *A, std::string filepath) {
            std::ifstream input_file(filepath, std::ios::binary);

            if(!input_file.is_open()) {
                printf("Error: failed to open input file to read matrix. Filepath:{%s}\n", filepath.c_str());
                exit(1);
            }

            int stored_rows;
            int stored_cols;
            input_file.read(reinterpret_cast<char *>(&stored_rows), sizeof(int));
            input_file.read(reinterpret_cast<char *>(&stored_cols), sizeof(int));

            if(stored_rows != A->rows || stored_cols != A->cols) {
                printf("Error: matrix shape mismatch while deserializing %s. File: [%d][%d], expected: [%d][%d].\n",
                    filepath.c_str(), stored_rows, stored_cols, A->rows, A->cols);
                exit(1);
            }

            int num_elms = stored_rows * stored_cols;

            for(int i = 0; i < num_elms; i++) {
                input_file.read(reinterpret_cast<char *>(&A->data[i]), sizeof(float));
            }
        }
};

#endif