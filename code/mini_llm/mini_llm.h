#include <optional>
#include <random>
#include <chrono>
#include "architecture_globals.h"
#include "tokenizer.h"
#include "embedding_matrix.h"
#include "positional_matrix.h"
#include "transformer_block.h"
#include "lm_head.h"

#ifndef MINI_LLM
#define MINI_LLM

class MiniLLM {
    private:
        EmbeddingMatrix embed_matrix;
        PositionalMatrix posit_matrix;
        Transformer_Block *transformer_stack[TRANSFORMER_STACK_SIZE];
        LM_Head lm_head;

        std::optional<Matrix> error_vec1;
        std::optional<Matrix> error_vec2; //alternate between being the input/output error vec during backprop
        
        void init_training() {
            error_vec1.emplace(CONTEXT_WINDOW, ARCHITECTURE_D);
            error_vec2.emplace(CONTEXT_WINDOW, ARCHITECTURE_D);
        }

    public:
        Matrix *output;

        MiniLLM(bool training): embed_matrix(training), posit_matrix(), lm_head(training, &embed_matrix)
        {
            for(int i = 0; i < TRANSFORMER_STACK_SIZE; i++) {
                this->transformer_stack[i] = new Transformer_Block(training, i);
            }
            if(training) init_training();
        }

        MiniLLM(bool training, std::string folderpath): embed_matrix(training, folderpath), posit_matrix(folderpath), lm_head(training, &embed_matrix)
        {
            for(int i = 0; i < TRANSFORMER_STACK_SIZE; i++) {
                this->transformer_stack[i] = new Transformer_Block(training, folderpath, i);
            }
            if(training) init_training();
        }

        ~MiniLLM() {
            for(int i = 0; i < TRANSFORMER_STACK_SIZE; i++) {
                delete this->transformer_stack[i];
            }
        }

        void serialize(std::string folderpath) {
            this->embed_matrix.serialize(folderpath);
            this->posit_matrix.serialize(folderpath);
            for(int i = 0; i < TRANSFORMER_STACK_SIZE; i++) this->transformer_stack[i]->serialize(folderpath);
        }

        void apply(TokenVector *t) {
            this->embed_matrix.apply(t);

            this->posit_matrix.apply(&this->embed_matrix.output);

            this->transformer_stack[0]->apply(&this->posit_matrix.output);

            for(int i = 1; i < TRANSFORMER_STACK_SIZE; i++) {
                this->transformer_stack[i]->apply(this->transformer_stack[i-1]->output);
            }

            this->lm_head.apply(this->transformer_stack[TRANSFORMER_STACK_SIZE - 1]->output);

            Matrix::row_wise_softmax(&this->lm_head.output);

            this->output = &this->lm_head.output;
        }

        void backprop(TokenVector *t_shifted_by_1) {
            if(t_shifted_by_1->length() != this->output->rows) {
                printf("Error: target length %d does not match output rows %d.\n",
                    t_shifted_by_1->length(), this->output->rows);
                exit(1);
            }
            if(t_shifted_by_1->length() == 0) return;

            for(int i = 0; i < t_shifted_by_1->length(); i++) { //calculate initial error matrix via cross entropy formula on the logits
                this->output->data[i * TOKEN_COUNT + t_shifted_by_1->get(i)] -= 1;
            }
            Matrix::multiply_scalar(this->output, 1.0f / t_shifted_by_1->length());

            this->error_vec1.value().rows = t_shifted_by_1->length(); //truncate to number of input tokens
            this->error_vec2.value().rows = t_shifted_by_1->length();

            Matrix *err1 = &this->error_vec1.value();
            Matrix *err2 = &this->error_vec2.value();
            Matrix *temp; //for swapping

            this->lm_head.backprop(this->output, err1);

             //we alternate using error1 and error2 as input/output
            for(int i = TRANSFORMER_STACK_SIZE - 1; i >= 0; i--) {
                this->transformer_stack[i]->backprop(err1, err2);
                //swap for next iteration
                temp = err1;
                err1 = err2;
                err2 = temp;
            }

            //the order of these two doesn't matter in theory but since the gradient descent function modifies the gradients passed
            //calling posit_matrix last means it can just use the error vector directly without needing to clone it
            embed_matrix.backprop(err1);
            posit_matrix.backprop(err1);
        }

        TokenVector get_predictions(TokenVector *t) {
            this->apply(t);

            std::vector<u_int16_t> *tokens = new std::vector<u_int16_t>();
            tokens->resize(t->length());

            for(int i = 0; i < t->length(); i++) {
                u_int16_t max_ind = 0;
                for(u_int16_t j = 1; j < TOKEN_COUNT; j++) {
                    if(this->output->data[i * this->output->cols + max_ind] < this->output->data[i * this->output->cols + j]) {
                        max_ind = j;
                    }
                }
                (*tokens)[i] = max_ind;
            }
            
            //shouldn't happen except for floating point error making the probabilities not sum to 1 (or rng was not < 1)
            return TokenVector(tokens);
        }

        void debug_train(std::vector<std::string> inputs, Tokenizer tokenizer) {
            srand(time(0));

            std::random_device rd;
            std::mt19937 g(rd());

            std::shuffle(inputs.begin(), inputs.end(), g);

            for(int i = 0; i < inputs.size(); i++) {
                auto t1 = std::chrono::high_resolution_clock::now();

                std::vector<u_int16_t> t = tokenizer.tokenize(inputs[i], true);
                if(t.size() < 2) {
                    printf("Skipping training sample with fewer than two tokens.\n");
                    continue;
                }

                std::vector<u_int16_t> sub_token_stream(t.begin(), t.begin() + std::min(CONTEXT_WINDOW, (int) t.size() - 1));

                int num_iters = (t.size() > CONTEXT_WINDOW)? t.size() - CONTEXT_WINDOW : 1;

                printf("----Beggining calculation for %d tokens, input:---------\n%s\n---------\n", t.size(), inputs[i].c_str());

                for(int j = 1; j <= num_iters; j++) { //process the input stream that starts from token i
                    printf("----Getting predictions for iteration %d of %d:---------\n", j, num_iters);
                    TokenVector input_vec(&sub_token_stream);
                    TokenVector results = this->get_predictions(&input_vec);

                    std::string input_string_translated = tokenizer.translate(&input_vec);
                    std::string prediction_string = tokenizer.translate(&results);


                    //set up sub_token_stream for the backwards pass and next iteration of the forwards pass
                    sub_token_stream = std::vector<u_int16_t>(t.begin() + j, t.begin() + j + std::min(CONTEXT_WINDOW, (int) t.size() - j));

                    TokenVector output_vec(&sub_token_stream);
                    
                    if(j == num_iters) {
                        printf("Input text:---------\n%s\n---------\n", input_string_translated.c_str());
                        printf("Prediction complete:---------\n%s\n---------\n", prediction_string.c_str());
                        float loss_mean = 0;
                        float loss;
                        for(int i = 0; i < this->output->rows; i++) {
                            loss = -1*std::logf(this->output->data[i * this->output->cols + output_vec.get(i)]);
                            loss_mean += loss;
                            //printf("intok: %d, correct: %d, predicted: %d, probability: %f, correct_prob: %f, loss:%f.\n", input_vec.get(i), output_vec.get(i), results.get(i), this->output->data[i * this->output->cols + results.get(i)], this->output->data[i * this->output->cols + output_vec.get(i)], loss);
                        }
                        loss_mean /= this->output->rows;
                        printf("Mean loss across this prediction: %f.\n", loss_mean);
                    }
                    
                    
                    this->backprop(&output_vec);
                }

                auto t2 = std::chrono::high_resolution_clock::now();
                std::chrono::duration<double, std::milli> ms_ellapsed = t2 - t1;

                printf("Input string complete in %f ms:---------\n", ms_ellapsed.count());
            }
        }

        void execute(std::string input, Tokenizer tokenizer) {
            printf("not implemented, returning\n");
            return;
            //repeatedly calls apply + softmax and prints each output token until the output token is eos
            u_int16_t output_token = 1;
            printf("\nOUTPUT:-------------\n");
            auto tokens =  tokenizer.tokenize(input, false);
            TokenVector input_window(&tokens);
            while(output_token != 0) {
                TokenVector preds = get_predictions(&input_window);

                output_token = preds.get(preds.length() - 1);
                input_window.append_token_to_back(output_token);
                printf("%s", tokenizer.translate(output_token).c_str());
            }
            printf("\nOutput Complete----------------------------");
        }
};

#endif