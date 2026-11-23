#include <optional>
#include <array>
#include <cmath>
#include <filesystem>
#include "architecture_globals.h"
#include "mha_layer.h"
#include "layer_norm.h"
#include "ffn_layer.h"

#ifndef TRANSFORMER_BLOCK_H
#define TRANSFORMER_BLOCK_H

class Transformer_Block {
    private:
        MHA_Layer attention_layer;
        Layer_Norm norm1;
        FFN_Layer network_layer;
        Layer_Norm norm2;

        std::optional<Matrix> intermediate_error; //we alternate this and error_vector_after as the input/output error vectors

        int index; //index within the transformer stack

        static std::string get_specific_path(std::string folderpath, int index) {
            return folderpath + "/trans_block_" + std::to_string(index);
        }
    
        void init_training() {
            intermediate_error.emplace(CONTEXT_WINDOW, ARCHITECTURE_D);
        }
    public:
        Matrix *output;

        Transformer_Block(bool training, int i): attention_layer(training), norm1(training), network_layer(training), norm2(training) {
            this->index = i;
            if(training) this->init_training();
        }

        Transformer_Block(bool training, std::string folderpath, int i): 
            attention_layer(training, get_specific_path(folderpath, i)), norm1(training), 
            network_layer(training, get_specific_path(folderpath, i)), norm2(training)
        {
            this->index = i;
            if(training) this->init_training();
        }

        void serialize(std::string folderpath) {
            std::string new_path = get_specific_path(folderpath, this->index);
            std::filesystem::create_directory(new_path);
            this->attention_layer.serialize(new_path);
            this->network_layer.serialize(new_path);
        }

        void apply(Matrix *X) {
            this->attention_layer.apply(X);

            this->norm1.apply(&this->attention_layer.output);

            this->network_layer.apply(this->norm1.output);

            this->norm2.apply(&this->network_layer.output);

            this->output = this->norm2.output;
        }

        void backprop(Matrix *error_vector_before, Matrix *error_vector_after) {
            norm2.backprop(error_vector_before, &this->intermediate_error.value());

            network_layer.backprop(&this->intermediate_error.value(), error_vector_after);

            norm1.backprop(error_vector_after, &this->intermediate_error.value());
            
            attention_layer.backprop(&this->intermediate_error.value(), error_vector_after);
        }

};


#endif