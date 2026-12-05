#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include "architecture_globals.h"

#ifndef TOKENIZER_H
#define TOKENIZER_H

class TokenVector {
    private:
        std::vector<u_int8_t> tokens;

    public:
        TokenVector(std::vector<u_int8_t> *tokens) {
            this->tokens = std::vector<u_int8_t>(tokens->begin(), tokens->end());
            if(this->tokens.size() > CONTEXT_WINDOW) this->tokens.resize(CONTEXT_WINDOW);
        }

        int length() {
            return this->tokens.size();
        }

        u_int8_t get(int index) {
            return tokens[index];
        }

        void append_token_to_back(u_int8_t token) {
            this->tokens.push_back(token);
            if(this->tokens.size() > CONTEXT_WINDOW) this->tokens.resize(CONTEXT_WINDOW);
        }

        static std::vector<u_int8_t> tokenize(std::string input, bool append_eos_token) {
            std::vector<u_int8_t> tokens(input.begin(), input.end());
            if(append_eos_token) tokens.push_back(255);

            return tokens;
        }
};

#endif