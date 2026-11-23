#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <unordered_map>
#include "architecture_globals.h"

#ifndef TOKENIZER_H
#define TOKENIZER_H

class TokenVector {
    private:
        std::vector<u_int16_t> tokens;

    public:
        TokenVector(std::vector<u_int16_t> *tokens) {
            this->tokens = std::vector<u_int16_t>(tokens->begin(), tokens->end());
            if(this->tokens.size() > CONTEXT_WINDOW) this->tokens.resize(CONTEXT_WINDOW);
        }

        int length() {
            return this->tokens.size();
        }

        u_int16_t get(int index) {
            return tokens[index];
        }

        void append_token_to_back(u_int16_t token) {
            this->tokens.push_back(token);
            if(this->tokens.size() > CONTEXT_WINDOW) this->tokens.resize(CONTEXT_WINDOW);
        }
};


class Tokenizer {
    private:
        std::unordered_map<std::string, u_int16_t> token_map;
        std::unordered_map<u_int16_t, std::string> string_map;

    public:
        int vocab_size;

        /**
         * The file path should point to a token file where the first 4 bytes is the vocab size and tokens are ordered.
         * The first 256 tokens should all be one byte, and all subsequent tokens should be 2 bytes.
         * The file should not include the end of sequence token.
         */
        Tokenizer(std::string token_file_path) {
            std::ifstream file(token_file_path, std::ios::binary);

            if (!file.is_open()) {
                std::cerr << "Error: Could not open the tokenizer file." << std::endl;
                exit(1);
            }

            file.read(reinterpret_cast<char *>(&(this->vocab_size)), sizeof(int));

            if(this->vocab_size != VOCAB_SIZE) {
                std::cerr << "Error: Tokenizer file vocabulary size does not match the value specified for this model." << std::endl;
                exit(1);
            }

            int current_token = 1; //0 is for the end of sequence token

            char token1, token2;
            std::string as_str;
            for(; current_token <= 256; current_token++) {
                file.read(&token1, 1);
                as_str = std::string(1, token1);
                this->token_map[as_str] = current_token;
                this->string_map[current_token] = as_str;
            }

            for(; current_token <= VOCAB_SIZE; current_token++) {
                file.read(&token1, 1);
                file.read(&token2, 1);
                as_str = std::string() + token1 + token2;
                this->token_map[as_str] = current_token;
                this->string_map[current_token] = as_str;
            }
        }

        std::vector<u_int16_t> tokenize(std::string input, bool append_eos_token) {
            std::vector<u_int16_t> tokens;

            int i;
            for(i = 0; i < input.length() - 2; i += 2) {
                std::string greedy = input.substr(i, 2);
                if(this->token_map.find(greedy) != this->token_map.end()) tokens.push_back(this->token_map[greedy]);
                else {
                    std::string fallback = input.substr(i, 1);
                    tokens.push_back(this->token_map[fallback]); //all ascii characters are required to appear in the token map
                    i -= 1; //since we only consumed 1 character but the happy path assumes consumption of 2 characters
                }
            }

            if(i < input.length()) tokens.push_back(this->token_map[input.substr(i, 1)]); //consume the last character if needed

            if(append_eos_token) tokens.push_back(0);

            return tokens;
        }

        std::string translate(u_int16_t token) {
            return this->string_map[token];
        }
        
        std::string translate(TokenVector *input) {
            std::string result = "";
            for(int i = 0; i < input->length(); i++) {
                result += this->string_map[input->get(i)];
            }
            return result;
        }
};


#endif