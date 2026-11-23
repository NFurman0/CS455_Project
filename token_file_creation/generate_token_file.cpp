/**
 * This file should be run as a standalone program, not as part of the model training/execution program.
 * creates a file in your downloads to be used as the tokenizer file.
 */

#include <iostream>
#include <fstream>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include "../architecture/architecture_globals.h"

#define MAX_LINES_PROCESSED 10000000

const std::string DELIMITER = "<|endoftext|>";

int main(int argc, char **argv) {
    if(argc != 3) {
        std::cout << "Error: provide exactly the filepath for the training data as arg 1 and the output file path as arg 2" << std::endl;
        exit(1);
    }

    std::ifstream training_data(argv[1]);
    if(!training_data.is_open()) {
        std::cout << "Error: failed to open the filepath provided." << std::endl;
        exit(1);
    }

    std::ofstream tokenizer_file(argv[2], std::ios::binary);

    int vocab_size = VOCAB_SIZE;

    tokenizer_file.write(reinterpret_cast<const char *>(&vocab_size), sizeof(int));

    for(int i = 0; i < 256; i++) { //ensure that every ascii character is able to be processed
        tokenizer_file.write(reinterpret_cast<const char *>(&i), 1);
    }

    std::unordered_map<std::string, u_int64_t> frequency_map;

    std::string line;

    int line_count = 0;

    //populate the frequency map
    while(getline(training_data, line)) {
        if(line.length() >= DELIMITER.length() && line.substr(0, DELIMITER.length()) == DELIMITER) continue; //skip eos lines

        for(int i = 0; i < ((int) line.length())-2; i++) {
            std::string sub = line.substr(i, 2);
            if(frequency_map.find(sub) != frequency_map.end()) frequency_map[sub] += 1;
            else frequency_map[sub] = 1; 
        }
        
        line_count++;
        if(line_count % 100000 == 0) std::cout << "Done processing line " << line_count << std::endl;
        if(line_count >= MAX_LINES_PROCESSED) {
            std::cout << "Line process limit reached, breaking early." << std::endl;
            break;
        }
    }

    //add the 3999 - 256 most frequent character pairs to the file

    std::vector<std::pair<std::string, u_int64_t>> as_vec(frequency_map.begin(), frequency_map.end()); //convert to vec for sorting

    std::sort(as_vec.begin(), as_vec.end(), 
        [](const auto& a, const auto& b) { //lambda since the map stores pairs and we want to compare the values of each entry
            return a.second > b.second; //descending order
        }
    );
    
    //write the results to the tokenizer file
    for(int vocab_remaining = 0; vocab_remaining < VOCAB_SIZE - 256; vocab_remaining++) {        
        tokenizer_file.write(as_vec[vocab_remaining].first.c_str(), 2);
    }

    std::cout << "Successfully stored the tokenizer file at " << argv[2] << std::endl;
}