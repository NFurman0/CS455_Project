//this file contains all the logic of the main function.
//this file is agnostic to whether or not MPI is being used.
//this file should always be included in the compilation, while only one of main_mpi or main_no_mpi should be included

#include <string>
#include <vector>
#include <iostream>
#include <fstream>
#include "mini_llm.h"
#include "tokenizer.h"
#include "architecture_globals.h"

enum execution_mode {
    exec,
    train_init,
    train_read
};

std::string get_sample_from_file(std::ifstream *file) {
    std::string output = "";
    std::string line = "";
    std::string delimiter = TRAINING_FILE_DELIMITER;

    while(std::getline(*file, line)) {
        if(line.length() >= delimiter.length() && line.substr(0, delimiter.length()) == delimiter) break; //training delimiter reached

        output += line + "\n";
    }

    output = output.substr(0, output.length()-1); //remove the trailing newline

    return output;
}

void main_logic(int argc, char **argv) {
    bool parameters_are_valid = false;
    std::string valid_modes[3] = {"exec", "train_init", "train_read"};
    execution_mode mode;

    if(argc == 5 || argc == 7) {
        int i = 0;
        for(; i < 3; i++) {
            if(argv[1] == valid_modes[i]) {
                mode = static_cast<execution_mode>(i);
                break;
            }
        }

        if(i != 3) { //mode was valid
            if(mode == execution_mode::exec) parameters_are_valid = true;
            else if(argc == 7) parameters_are_valid = true; //sample specification is mandatory in training modes
        }
    }

    if(!parameters_are_valid) {
        printf("Error: incorrect parameters.\n");
        printf("Correct usage is:\n");
        printf("./executable [mode] [input] [weight_folder_path] [first training sample to use] [last training sample to use] [debug folder path]\n");
        printf("Mode should be 'exec' or 'train_init' or 'train_read'.\n");
        printf("Exec reads the weights from weight_folder_path and runs them on input, which should be the prompt string.\n");
        printf("For both trains the input should be the folder to the training data.\n");
        printf("The program will parse the training data until it finds the index of the first and last samples to use.\n");
        printf("Training will occur on all training strings between those indices.\n");
        printf("Note that the training file must be delimited with lines equal to the delimiter defined in architecture_globals.h.\n");
        printf("For both training modes the resulting weights will be stored in the weight folder path provided.\n");
        printf("For both training modes the loss and accuracy over time is stored as a csv file in the debug folder path provided.\n");
        printf("For train_init, weight matrices are randomly initialized.\n");
        printf("For train_read, weight matrices are read from the existing files in weight_folder_path.\n");
        exit(1);
    }
    
    std::string input = argv[2];
    std::string weight_folder_path = argv[3];

    //implement the program according to the above description of how the program should be executed.
    //creates the tokenizer and mini_llm

    printf("----INITIALIZING MODEL----\n");
    MiniLLM *model;

    if(mode == execution_mode::train_init) {
        model = new MiniLLM(true);
    }
    else { //initialize from the weights found in weight_folder_path
        model = new MiniLLM(mode != execution_mode::exec, weight_folder_path);
    }

    printf("----MODEL INITIALIZED----\n");
    
    if(mode == exec) { //simply run the model on the one input string provided
        model->execute(input);
    }
    else { //train from the strings in the input file
        std::string debug_file_path = argv[6];

        std::ifstream training_file(input);
        std::ofstream debug_file(debug_file_path);

        if(!training_file.is_open()) {
            printf("Error: failed to open training file with path: %s", input.c_str());
            exit(1);
        }
        if(!debug_file.is_open()) {
            printf("Error: failed to open debug file for writing.\n");
            exit(1);
        }

        debug_file << "Time (ms),Loss,Accuracy\n";

        std::vector<std::string> training_samples;
        int start_sample_index = std::stoi(argv[4]);
        int last_sample_index = std::stoi(argv[5]);

        printf("----SEEKING TRAINING SAMPLES----\n");

        for(int sample_num = 0; sample_num < start_sample_index; sample_num++) get_sample_from_file(&training_file);

        for(int i = start_sample_index; i <= last_sample_index; i++) training_samples.push_back(get_sample_from_file(&training_file));

        printf("----TRAINING SAMPLES OBTAINED----\n");

        for(int i = 0; i < NUM_TRAINING_REPEATS; i++) {
            printf("----BEGINNING TRAINING REP %d----\n", i);
            model->debug_train(training_samples, debug_file);
        }

        debug_file.close();

        printf("----SERIALIZING MODEL----\n");

        model->serialize(weight_folder_path);

        printf("----MODEL SERIALIZED, PROGRAM TERMINATING----\n");
    }

    delete model;
}