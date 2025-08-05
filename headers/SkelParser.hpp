#ifndef SKELPARSER_HPP
#define SKELPARSER_HPP

#include <unordered_map>
#include <vector>
#include <string>
#include <variant>
#include <fstream>
#include <stdexcept>
#include <sstream>
#include <algorithm>
#include <any>
#include <cmath>
#include <memory>

#include "Tensor.hpp"

using vartype = std::variant<
    Tensor<double>,
    Tensor<int>,
    std::vector<std::string>,
    std::unordered_map<std::string, std::pair<double, double>>,
    std::vector<std::size_t>,
    std::vector<std::pair<std::vector<std::size_t>, std::vector<std::size_t>>>
>;

class SkelParser
{
    public:
        SkelParser(std::string _data_file, char gender);

        template <typename T>
        std::shared_ptr<T> getValue(std::string value)
        {
            if(interface.count(value) == 0) throw std::runtime_error("Attempted to access a data value that does not exist: " + value);
            std::shared_ptr<vartype> varptr = interface.at(value);
            T& val_ref = std::get<T>(*varptr);
            return std::shared_ptr<T>(varptr, &val_ref);
        }

    private:
        // Universal interface for accessing skel data of any type
        std::unordered_map<std::string, std::shared_ptr<vartype>> interface;

        template <typename T>
        void addValue(std::string key, T value)
        {
            //std::shared_ptr<vartype> varptr = std::make_shared<vartype>(std::move(value));
            std::shared_ptr<vartype> varptr = std::make_shared<vartype>(std::move(value));
            interface.emplace(key, std::move(varptr));
        }

        /**
         * Coordinates the extraction of data from the skel data file
         * @param _data_file The location of the skel data file
         */
        void readSkelFile(std::string& _data_file);
        
        /**
         * Parses the data corresponding to each key in the skel data file
         * @param data Data string containing the file contents
         * @param cidx The current position in the data string indicating the start of the data for that key
         * @param key The name of the key being parsed
         * @return A position in the data string marking the start of the next key
         */
        template <typename T> 
        std::size_t parseKey(std::string& data, std::size_t& cidx, std::string& key);

        /**
         * Reinterprets the data value in string format and stores in the desired data type of the key
         * @param value The data value represented as a string
         * @param data_type Desired data type to convert to
         * @return The data value in the desired type
         */
        template <typename T> 
        T interpStr(std::string& value, std::string& data_type);
        
        // Expected names and sizes for data tensors
        std::unordered_map<std::string, std::pair<std::vector<int>, std::string>> expected_file_input;
};

#endif
