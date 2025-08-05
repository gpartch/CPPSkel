#include "../headers/SkelParser.hpp"

SkelParser::SkelParser(std::string _data_file, char gender)
{
    // Retrieve file data
    switch(gender)
    {
        case 'm':
        {
            expected_file_input = 
            {
                {"J_regressor",             {std::vector<int>{24, 6890},        "double"}},
                {"J_regressor_osim",        {std::vector<int>{24, 6890},        "double"}},
                {"apose_rel_transfo",       {std::vector<int>{24, 4, 4},        "double"}},
                {"apose_transfo",           {std::vector<int>{24, 4, 4},        "double"}},
                {"bone_names",              {std::vector<int>{24},              "string"}},
                {"bone_verts_indices",      {std::vector<int>{24, 2},           "int"}},
                {"joints_name",             {std::vector<int>{22},              "string"}},
                {"osim_kintree_table",      {std::vector<int>{2, 24},           "int"}},
                {"parameter_mapping",       {std::vector<int>{63},              "double"}},
                {"per_joint_rot",           {std::vector<int>{24, 3, 3},        "double"}},
                {"pose_params_name",        {std::vector<int>{64},              "string"}},
                {"posedirs",                {std::vector<int>{6890, 3, 207},    "double"}},
                {"shapedirs",               {std::vector<int>{6890, 3, 300},    "double"}},
                {"skel_template_f",         {std::vector<int>{126665, 3},       "int"}},
                {"skel_template_v",         {std::vector<int>{247252, 3},       "double"}},
                {"skel_weights",            {std::vector<int>{247252, 24},      "double"}},
                {"skel_weights_rigid",      {std::vector<int>{247252, 24},      "double"}},
                {"skin_template_f",         {std::vector<int>{13776, 3},        "int"}},
                {"skin_template_v",         {std::vector<int>{6890, 3},         "double"}},
                {"skin_weights",            {std::vector<int>{6890, 24},        "double"}},
                {"smpl_weights",            {std::vector<int>{6890, 24},        "double"}},
                {"tpose_transfo",           {std::vector<int>{24, 4, 4},        "double"}},
                {"vert_sym_idxs",           {std::vector<int>{6890},            "int"}},
                {"weights_prior",           {std::vector<int>{6890, 24},        "double"}}
            };
            break;
        }
        case 'f':
        {
            expected_file_input = 
            {
                {"J_regressor",             {std::vector<int>{24, 6890},        "double"}},
                {"J_regressor_osim",        {std::vector<int>{24, 6890},        "double"}},
                {"apose_rel_transfo",       {std::vector<int>{24, 4, 4},        "double"}},
                {"apose_transfo",           {std::vector<int>{24, 4, 4},        "double"}},
                {"bone_names",              {std::vector<int>{24},              "string"}},
                {"bone_verts_indices",      {std::vector<int>{24, 2},           "int"}},
                {"joints_name",             {std::vector<int>{22},              "string"}},
                {"osim_kintree_table",      {std::vector<int>{2, 24},           "int"}},
                {"parameter_mapping",       {std::vector<int>{63},              "double"}},
                {"per_joint_rot",           {std::vector<int>{24, 3, 3},        "double"}},
                {"pose_params_name",        {std::vector<int>{64},              "string"}},
                {"posedirs",                {std::vector<int>{6890, 3, 207},    "double"}},
                {"shapedirs",               {std::vector<int>{6890, 3, 300},    "double"}},
                {"skel_template_f",         {std::vector<int>{126665, 3},       "int"}},
                {"skel_template_v",         {std::vector<int>{115010, 3},       "double"}},
                {"skel_weights",            {std::vector<int>{115010, 24},      "double"}},
                {"skel_weights_rigid",      {std::vector<int>{115010, 24},      "double"}},
                {"skin_template_f",         {std::vector<int>{13776, 3},        "int"}},
                {"skin_template_v",         {std::vector<int>{6890, 3},         "double"}},
                {"skin_weights",            {std::vector<int>{6890, 24},        "double"}},
                {"smpl_weights",            {std::vector<int>{6890, 24},        "double"}},
                {"tpose_transfo",           {std::vector<int>{24, 4, 4},        "double"}},
                {"vert_sym_idxs",           {std::vector<int>{6890},            "int"}},
                {"weights_prior",           {std::vector<int>{6890, 24},        "double"}}
            };
            break;
        }
    }
    
    readSkelFile(_data_file);
}

void SkelParser::readSkelFile(std::string& _data_file)
{
    std::cerr << "Parsing " << _data_file << "\n";
    std::ifstream file(_data_file);
    if(file.is_open() == false) throw std::runtime_error("Failed to open data file at " + _data_file);
    else
    {
        // Read in the entire file to text string
        std::stringstream ss;
        ss << file.rdbuf(); 
        std::string data = ss.str();

        // Read until a ":" is found - eg the end of a key value
        std::size_t end_key = 0, start_key = 0;
        while((end_key = data.find(":", start_key)) != std::string::npos)
        {
            // Seperate key from data
            std::string key = data.substr(start_key, end_key-start_key);
            key.erase(std::remove_if(key.begin(), key.end(), ::isspace), key.end());

            // Find the start of the data
            std::size_t start_data = data.find("[", end_key);
            if (start_data == std::string::npos) throw std::runtime_error("No data found for key " + key);

            // Check if key is valid
            auto key_pos = expected_file_input.find(key);
            if(key_pos == expected_file_input.end()) throw std::runtime_error("Invalid key in " + _data_file + ": " + key);
            else
            {
                // Key is valid, read in tensor values
                std::string data_type = expected_file_input.at(key).second;

                if (data_type == "string") start_key = parseKey<std::string>(data, start_data, key);
                else if (data_type == "double") start_key = parseKey<double>(data, start_data, key);
                else if (data_type == "int") start_key = parseKey<int>(data, start_data, key);
                else throw std::runtime_error("Invalid data type: " + data_type);
            }
        }
    }
}

template <typename T>
std::size_t SkelParser::parseKey(std::string& data, std::size_t& cidx, std::string& key)
{
    std::vector<T> values;
    std::string data_type = expected_file_input.at(key).second;
    std::vector<int> dims = expected_file_input.at(key).first;
    int bracket_count = 0;
    std::string value;
    bool end_of_values = false;
    
    while(end_of_values == false && cidx < data.length())
    {
        char c = data[cidx];
        switch(c)
        {
            case '[': {bracket_count++; break;}
            case ']':
            {
                bracket_count--; 
                if(bracket_count == 0)
                {
                    end_of_values = true;
                    if(value != "") values.push_back(interpStr<T>(value, data_type));
                }
                break;
            }
            case '\'': {/*No operation*/ break;}
            case ' ': 
            {
                if(value.empty() == false) values.push_back(interpStr<T>(value, data_type)); 
                value.clear();
                break;
            }
            default: {if(!std::isspace(c)) value.push_back(c); }
        }
        cidx++;
    }

    std::size_t expected_num_elem = vecProd(expected_file_input.at(key).first);
    if(values.size() != expected_num_elem) throw std::runtime_error("Expected " + std::to_string(expected_num_elem) + " elements for key " + key + " but got " + std::to_string(values.size()));
    else
    {
        if constexpr (std::is_same<T, std::string>::value)     addValue<std::vector<std::string>>(key, values);
        else if constexpr (std::is_same<T, double>::value)       addValue<Tensor<double>>(key, Tensor<double>(values, dims));
        else if constexpr(std::is_same<T, int>::value)            addValue<Tensor<int>>(key, Tensor<int>(values, dims));

        else throw std::runtime_error("Unexpected data type in key parsing function: " + data_type);
        std::cerr << "  [" << key << "]: " <<  expected_num_elem << " elements\n";
    }
    return cidx + 1;
}

template <typename T>
T SkelParser::interpStr(std::string& value, std::string& data_type)
{
    try
    {
        if constexpr (std::is_same<T, std::string>::value) return value;
        else if constexpr (std::is_same<T, double>::value) return std::stod(value);
        else if constexpr (std::is_same<T, int>::value) return std::stoi(value);
    }
    catch(const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        std::cerr << "Error str: [" << value << "]\n";
    }
    throw std::runtime_error("Unexpected data type in string interpretation function: " + data_type);
}