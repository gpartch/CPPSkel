#ifndef TENSOR_HPP
#define TENSOR_HPP

#include <string>
#include <sstream>
#include <vector>
#include <variant>
#include <cassert>
#include <iostream>
#include <iomanip>
#include <numeric>
#include <memory>
#include <cctype>
#include <cmath>
#include <algorithm>
#include <map>
#include <set>

// Other functions for internal use only
namespace
{
    int s2i(std::string str)
    {
        int val;
        try
        {
            val = std::stoi(str);
        }
        catch(const std::exception& e)
        {
            std::cerr << "Failed to convert string " << str << " to int with error: " << e.what() << '\n';
            val=-1;
        }
        return val;
    }
    template <typename T> 
    void vecPrint(const std::vector<T> vec)
    {
        if(vec.size() == 0) {std::cout << "Empty vector\n"; return;}
        for(unsigned i=0; i<vec.size(); i++)
        {
            std::cout << "[" << i << "]: " << vec.at(i) << "\n";
        }
    }
    // Product of all the elements in a vector
    // Returns 1 if there are no elements
    template <typename T>
    T vecProd(const std::vector<T> vec)
    {
        return std::accumulate(vec.begin(), vec.end(), 1, std::multiplies<T>());
    }

    // Product of the elements in a vector from start index up to, but not including, end index
    // Returns 1 if there are no elements
    template <typename T>
    T vecProd(const std::vector<T> vec, int start, int end)
    {
        return vec.size() == 0 ? 0 : std::accumulate(vec.begin() + start, vec.begin() + end, 1, std::multiplies<T>());
    }
    // Returns a slice of a vector from idx1 up to, but not including, idx2
    template <typename T> 
    std::vector<T> vecSlice(const std::vector<T>& vec, int idx1, int idx2)
    {
        assert(idx1 >= 0 && idx2 >= 0);
        if(vec.size() < (unsigned)idx2-(unsigned)idx1)
        {
            return std::vector<T>{};
        }

        auto start = vec.begin() + idx1;
        auto end = vec.begin() + idx2;
        std::vector<T> result(idx2 - idx1);
        std::copy(start, end, result.begin());
        return result;

    }
    template <typename T>
    std::string vecStr(const std::vector<T>& vec)
    {
        std::string shape = "(";
        for(std::size_t j=0; j<vec.size(); j++) {shape += std::to_string(vec.at(j)) + " ";}
        shape.pop_back(); shape += ")";
        return shape;
    }
}

template <typename T> class Tensor
{
    public:
        // Initialize with values and dimension sizes
        Tensor(const std::vector<T>& _arr, const std::vector<int>& _dims);
        // Initialize with zeros and dimension sizes
        Tensor(const std::vector<int>& dims);

        // Copy constructor
        Tensor(const Tensor<T>& t);
        
        // Returns a tensor sharing the same elements/ memory locations but with reinterpreted dimensions. 
        Tensor<T> view(const std::vector<int>& new_dims) const;

        // Expand the apparent size of the tensor along a singleton dimension. The memory locations for expanded values are the same.
        Tensor<T> expand(const std::vector<int>& _appar_size) const;

        // Swap dimensions. Specify the new order of indices; for example: (0,1,2) to (0,2,1)
        Tensor<T> permute(const std::vector<int>& dims_ord) const;

        // Create a tensor sharing the same values but not memory locations
        Tensor<T> clone() const;

        // Returns the dimensions vector
        std::vector<int> shape() const;

        // Returns the number of elements
        std::size_t size() const;

        // Formats and returns dimensions vector as a string
        std::string shapeStr() const;

        // Returns the value of a single-element tensor as a variable of type T instead of a tensor containing T
        T value() const;

        // L2 norm
        T norm() const;

        // Returns a normalized tensor not sharing the same memory locations
        Tensor<T> normalize() const;

        // Returns a slice of a tensor as specified by a string of comma-separated elements, one element for each dimension:
        // :        - preserve this entire dimension
        // min:max  - slice from min index up to, but not including, max index along this dimension
        // min:     - slice from min index to the end of this dimension
        // :max     - slice from the start of this dimension up to, but not including, max index
        // EX: A tensor of size (2,3,2) sliced according to ":,:2,0" will result in a (2,2,1) tensor
        Tensor<T> slice(std::string sliced_dim_str) const;

        Tensor<T> operator[](int idx) const;

        Tensor<T>& operator=(const Tensor<T>& tensor);
        Tensor<T>& operator=(const T& value);

        Tensor<T> operator-(const Tensor<T>& tensor) const;

        Tensor<T> operator+(const Tensor<T>& tensor) const;

        Tensor<T> operator*(const Tensor<T>& tensor) const;
        Tensor<T> operator*(const T& value) const;

        Tensor<T> operator/(const Tensor<T>& tensor) const;
        Tensor<T> operator/(const T& value) const;

        template <typename t>
        friend bool operator==(const Tensor<t>& t1, const Tensor<t>& t2);

        /** Operator operation << */
        template <typename t>
        friend std::ostream& operator<<(std::ostream& stream, const Tensor<t>& tensor);

        // Tensor manipulation based on the given equation string
        // Inputs are specified via a comma separated list of input tensor indices
        // Outputs are specified via indices on the right hand side after '->'
        // Repeated dimensions/indices in the input are multiplied together
        // Omitted dimensions/indices in the output are contracted via summation
        // EX: Matrix multiplication - "ij,jk->ik"
        template <typename t>
        friend Tensor<t> einsum(std::string eq_str, const std::vector<std::reference_wrapper<const Tensor<t>>>& tensors);

        // Cross product
        template <typename t> 
        friend Tensor<t> cross(const Tensor<t>& t1, const Tensor<t>& t2);

        // Dot product
        template <typename t> 
        friend t dot(const Tensor<t>& t1, const Tensor<t>& t2);

        // Identity matrix of size n
        template <typename t> 
        friend Tensor<t> identity(int n);

        // Concatenate tensors along a dimension
        // EX: concatenating tensors of sizes (1,2,3) and ()
        template <typename t> 
        friend Tensor<t> cat(const std::vector<std::reference_wrapper<const Tensor<t>>>&, int dim);

    private:
        // Internal constructor to create a new tensor from a subsection
        Tensor(const std::vector<std::shared_ptr<T>>& _arr, const std::vector<int>& _dims);
        
        // Print recursion helper
        std::string print(const std::vector<int>& dims, int max_dims, int arr_len, std::shared_ptr<T> * arr) const;

        // Position in internal 1D array to index in external tensor representation
        std::vector<int> pos2idx(const std::vector<int>& _dims, const std::vector<int>& _stride, const int pos) const;
        std::vector<int> pos2idx(const int pos) const;

        // Index in external tensor representation to position in internal 1D array
        int idx2pos(const std::vector<int>& _stride, const std::vector<int>& idx) const;
        int idx2pos(const std::vector<int>& idx) const;

        // Private attributes
        std::unique_ptr<std::vector<std::shared_ptr<T>>> arr;   // Element storage
        std::vector<int> dims;                                  // Dimensions
        std::size_t num_elem;                                   // Total number of elements
        std::size_t num_dims;                                   // Total number of dimensions
        std::vector<int> strides;                               // Stride between elements for each dimension

        const int DECIMAL_PRECISION = 7; 
        const int PRINT_THRESHOLD = 100; // Threshold past which a dimension will be truncated when printing
};

// }}=============================== Internal tensor operations ==============================={{

// Constructor
template <typename T>
Tensor<T>::Tensor(const std::vector<T>& _arr, const std::vector<int>& _dims)
{
    if(_arr.size() == 0) throw std::invalid_argument("Cannot construct a tensor with zero elements");
    for(std::size_t i=0; i<_dims.size(); i++) if(_dims.at(i) <= 0) throw std::invalid_argument("Cannot construct a tensor with a dimension of " + std::to_string(_dims.at(i)));
    
    // Get the total number of expected elements, eg all size dimensions multiplied together
    int dims_prod = vecProd(_dims);
    int arr_len = _arr.size();

    // The number of elements should be equal to the product of all dimensions
    // Therefore, for zero dimensional scalars (empty dimension vector) the product is considered to be one
    assert(dims_prod > 0);
    assert(dims_prod == arr_len);

    dims = _dims;
    num_dims = dims.size();
    num_elem = dims_prod;

    strides.resize(num_dims);
    int prod = 1;
    for(int i=num_dims-1; i>=0; i--)
    {
        strides.at(i) = prod;
        prod *= dims.at(i);
    }

    // Create and copy over data to internal array
    arr = std::make_unique<std::vector<std::shared_ptr<T>>>();
    for(int i=0; i<dims_prod; i++)
    {
        arr->push_back(std::make_shared<T>(_arr.at(i)));
    }
}

// Initialize with zeros and dimension sizes
template <typename T>
Tensor<T>::Tensor(const std::vector<int>& _dims)
{
    num_dims = _dims.size();
    for(std::size_t i=0; i<num_dims; i++) assert(_dims.at(i) > 0);
    dims = _dims;

    strides.resize(num_dims);
    int prod = 1;
    for(int i=num_dims-1; i>=0; i--)
    {
        strides.at(i) = prod;
        prod *= dims.at(i);
    }

    num_elem = vecProd(_dims);
    arr = std::make_unique<std::vector<std::shared_ptr<T>>>();
    for(std::size_t i=0; i<num_elem; i++) arr->push_back(std::make_shared<T>(0));
}

// Copy constructor
template <typename T>
Tensor<T>::Tensor(const Tensor<T>& t)
{
    dims = t.dims;
    num_elem = t.num_elem;
    num_dims = t.num_dims;
    strides = t.strides;
    arr = std::make_unique<std::vector<std::shared_ptr<T>>>();
    *arr = *t.arr;
}

// Internal constructor to create a new tensor with the same memory locations from a subsection
template <typename T>
Tensor<T>::Tensor(const std::vector<std::shared_ptr<T>>& _arr, const std::vector<int>& _dims)
{
    if(_arr.size() == 0) throw std::invalid_argument("Cannot construct a tensor with zero elements");
    for(std::size_t i=0; i<_dims.size(); i++) if(_dims.at(i) <= 0) throw std::invalid_argument("Cannot construct a tensor with a dimension of " + std::to_string(_dims.at(i)));

    std::size_t arr_len = _arr.size();
    int dims_prod = vecProd(_dims);

    assert(arr_len == (std::size_t)dims_prod);

    num_elem = arr_len;
    num_dims = _dims.size();

    strides.resize(num_dims);
    int prod = 1;
    for(int i=num_dims-1; i>=0; i--)
    {
        strides.at(i) = prod;
        prod *= _dims.at(i);
    }
    
    dims = _dims;
    arr = std::make_unique<std::vector<std::shared_ptr<T>>>(_arr);
}

// Reinterpret the size of the tensor - must have the same number of elements
template <typename T>
Tensor<T> Tensor<T>::view(const std::vector<int>& new_dims) const
{
    int new_dims_prod = vecProd(new_dims);
    int old_dims_prod = vecProd(dims);
    if(new_dims_prod != old_dims_prod) throw std::logic_error("Cannot view a tensor of dimension " + vecStr<int>(dims) + " as " + vecStr(new_dims));

    return Tensor<T>(*arr, new_dims);
}

/** Expand the apparent size of the tensor along a singleton dimension
 * @param _dims A vector of the desired expanded dimensions. Must have an equal number of dimensions and only be expanded along singleton dimensions
 */
template <typename T>
Tensor<T> Tensor<T>::expand(const std::vector<int>& _dims) const
{
    if(_dims == dims) return *this;
    if(_dims.size() != dims.size()) throw std::invalid_argument("Expanded tensor must be of the same rank");

    // Validate expanded size and assemble new dimensions vector
    std::vector<int> new_dims;
    for(std::size_t i=0; i<num_dims; i++)
    {
        int old_dim = dims.at(i);
        int new_dim = _dims.at(i);
        if(new_dim == old_dim) new_dims.push_back(old_dim);
        else 
        {
            if(old_dim != 1) throw std::invalid_argument("Tensor can only be expanded along singleton dimensions");
            if(new_dim <= 0) throw std::invalid_argument("Invalid expansion dimension: " + std::to_string(new_dim));
            new_dims.push_back(new_dim);
        }
    }
    std::size_t new_num_elem = vecProd(new_dims);
    std::vector<std::shared_ptr<T>> new_arr(new_num_elem);

    std::vector<int> new_strides(num_dims);
    int prod = 1;
    for(int i=(int)num_dims-1; i>=0; i--)
    {
        new_strides.at(i) = prod;
        prod *= new_dims.at(i);
    }

    std::vector<int> new_index(num_dims);
    for(std::size_t i=0; i<new_num_elem; i++)
    {
        new_index = pos2idx(new_dims, new_strides, i);
        
        std::vector<int> old_idx(num_dims);
        for(std::size_t j=0; j<num_dims; j++)
        {
            old_idx.at(j) = (dims.at(j) == 1) ? 0 : new_index.at(j);
        }
        int old_pos = idx2pos(old_idx);
        new_arr.at(i) = arr->at(old_pos);
    }
    return Tensor<T>(new_arr, new_dims);
}

// Copy all data to new tensor instance
template <typename T>
Tensor<T> Tensor<T>::clone() const
{
    std::vector<std::shared_ptr<T>> new_arr;
    new_arr.resize(num_elem);
    // Copy the value but not the memory location
    for(std::size_t i=0; i<num_elem; i++)
    {
        new_arr.at(i) = std::shared_ptr<T>(new T(*arr->at(i)));
    }
    return Tensor<T>(new_arr, dims);
}

template <typename T>
std::vector<int> Tensor<T>::shape() const {return dims;}

template <typename T>
std::size_t Tensor<T>::size() const {return num_elem;}

// Get the value of a tensor scalar
template <typename T>
T Tensor<T>::value() const
{
    if(num_elem == 1) return *arr->at(0);
    else 
    {
        std::cerr << *this << "\n";
        throw std::runtime_error("Attempted to access value of a non-scalar tensor");
    }
}

template <typename T>
T Tensor<T>::norm() const
{
    T sq_sum = 0;
    for(std::size_t i=0; i<num_elem; i++)
    {
        sq_sum += std::pow(*arr->at(i), (T)2);
    }
    return std::sqrt(sq_sum);
}

template <typename T>
std::string Tensor<T>::shapeStr() const
{
    if(dims.empty())
    {
        return "(-)";
    }
    else
    {
        std::string shape = "(";
        for(int j=0; j<(int)num_dims-1; j++) {shape += std::to_string(dims.at(j)) + ",";}
        shape += std::to_string(dims.at(num_dims-1)) + ")";
        return shape;
    }
}

template <typename T>
Tensor<T> Tensor<T>::normalize() const
{
    T sum = 0;
    for(std::size_t i=0; i<num_elem; i++)
    {
        sum += (*arr->at(i))*(*arr->at(i));
    }
    T magnitude = std::sqrt(sum);
    if(magnitude < 1e-10)
    {
        std::cerr << "WARNING - Normalizing a tensor with extremely small magnitude\n";
    }

    std::vector<T> new_values(num_elem);
    for(std::size_t i=0; i<num_elem; i++)
    {
        new_values.at(i) = *arr->at(i) / magnitude;
    }
    return Tensor<T>(new_values, dims);
}

template <typename T>
Tensor<T> Tensor<T>::slice(std::string sliced_dim_str) const
{
    if(dims.size() == 0) throw std::runtime_error("Cannot slice a zero dimensional tensor");

    struct range
    {
        int min = 0;
        int max = 0;
    };
    std::vector<range> dim_range(num_dims);
    std::vector<int> new_dims;
    bool all_vals_processed = false;
    std::size_t cidx = 0;
    std::size_t dim_idx = 0;
    std::string current_val;
    bool is_range = false;
    std::string min_str,max_str;
    while(all_vals_processed == false)
    {
        if(dim_idx >= dims.size()) throw std::range_error("More slice elements than tensor dimensions");

        char c;
        // Once the last character has been processed, interpret remaining characters as if it was the end of a term
        if(cidx == sliced_dim_str.length()) 
        {
            c = ',';
            all_vals_processed = true;
        }
        else c = sliced_dim_str[cidx];
        switch(c)
        {
            case ':':
            {
                is_range = true;
                min_str = current_val;
                current_val.clear();
                break;
            } 
            case ',':
            {
                if(is_range)
                {
                    max_str = current_val;
                    int imin = (min_str.empty()) ? 0 : s2i(min_str);
                    int imax = (max_str.empty()) ? dims.at(dim_idx) : s2i(max_str);
                    dim_range.at(dim_idx).min = imin;
                    dim_range.at(dim_idx).max = imax;
                    new_dims.push_back(imax-imin);
                    min_str.clear();
                    max_str.clear();
                    is_range = false;
                }
                else
                {
                    int val = s2i(current_val);
                    dim_range.at(dim_idx).min = val;
                    dim_range.at(dim_idx).max = val;
                }
                if(dim_range.at(dim_idx).min < 0 || dim_range.at(dim_idx).max > dims.at(dim_idx)) throw std::out_of_range("Invalid value(s) for dimension " + std::to_string(dim_idx));
                dim_idx++;
                current_val.clear();
                break;
            }
            default: current_val += c;
        }
        cidx++;
    }
    if(dim_range.size() != dims.size()) throw std::runtime_error("Expected " + std::to_string(num_dims) + " terms in slice string but got " + std::to_string(dim_range.size()));

    std::vector<int> index(num_dims);
    for(std::size_t i=0; i<num_dims; i++)
    {
        index.at(i) = dim_range.at(i).min;
    }

    std::vector<std::shared_ptr<T>> new_arr;
    bool all_values_added = false;
    // Iterate through the new range for all indices, adding each value in the old array that's in range to the new one
    while(all_values_added == false)
    {
        std::size_t pos = idx2pos(index);
        new_arr.push_back(arr->at(pos));

        int carry = 1;
        for(int i=dims.size()-1; i>=0; i--)
        {
            if(carry == 0) break;
            // Index is static
            else if(dim_range.at(i).max == dim_range.at(i).min) continue;
            // Increment and check for overflow, continuing the carry if necessary
            else
            {
                index.at(i)++;
                if(index.at(i) >= dim_range.at(i).max) index.at(i) = dim_range.at(i).min;
                else carry = 0;
            }
        }
        if(carry == 1) all_values_added = true;
    }

    return Tensor<T>(new_arr, new_dims);
}

template <typename T>
std::vector<int> Tensor<T>::pos2idx(const std::vector<int>& _dims, const std::vector<int>& _stride, const int pos) const
{
    int num_idxs = _dims.size();
    std::vector<int> idx(num_idxs);

    int sec_size = vecProd(_dims);
    
    for(int i=0; i<num_idxs; i++)
    {
        idx.at(i) = std::floor((pos % sec_size)/ _stride.at(i));
        sec_size /= _dims.at(i);
    }
    return idx;
}
template <typename T>
std::vector<int> Tensor<T>::pos2idx(const int pos) const
{
    int num_idxs = dims.size();
    std::vector<int> idx(num_idxs);

    int sec_size = num_elem;
    
    for(int i=0; i<num_idxs; i++)
    {
        idx.at(i) = std::floor((pos % sec_size)/ strides.at(i));
        sec_size /= dims.at(i);
    }
    return idx;
}

template <typename T>
int Tensor<T>::idx2pos(const std::vector<int>& _stride, const std::vector<int>& idx) const
{
    int num_idxs = dims.size();
    int pos = 0;

    for(int i=0; i<num_idxs; i++)
    {
        pos += idx.at(i) * _stride.at(i);
    }
    return pos;
}
template <typename T>
int Tensor<T>::idx2pos(const std::vector<int>& idx) const
{
    int num_idxs = dims.size();
    int pos = 0;

    for(int i=0; i<num_idxs; i++)
    {
        pos += idx.at(i) * strides.at(i);
    }
    return pos;
}

/** Swap the order of dimensions, swapping elements as well. 
 * Does not just rearrange percieved dimensions like with view. 
 * The elements of the returned tensor share the same memory locations as the original.
 * @param t Tensor to permute
 * @param dims_ord Order of swapped dimensions, specified by index.
 */
template <typename T> 
Tensor<T> Tensor<T>::permute(const std::vector<int>& dims_ord) const
{
    std::vector<std::shared_ptr<T>> new_arr(num_elem);
 
    if(dims_ord.size() != dims.size()) throw std::invalid_argument("Must have the same number of permuted dimensions as original dimensions");

    // Make sure all dimensions are accounted for
    int expected_idx_sum = ((num_dims-1)*num_dims)/2; // sum of consecutive values 0 -> dims.size()-1
    int actual_idx_sum = 0;
    for(std::size_t i=0; i<num_dims; i++)
    {
        int idx = dims_ord.at(i);
        if(idx < 0 || idx >= (int)num_dims) throw std::invalid_argument("Permute dimension " + std::to_string(i) + " is out of bounds");
        actual_idx_sum += idx;
    }
    // Since no index values are out of range, this will be equal when all indices are present in dims_ord, regardless of order
    if(expected_idx_sum != actual_idx_sum) throw std::invalid_argument("All original dimensions must be included in permutation");

    // Swap the dimensions
    std::vector<int> new_dims(num_dims);
    for(std::size_t i=0; i<num_dims; i++) { new_dims.at(i) = dims.at(dims_ord.at(i)); }

    // For each dimension, calculate the product of lower dimensions
    std::vector<int> old_dprod(num_dims);
    std::vector<int> new_dprod(num_dims);
    for(std::size_t i=0; i<num_dims; i++) 
    { 
        old_dprod.at(i) = vecProd(dims, (int)i+1, dims.size()); 
        new_dprod.at(i) = vecProd(new_dims, (int)i+1, new_dims.size());
    }

    std::vector<int> old_idx(num_dims);
    std::vector<int> new_idx(num_dims);
    int new_pos;
    for(std::size_t i=0; i<num_elem; i++)
    {
        old_idx = pos2idx((int)i);

        // Assemble new indices according to the swapped dimension order in dims_ord
        for(std::size_t j=0; j<num_dims; j++) { new_idx.at(j) = old_idx.at(dims_ord.at(j)); }

        // Get the position of the new value to swap with from indices
        new_pos = idx2pos(new_dprod, new_idx);
        
        new_arr.at(new_pos) = arr->at(i);
    }

    return Tensor<T>(new_arr, new_dims);
}

template <typename T>
Tensor<T> Tensor<T>::operator[](int idx) const
{
    // Get the size of the sub-section slice - eg product of all dimensions besides the first
    int sub_dims_prod = vecProd(dims, 1, dims.size());

    assert(dims.size() > 0);
    assert(idx < dims.at(0));

    // Get starting and ending locations in parent tensor's 1D array
    int start = idx*sub_dims_prod;
    int end = start + sub_dims_prod;

    // Get vector of pointers to sub-section elements
    std::vector<std::shared_ptr<T>> sub_sec = vecSlice(*arr, start, end);

    // Copy sub-section dimensions (parent tensor's dimensions except the first)
    std::vector<int> sub_dims = vecSlice(dims, 1, dims.size());

    // Assemble sub-tensor - elements point to the same values in the parent tensor
    return Tensor<T>(sub_sec, sub_dims);
}

template <typename T>
Tensor<T>& Tensor<T>::operator=(const Tensor<T>& tensor)
{
    // Avoid self-assignment
    if(this != &tensor)
    {
        if(num_elem != tensor.num_elem) throw std::invalid_argument("Attempted to equate a tensor of size " + this->shapeStr() + " to " + tensor.shapeStr());
        dims = tensor.dims;
        num_dims = tensor.num_dims;
        num_elem = tensor.num_elem;
        strides = tensor.strides;

        // Copy both memory location and value
        for(std::size_t i=0; i<tensor.num_elem; i++)
        {
            *arr->at(i) = *tensor.arr->at(i);
        }
    }
    return *this;
}

template <typename T>
Tensor<T>& Tensor<T>::operator=(const T& value)
{
    if(num_elem != 1) throw std::runtime_error("Cannot assign a value to tensor with more than one element");
    
    *arr->at(0) = value;
    return *this;
}

// Element-wise subtraction
template <typename T>
Tensor<T> Tensor<T>::operator-(const Tensor<T>& tensor) const
{
    if(tensor.dims != dims) throw std::logic_error("Attempted to subtract tensors of differing sizes");
    
    std::vector<T> new_arr(num_elem);
    for(std::size_t i=0; i<num_elem; i++)
    {
        T this_val = *arr->at(i);
        T that_val = *tensor.arr->at(i);
        T result = this_val - that_val;
        new_arr.at(i) = result;
        //new_arr.at(i) = *arr->at(i) - *tensor.arr->at(i);
    }

    return Tensor<T>(new_arr, dims);
}

// Element-wise addition
template <typename T>
Tensor<T> Tensor<T>::operator+(const Tensor<T>& tensor) const
{
    if(tensor.dims != dims) throw std::logic_error("Attempted to subtract tensors of differing sizes");
    
    std::vector<T> new_arr(num_elem);
    for(std::size_t i=0; i<num_elem; i++)
    {
        new_arr.at(i) = *arr->at(i) + *tensor.arr->at(i);
    }

    return Tensor<T>(new_arr, dims);
}

template <typename T>
Tensor<T> Tensor<T>::operator*(const Tensor<T>& tensor) const
{
    if(tensor.dims != dims) throw std::logic_error("Attempted to multiply tensors of differing sizes");
    
    std::vector<T> new_arr(num_elem);
    for(std::size_t i=0; i<num_elem; i++)
    {
        new_arr.at(i) = *arr->at(i) * *tensor.arr->at(i);
    }

    return Tensor<T>(new_arr, dims);
}

template <typename T>
Tensor<T> Tensor<T>::operator*(const T& value) const
{
    std::vector<T> new_arr(num_elem);
    for(std::size_t i=0; i<num_elem; i++)
    {
        new_arr.at(i) = *arr->at(i) * value;
    }

    return Tensor<T>(new_arr, dims);
}

template <typename T>
Tensor<T> Tensor<T>::operator/(const Tensor<T>& tensor) const
{
    if(tensor.dims != dims) throw std::logic_error("Attempted to divide tensors of differing sizes");
    
    std::vector<T> new_arr(num_elem);
    for(std::size_t i=0; i<num_elem; i++)
    {
        new_arr.at(i) = *arr->at(i) / *tensor.arr->at(i);
    }

    return Tensor<T>(new_arr, dims);
}

template <typename T>
Tensor<T> Tensor<T>::operator/(const T& value) const
{
    if(value == 0) throw std::invalid_argument("Attempted to divide a tensor by zero");

    std::vector<T> new_arr(num_elem);
    for(std::size_t i=0; i<num_elem; i++)
    {
        new_arr.at(i) = *arr->at(i) / value;
    }

    return Tensor<T>(new_arr, dims);
}

template <typename t>
bool operator==(const Tensor<t>& t1, const Tensor<t>& t2)
{
    bool equal = true;
    if(t1.num_elem != t2.num_elem) equal = false;
    else
    {
        for(int i=0; i<t1.num_elem; i++)
        {
            if(*t1.arr->at(i) != *t2.arr->at(i))
            {
                equal = false;
                break;
            }
        }
    }
    return equal;
}

template <typename T>
std::ostream& operator<<(std::ostream& stream, const Tensor<T>& t)
{
    //stream << std::fixed << std::setprecision(10);
    return stream << "<{Tensor<" << typeid(T).name() << ">" << t.shapeStr() << "}>\n" << t.print(t.dims, t.dims.size(), t.num_elem, t.arr->data()) << "\n";
}

template <typename T>
std::string Tensor<T>::print(const std::vector<int>& dims, int max_dims, int arr_len, std::shared_ptr<T> * arr) const
{
    // Short circut for zero dimensional tensors (scalars)
    if(dims.empty())
    {
        assert(arr_len == 1);
        return "(" + std::to_string(*arr[0]) + ")";
    }

    std::string line = "[";
    int num_elems = dims.at(0);

    if(dims.size() == 1)
    // Smallest division
    {
        for(int i=0; i<arr_len; i++)
        {
            if(arr_len < PRINT_THRESHOLD || (arr_len > PRINT_THRESHOLD && (i<PRINT_THRESHOLD/2 || i> num_elems-(PRINT_THRESHOLD/2)-1)))
            {
                std::ostringstream oss;
                oss << std::fixed << std::setprecision(DECIMAL_PRECISION) << *arr[i];
                line += oss.str();
                if(i != arr_len - 1) line += ", ";
            }
            else if(arr_len > PRINT_THRESHOLD && i == PRINT_THRESHOLD/2+1) line += "... ";
        }
        line += "]";
        return line;
    }
    else
    // Can still be divided
    {
        // Length of each slice of the array
        int slice_len = arr_len/ dims.at(0);
        // Get the dimensions of each slice - current dimensions excluding the first
        std::vector<int> dims_slice = vecSlice(dims, 1, dims.size());
        for(int i=0; i<num_elems; i++)
        {
            // For tensors with a large number of elements only print a limited amount
            if(num_elems < PRINT_THRESHOLD || (num_elems > PRINT_THRESHOLD && (i<PRINT_THRESHOLD/2 || i> num_elems-(PRINT_THRESHOLD/2)-1)))
            {
                // Slice's starting position in data array
                int start = i*slice_len;
                std::string slice = print(dims_slice, max_dims, slice_len, arr + start);
                if(i != 0)
                // Pad the start of the string to align columns
                {
                    int pad_size = max_dims-dims.size() + 1;
                    for(int p=0; p<pad_size; p++) slice.insert(0," ");
                }
                line += slice;
                if(i != num_elems - 1) 
                {
                    line += ",\n";
                    if(dims.size() >2) line += "\n";
                }
            }
            else if(num_elems > PRINT_THRESHOLD && i==PRINT_THRESHOLD/2+1) line += "...\n";
        }
        line += "]";
        return line;
    }
}

// }}=============================== External tensor operations ==============================={{

template <typename T> 
Tensor<T> einsum(std::string eq_str, const std::vector<std::reference_wrapper<const Tensor<T>>>& tensors)
{
    std::vector<std::string> input_indices; // index strings for each term
    std::string output_indices; // output index string
    std::map<char, int> size_map; // map of char index signifiers to dimension size
    std::vector<char> unique_indices; // all unique indices sorted in alphabetical order
    
    // Parse equation string
    std::string input_eq;
    std::size_t end_input = eq_str.find("->");
    // No ouput equation specified - implicitly assume no output indices
    if(end_input == std::string::npos) input_eq = eq_str;
    else 
    {
        input_eq = eq_str.substr(0, end_input);
        output_indices = eq_str.substr(end_input + 2);
    }
    std::size_t start = 0; std::size_t end = 0;
    while((end = input_eq.find(",", start)) != std::string::npos)
    {
        input_indices.push_back(input_eq.substr(start, end-start));
        start = end + 1;
    }
    input_indices.push_back(input_eq.substr(start));

    // Map all unique char index signifiers to dimension sizes
    assert(input_indices.size() == tensors.size());
    for(std::size_t i=0; i<input_indices.size(); i++)
    {
        std::string term_str = input_indices.at(i);
        if(tensors.at(i).get().dims.size() != term_str.length()) throw std::invalid_argument("Expected " + std::to_string(tensors.at(i).get().dims.size()) + " term indices for einsum tensor " + std::to_string(i) + " but got " + std::to_string(term_str.length()));
        for(std::size_t j=0; j<term_str.length(); j++)
        {
            char idx = term_str[j];
            auto found = size_map.find(idx);
            int dim_size = tensors.at(i).get().dims.at(j);
            
            if(found == size_map.end()) size_map.insert({idx, dim_size});
            else assert(size_map.at(idx) == dim_size);
        }
    }

    // Create output tensor of final dimensions
    std::vector<int> new_dims;
    for(std::size_t i=0; i<output_indices.length(); i++)
    {
        int dim_size = size_map.at(output_indices[i]);
        new_dims.push_back(dim_size);
    }
    Tensor<T> output_tensor(new_dims);

    // Create a char signifier to index map to track indices for all dimensions
    std::map<char, int> idx_map = size_map;
    for(auto& i : idx_map) {i.second = 0; };

    for(auto& i : idx_map) unique_indices.push_back(i.first);

    std::vector<T> comp(output_tensor.num_elem);

    bool calculation_complete = false;
    while(calculation_complete == false)
    {
        // Get the product of all tensor values for the current index
        T prod = 1;
        for(std::size_t i=0; i<tensors.size(); i++)
        {
            std::vector<int> idx; // Value of the indices for the current tensor
            for(char c : input_indices.at(i)) idx.push_back(idx_map.at(c));
            int pos = tensors.at(i).get().idx2pos(idx);
            if((std::size_t)pos >= tensors.at(i).get().num_elem) 
            {
                throw std::out_of_range("Einsum attempted to access an invalid element [" + std::to_string(pos) + "] at index [" + vecStr(idx) + "] of input tensor [" + std::to_string(i) + "]");
            }
            prod *= *tensors.at(i).get().arr->at(pos); // Multiply the product by the value of the current tensor at the current indices
        }

        // Add the product to the corresponding value on the output tensor
        std::vector<int> out_idx;
        for(char c: output_indices) out_idx.push_back(idx_map.at(c));
        int pos = output_tensor.idx2pos(out_idx);
        if((std::size_t)pos >= output_tensor.num_elem) 
        {
            throw std::out_of_range("Einsum attempted to access an invalid element [" + std::to_string(pos) + "] of output tensor");
        }
        //*output_tensor.arr->at(pos) += prod;
        double y = prod - comp.at(pos);
        double t = *output_tensor.arr->at(pos) + y;
        comp.at(pos) = (t - *output_tensor.arr->at(pos)) - y;
        *output_tensor.arr->at(pos) = t;

        // Calculate new indices
        int carry = 1;
        for(int i=idx_map.size()-1; i>=0; i--)
        {
            // Previous index did not overflow, carry is complete
            if(carry == 0) break;

            // Increment current index
            char current_char_idx = unique_indices.at(i);
            idx_map[current_char_idx]++;

            // Check if current index has overflowed
            if(idx_map[current_char_idx] == size_map[current_char_idx]) idx_map[current_char_idx] = 0;
            else carry = 0;
        }
        // When final index overflows, the calculation is complete
        if(carry == 1) 
        {
            calculation_complete = true;
        }
    }
    
    return output_tensor;
}

template <typename T> 
Tensor<T> cross(const Tensor<T>& t1, const Tensor<T>& t2)
{
    if(t1.num_elem != 3 || t2.num_elem != 3) throw std::invalid_argument("Cross product tensors must have three elements");

    std::vector<T> new_arr =
    {
        (*t1.arr->at(1))*(*t2.arr->at(2)) - (*t2.arr->at(1))*(*t1.arr->at(2)),
        (*t1.arr->at(2))*(*t2.arr->at(0)) - (*t2.arr->at(2))*(*t1.arr->at(0)),
        (*t1.arr->at(0))*(*t2.arr->at(1)) - (*t2.arr->at(0))*(*t1.arr->at(1))
    };

    return Tensor<T>(new_arr, t1.dims);
}

template <typename T> 
T dot(const Tensor<T>& t1, const Tensor<T>& t2)
{
    if(t1.num_elem != t2.num_elem) throw std::invalid_argument("Dot product tensors must have the same number of elements");

    T value = 0;
    for(std::size_t i=0; i<t1.num_elem; i++)
    {
        value += (*t1.arr->at(i)) * (*t2.arr->at(i));
    }
    return value;
}

template <typename T> 
Tensor<T> identity(int n)
{
    if(n <= 0) throw std::invalid_argument("The identity matrix must be rank one or greater");
    Tensor<T> new_tensor(std::vector<int>{n, n});
    for(int i=0; i<n; i++)
    {
        int pos = new_tensor.idx2pos(std::vector<int>{i,i});
        *new_tensor.arr->at(pos) = 1;
    }
    return new_tensor;
}

template <typename T> 
Tensor<T> cat(const std::vector<std::reference_wrapper<const Tensor<T>>>& tensors, int dim)
{
    if(tensors.size() < 1) throw std::invalid_argument("Concatenated tensor list must contain at least one tensor");
    if(dim < 0) throw std::invalid_argument("Concatenation dimension must be greater than zero");

    int expanded_dim_total = 0;
    for(std::size_t i=0; i<tensors.size(); i++)
    {
        //int num_dims_i = (int)(tensors.at(i).get().num_dims);
        if(dim >= (int)(tensors.at(i).get().num_dims)) throw std::invalid_argument("Concatenation dimension is greater than the number of tensor dimensions");
        if(i != tensors.size()-1)
        {
            if(tensors.at(i).get().num_dims != tensors.at(i+1).get().num_dims) throw std::invalid_argument("All concatenated tensors must have the same number of dimensions");
            for(std::size_t j=0; j<tensors.at(i).get().num_dims; j++)
            {
                if((int)j == dim) continue;
                
                if(tensors.at(i).get().dims.at(j) != tensors.at(i+1).get().dims.at(j)) throw std::runtime_error("All dimensions aside from the concatenation dimension must be equal");
            }
        }
        expanded_dim_total += tensors.at(i).get().dims.at(dim);
    }

    std::vector<int> new_dims = tensors.at(0).get().dims;
    new_dims.at(dim) = expanded_dim_total;

    std::vector<T> new_arr;

    bool all_values_processed = false;

    int tensor_idx = 0;
    const Tensor<T>* current_tensor = &tensors.at(tensor_idx).get();
    
    std::size_t idx_size = current_tensor->dims.size();
    std::vector<int> indices(idx_size);
    std::vector<int> curr_tensor_idx(idx_size);
    while(all_values_processed == false)
    {
        int pos = current_tensor->idx2pos(curr_tensor_idx);
        new_arr.push_back(*current_tensor->arr->at(pos));

        int carry = 1;
        for(int i=(int)new_dims.size()-1; i>=0; i--)
        {
            if(carry == 0) break;
            indices.at(i)++;
            if(indices.at(i) >= new_dims.at(i)) indices.at(i) = 0;
            else carry = 0;

            if(i==dim)
            {
                if(++curr_tensor_idx.at(i) >= current_tensor->dims.at(i))
                {
                    curr_tensor_idx.at(i) = 0;
                    ++tensor_idx %= tensors.size();
                    current_tensor = &tensors.at(tensor_idx).get();
                }
            }
            else curr_tensor_idx.at(i) = indices.at(i);
        }
        if(carry == 1) all_values_processed = true;
    }
    return Tensor<T>(new_arr, new_dims);
}

#endif
