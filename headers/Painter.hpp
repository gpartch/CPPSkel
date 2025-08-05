#ifndef PAINTER_HPP
#define PAINTER_HPP

#include <QOpenGLFunctions>

#include "Tensor.hpp"
#include "Medium.hpp"

// TODO Figure out how to make the tensors such that all elements are in consecutive memory positions so that this struct isn't necessary
    struct vec3 
    {
        double x,y,z;
        vec3() {x=y=z=0;}
    };
    struct rgba 
    {
        unsigned char r,g,b,a;
        rgba(unsigned char _r, unsigned char _g, unsigned char _b, unsigned char _a) : r(_r), g(_g), b(_b), a(_a) {}
        rgba() {r=g=b=a=255;}
    };
    struct vertex
    {
        vec3 coords;    // Vertex coordinates
        vec3 norm;      // Normal vector
        rgba color;     // RGBA color
    };
    struct element 
    {
        uint32_t a,b,c;
        element() {a=b=c=0;}
    };

class Painter : protected QOpenGLFunctions
{
    public:
        Painter(const Tensor<double>& _vertices, const Tensor<int>& _elements);

        void paint(Medium med);
        void update(const Tensor<double>& _vertices, const Tensor<int>& _elements);
        double getMaxDim();

    private:
        // Private helpers
        void initData(const Tensor<double>& _vertices, const Tensor<int>& _elements);

        // Data attributes
        std::size_t num_vertices;
        std::size_t num_elements;
        std::unique_ptr<vertex[]> vertices;
        std::unique_ptr<element[]> elements;
        unsigned int vbo, ebo;
};

#endif