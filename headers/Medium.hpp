#ifndef MEDIUM_HPP
#define MEDIUM_HPP

#include <QOpenGLFunctions>

struct Medium
{
    bool visible;
    GLenum primitive;

    Medium(){visible=true; primitive=GL_TRIANGLES;}
};

#endif