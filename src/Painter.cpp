#include "../headers/Painter.hpp"

Painter::Painter(const Tensor<double>& _vertices, const Tensor<int>& _elements)
{
    num_vertices = 0;
    num_elements = 0;
    vertices = nullptr;
    elements = nullptr;
    vbo = 0; 
    ebo = 0;

    initializeOpenGLFunctions();

    initData(_vertices, _elements);

    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, num_vertices*sizeof(vertex), vertices.get(), GL_STATIC_DRAW);

    glGenBuffers(1, &ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, num_elements*sizeof(element), elements.get(), GL_STATIC_DRAW);
}

void Painter::initData(const Tensor<double>& _vertices, const Tensor<int>& _elements)
{
    // _vertices should be a Vx3 tensor
    std::vector<int> v_shape = _vertices.shape();
    if(v_shape.size() != 2) throw std::invalid_argument("Expected a vertex tensor of rank 2 but got " + std::to_string(v_shape.size()));
    else if(v_shape.at(1) != 3) throw std::invalid_argument("Expected a vertex tensor of dimension (Vx3) but got (Vx" + std::to_string(v_shape.at(1)) + ")");

    // _elements should be an Ex3 tensor
    std::vector<int> e_shape = _elements.shape();
    if(e_shape.size() != 2) throw std::invalid_argument("Expected an element tensor of rank 2 but got " + std::to_string(e_shape.size()));
    else if(e_shape.at(1) != 3) throw std::invalid_argument("Expected an element tensor of dimension (Ex3) but got (Ex" + std::to_string(e_shape.at(1)) + ")");

    num_vertices = v_shape.at(0);
    num_elements = e_shape.at(0);

    vertices.reset(); vertices = std::make_unique<vertex[]>(num_vertices);
    elements.reset(); elements = std::make_unique<element[]>(num_elements);
 
    // Read in vertices
    for(std::size_t i=0; i<num_vertices; i++)
    {
        vertices[i].coords.x = _vertices[i][0].value();
        vertices[i].coords.y = _vertices[i][1].value();
        vertices[i].coords.z = _vertices[i][2].value();
    }

    // Read in elements
    for(std::size_t i=0; i<num_elements; i++)
    {
        elements[i].a = _elements[i][0].value();
        elements[i].b = _elements[i][1].value();
        elements[i].c = _elements[i][2].value();

        // Calculate normals
        Tensor<double> nvec = cross
            (
                (_vertices[elements[i].b].view(std::vector{3,1}) - _vertices[elements[i].a].view(std::vector{3,1})),
                (_vertices[elements[i].c].view(std::vector{3,1}) - _vertices[elements[i].b].view(std::vector{3,1}))
            );
        
        // TODO Think about whether or not to make cross prod function return a rank 1 tensor instead of rank 2 to make this less bulky
        vertices[elements[i].a].norm.x += nvec[0][0].value();
        vertices[elements[i].a].norm.y += nvec[1][0].value();
        vertices[elements[i].a].norm.z += nvec[2][0].value();

        vertices[elements[i].b].norm.x += nvec[0][0].value();
        vertices[elements[i].b].norm.y += nvec[1][0].value();
        vertices[elements[i].b].norm.z += nvec[2][0].value();

        vertices[elements[i].c].norm.x += nvec[0][0].value();
        vertices[elements[i].c].norm.y += nvec[1][0].value();
        vertices[elements[i].c].norm.z += nvec[2][0].value();
    }

    // Normalize normal vectors
    for(std::size_t i=0; i<num_vertices; i++)
    {
        double magnitude = std::sqrt
            (
                std::pow(vertices[i].norm.x, 2) +
                std::pow(vertices[i].norm.y, 2) +
                std::pow(vertices[i].norm.z, 2)
            );
        
        vertices[i].norm.x /= magnitude;
        vertices[i].norm.y /= magnitude;
        vertices[i].norm.z /= magnitude;
    }
}

void Painter::paint(Medium med)
{
    if(med.visible == false) return;

    glPushMatrix();

    // Bind vertex buffer
    glBindBuffer(GL_ARRAY_BUFFER, vbo);

    // Vertices
    glVertexPointer(3, GL_DOUBLE, sizeof(vertex), (void*)0);
    glEnableClientState(GL_VERTEX_ARRAY);

    // Normals
    glNormalPointer(GL_DOUBLE, sizeof(vertex), (void*)(sizeof(vec3)));
    glEnableClientState(GL_NORMAL_ARRAY);

    // Color
    glColorPointer(4, GL_UNSIGNED_BYTE, sizeof(vertex), (void*)(sizeof(vec3)*2));
    glEnableClientState(GL_COLOR_ARRAY);

    // Bind element buffer
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);

    glEnable(GL_NORMALIZE);
    glEnable(GL_LIGHTING);
    glEnable(GL_COLOR_MATERIAL);
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE);

    // Lighting
    glEnable(GL_LIGHT0);
    float Emission[]  = {0.0,0.0,0.0,1.0};
    float Ambient[]   = {0.05, 0.05, 0.05, 1.0};
    float Specular[]  = {1.0,1.0,1.0,1.0};
    float Diffuse[]   = {1.0,1.0,1.0,1.0};
    float Position[]  = {1.0,1.0,1.0,0.0};
    float Shinyness[] = {16};
    glLightfv(GL_LIGHT0,GL_AMBIENT ,Ambient);
    glLightfv(GL_LIGHT0,GL_DIFFUSE ,Diffuse);
    glLightfv(GL_LIGHT0,GL_SPECULAR,Specular);
    glLightfv(GL_LIGHT0,GL_POSITION,Position);
    glMaterialfv(GL_FRONT_AND_BACK,GL_SHININESS,Shinyness);
    glMaterialfv(GL_FRONT_AND_BACK,GL_AMBIENT,Diffuse);
    glMaterialfv(GL_FRONT_AND_BACK,GL_DIFFUSE,Diffuse);
    glMaterialfv(GL_FRONT_AND_BACK,GL_SPECULAR,Specular);
    glMaterialfv(GL_FRONT_AND_BACK,GL_EMISSION,Emission);

    // Draw model
    glDrawElements(med.primitive, 3*num_elements, GL_UNSIGNED_INT, (void*)0);

    // Unbind buffers
    glBindBuffer(GL_ARRAY_BUFFER,0);
    glDisableClientState(GL_VERTEX_ARRAY);
    glDisableClientState(GL_NORMAL_ARRAY);
    glDisableClientState(GL_COLOR_ARRAY);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER,0);

    glPopMatrix();
}

void Painter::update(const Tensor<double>& _vertices, const Tensor<int>& _elements)
{
    // Recalculate values
    initData(_vertices, _elements);

    // Delete old buffers
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ebo);
    
    // Generate new buffers
    glGenBuffers(1, &vbo);
    glGenBuffers(1, &ebo);
    
    // Update vertex buffer
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, num_vertices*sizeof(vertex), vertices.get(), GL_STATIC_DRAW);
    
    // Update element buffer
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, num_elements*sizeof(element), elements.get(), GL_STATIC_DRAW);
}

double Painter::getMaxDim()
{
    // Calculate the largest dimension of the object
    vec3 min, max;
    for(std::size_t i=0; i<num_vertices; i++)
    {
        if(vertices[i].coords.x < min.x) min.x = vertices[i].coords.x;
        if(vertices[i].coords.y < min.y) min.y = vertices[i].coords.y;
        if(vertices[i].coords.z < min.z) min.z = vertices[i].coords.z;

        if(vertices[i].coords.x > max.x) max.x = vertices[i].coords.x;
        if(vertices[i].coords.y > max.y) max.y = vertices[i].coords.y;
        if(vertices[i].coords.z > max.z) max.z = vertices[i].coords.z;
    }
    double xdiff = max.x - min.x;
    double ydiff = max.y - min.y;
    double zdiff = max.z - min.z;

    double max_dim = std::max({xdiff, ydiff, zdiff});

    return max_dim;
}