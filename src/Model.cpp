#include "../headers/Model.hpp"

Model::Model(QWidget* parent) : QOpenGLWidget(parent), state(1, true) 
{
    Medium def;
    display_settings.emplace("default", def);
}

void Model::addObject(std::string key, const Tensor<double>& _vertices, const Tensor<int>& _elements)
{
    std::shared_ptr<Painter> new_painter = std::make_shared<Painter>(_vertices, _elements);
    double p_dim = new_painter->getMaxDim();
    if(p_dim > state.init_dim) state.init_dim = state.dim = p_dim;
    objects.emplace(key, new_painter);
    display_settings.emplace(key, Medium());
}

void Model::updateObject(std::string key, const Tensor<double>& _vertices, const Tensor<int>& _elements)
{
    try
    {
        std::shared_ptr<Painter>& obj = objects.at(key);
        obj->update(_vertices, _elements);
        update();
    }
    catch(std::out_of_range&){throw std::runtime_error("Attempted to update an object [" + key + "] that does not exist");}
}

void Model::setObjectVisibility(std::string key, bool _visible)
{
    try
    {
        display_settings.at(key).visible = _visible;
        update();
    }
    catch(std::out_of_range&){throw std::runtime_error("Attempted to update an object [" + key + "] that does not exist");}
}

void Model::initializeGL()
{
    initializeOpenGLFunctions();
    glEnable(GL_DEPTH_TEST);
    setMouseTracking(true);
    emit stateInitialized();
}
void Model::paintGL()
{
    glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);

    glLoadIdentity();

    glRotatef(state.pheta, 1,0,0);
    glRotatef(state.theta, 0,1,0);

    for(auto obj: objects) 
    {
        std::string id = obj.first;
        obj.second->paint(display_settings.at(id));
    }

    if(state.axes == true)
    {
        glDisable(GL_LIGHTING);
        glBegin(GL_LINES);
            glColor3f(1,0,0);   glVertex3f(0,0,0);   glVertex3f(1,0,0);
            glColor3f(0,1,0);   glVertex3f(0,0,0);   glVertex3f(0,1,0);
            glColor3f(0,0,1);   glVertex3f(0,0,0);   glVertex3f(0,0,1);
        glEnd();
        glEnable(GL_LIGHTING);
    }

    project();
    glFlush();
}
void Model::resizeGL(int w, int h)
{
    state.asp = (w && h) ? (double)w/h : 1;
    glViewport(0,0,w,h);
    project();
};
void Model::project()
{
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();

    if (state.asp > 1.0f)
        glOrtho(-state.dim*state.asp, +state.dim*state.asp, -state.dim, +state.dim, -3*state.dim, +3*state.dim);
    else
        glOrtho(-state.dim, +state.dim, -state.dim/state.asp, +state.dim/state.asp, -3*state.dim, +3*state.dim);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

void Model::mousePressEvent(QMouseEvent* e)
{
    state.mouse_pressed = true;
    state.mouse_pos = e->pos();
}
void Model::mouseReleaseEvent(QMouseEvent*)
{
    state.mouse_pressed = false;
}
void Model::mouseMoveEvent(QMouseEvent* e)
{
    if(state.mouse_pressed == true)
    {
        QPoint diff = e->pos() - state.mouse_pos;
        state.theta = (state.theta+diff.x())%360;
        state.pheta = (state.pheta+diff.y())%360;
        state.mouse_pos = e->pos();
        update();
    }
}
void Model::wheelEvent(QWheelEvent* w)
{
    if (!w->pixelDelta().isNull()) 
    {
        const double SENSETIVITY_MODIFIER = .001;
        state.dim /= 1.0 + w->pixelDelta().y() * SENSETIVITY_MODIFIER;

        if(state.dim < state.init_dim / state.MIN_DIM_FACTOR) state.dim = state.init_dim / state.MIN_DIM_FACTOR;
        else if(state.dim > state.init_dim * state.MAX_DIM_FACTOR) state.dim = state.init_dim * state.MAX_DIM_FACTOR;
        update();
    }
}