#ifndef SCENESTATE_HPP
#define SCENESTATE_HPP

#include <QPoint>

struct SceneState
{
    float dim;                      // Size of the view
    float init_dim;                 // Calculated initial size of the model
    const int MAX_DIM_FACTOR = 5;   // How many times the initial dimension the maximum dimension should be
    const int MIN_DIM_FACTOR = 10;  // How many times the initial dimension the minimum dimension should be
    float asp;                      // Window aspect ratio
    int theta, pheta;               // View angles
    bool axes;                      // Whether or not to show axes
    QPoint mouse_pos;               // Mouse position
    bool mouse_pressed;             // Whether the mouse has been pressed

    SceneState(float _dim, bool _axes)
    {
        dim = init_dim = _dim;
        asp = 1;
        theta = pheta = 0;
        axes = _axes;
        mouse_pressed = false;
    }
};

#endif