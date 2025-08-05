CONFIG += console c++17
            
TARGET = cpp_skel

SOURCES += \
    src/SkelParser.cpp \
    src/Utilities.cpp \
    src/Skel.cpp \
    src/Model.cpp \
    src/Painter.cpp \
    src/Viewer.cpp \
    src/CPP_Skel.cpp

HEADERS += \
    headers/Tensor.hpp \
    headers/SkelParser.hpp \
    headers/Utilities.hpp \
    headers/Joint.hpp \
    headers/Skel.hpp \
    headers/SceneState.hpp \
    headers/Medium.hpp \
    headers/Model.hpp \
    headers/Painter.hpp \
    headers/Viewer.hpp

QT += gui widgets opengl openglwidgets
