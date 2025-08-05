#ifndef MODEL_HPP
#define MODEL_HPP

#include <unordered_map>

#include <QOpenGLWidget>
#include <QOpenGLFunctions>
#include <QMouseEvent>
#include <QWheelEvent>
#include <QDebug>

#include "Tensor.hpp"
#include "Painter.hpp"
#include "SceneState.hpp"
#include "Medium.hpp"

class Model : public QOpenGLWidget, protected QOpenGLFunctions
{
    Q_OBJECT
    public:
        Model(QWidget* parent = nullptr);

        void addObject(std::string key, const Tensor<double>& _vertices, const Tensor<int>& _elements);
        void setObjectVisibility(std::string key, bool _visible);
        void updateObject(std::string key, const Tensor<double>& _vertices, const Tensor<int>& _elements);
        

        QSize sizeHint() const override {return QSize(800,800);}

        void initializeGL() override;
        void paintGL() override;
        void resizeGL(int w, int h) override;
        void project();

        void mousePressEvent(QMouseEvent* e) override;
        void mouseReleaseEvent(QMouseEvent* e) override;
        void mouseMoveEvent(QMouseEvent* e) override;
        void wheelEvent(QWheelEvent* w) override;

    private:
        //std::vector<std::shared_ptr<Painter>> objects;
        std::unordered_map<std::string, std::shared_ptr<Painter>> objects;
        std::unordered_map<std::string, Medium> display_settings;
        SceneState state;

    public slots:
        

    signals:
        void stateInitialized();
};

#endif

