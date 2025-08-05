#ifndef VIEWER_HPP
#define VIEWER_HPP

#include <memory>

#include <QApplication>
#include <QMainWindow>
#include <QDockWidget>
#include <QGridLayout>
#include <QGroupBox>
#include <QButtonGroup>
#include <QPushButton>
#include <QLabel>
#include <QComboBox>
#include <QStringList>
#include <QDoubleSpinBox>
#include <QAbstractItemView>

#include "Model.hpp"
#include "Painter.hpp"
#include "Skel.hpp"

class Viewer : public QMainWindow
{
    Q_OBJECT
    public:
        Viewer();

    private:
        std::unique_ptr<Model> model;
        std::unique_ptr<Skel> skel;
        
        QComboBox* pose_params;
        QDoubleSpinBox* pose_param_val;
        std::vector<QDoubleSpinBox*> shape_spin_boxes;
        QLabel* param_range;

        const double SHAPE_MIN = -2;
        const double SHAPE_MAX = 2;
};

#endif