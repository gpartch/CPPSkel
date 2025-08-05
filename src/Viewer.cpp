#include "../headers/Viewer.hpp"

Viewer::Viewer()
{
    setWindowTitle("CPP Skel");

    model = std::make_unique<Model>(this);
    setCentralWidget(model.get());
    setMinimumHeight(600);
    setMinimumWidth(600);
    // Retrieve data file locations and pass to model
    std::string m_file = qApp->arguments().at(1).toStdString();
    std::string f_file = qApp->arguments().at(2).toStdString();
    char initial_gender = qApp->arguments().at(3).toStdString()[0];
    if(initial_gender != 'm' && initial_gender != 'f') throw std::invalid_argument("Gender must be male (m) or female (f)");
    skel = std::make_unique<Skel>(m_file, f_file, initial_gender, this);

    // Main menu
    QDockWidget* main_dock = new QDockWidget("Model", this);
    QWidget* main_menu = new QWidget(main_dock);
    QGridLayout* main_layout = new QGridLayout(main_menu);
    main_menu->setStyleSheet("QWidget { background-color: #262626; }");
    main_dock->setWidget(main_menu);
    main_dock->setMaximumWidth(400);
    main_dock->setAllowedAreas(Qt::LeftDockWidgetArea | Qt::RightDockWidgetArea);
    main_dock->setFeatures(main_dock->features() & ~QDockWidget::DockWidgetClosable);
    addDockWidget(Qt::RightDockWidgetArea, main_dock);
    main_menu->resize(400,400);
    main_layout->setRowStretch(10,100);

    // Model gender
    QGroupBox* genderbox = new QGroupBox("Gender", main_menu);
    QGridLayout* genderlay = new QGridLayout(genderbox);
    QButtonGroup* gender = new QButtonGroup(genderbox);
    gender->setExclusive(true);
    QPushButton* male = new QPushButton("Male", genderbox);       gender->addButton(male);    gender->setId(male, 109);
    QPushButton* female = new QPushButton("Female", genderbox);   gender->addButton(female);  gender->setId(female, 102);
    switch(initial_gender)
    {
        case 'm': {male->setChecked(true); break;}
        case 'f': {female->setChecked(true); break;}
    }
    genderlay->addWidget(male, 0,0);
    genderlay->addWidget(female, 0,1);
    genderbox->setLayout(genderlay);
    main_layout->addWidget(genderbox, 0,0);

    main_menu->setLayout(main_layout);

    // Skin menu
    QDockWidget* skin_dock = new QDockWidget("Skin", this);
    QWidget* skin_menu = new QWidget(skin_dock);
    QGridLayout* skin_layout = new QGridLayout(skin_menu);
    skin_menu->setStyleSheet("QWidget { background-color: #262626; }");
    skin_dock->setWidget(skin_menu);
    skin_dock->setMaximumWidth(400);
    skin_dock->setAllowedAreas(Qt::LeftDockWidgetArea | Qt::RightDockWidgetArea);
    skin_dock->setFeatures(main_dock->features() & ~QDockWidget::DockWidgetClosable);
    addDockWidget(Qt::RightDockWidgetArea, skin_dock);
    skin_menu->resize(400,400);
    skin_layout->setRowStretch(10,100);

    QPushButton* show_skin = new QPushButton("Show Skin", skin_menu);
    show_skin->setCheckable(true);
    show_skin->setChecked(true);
    skin_layout->addWidget(show_skin, 0,0);

    QGroupBox* shape_params_box = new QGroupBox("Shape Parameters",skin_menu);
    QGridLayout* shape_params_lay = new QGridLayout(shape_params_box);
    int num_shape_params = skel->getNumShapeParams();
    shape_spin_boxes = std::vector<QDoubleSpinBox*>(num_shape_params);
    for(int i=0; i<num_shape_params; i++)
    {
        std::string beta_str = "B" + std::to_string(i);
        QLabel* beta_label = new QLabel(QString::fromStdString(beta_str), skin_menu);

        shape_spin_boxes.at(i) = new QDoubleSpinBox(skin_menu);
        shape_spin_boxes.at(i)->setKeyboardTracking(false);
        shape_spin_boxes.at(i)->setMinimum(-9); // Set a minimum so the user can enter negative values

        shape_params_lay->addWidget(beta_label, i, 0);
        shape_params_lay->addWidget(shape_spin_boxes.at(i), i, 1);
    }
    shape_params_box->setLayout(shape_params_lay);
    skin_layout->addWidget(shape_params_box, 1,0);

    skin_menu->setLayout(skin_layout);
    
    //Skeleton menu
    QDockWidget* skeleton_dock = new QDockWidget("Skeleton", this);
    QWidget* skeleton_menu = new QWidget(skeleton_dock);
    QGridLayout* skeleton_layout = new QGridLayout(skeleton_menu);
    skeleton_menu->setStyleSheet("QWidget { background-color: #262626; }");
    skeleton_dock->setWidget(skeleton_menu);
    skeleton_dock->setMaximumWidth(400);
    skeleton_dock->setAllowedAreas(Qt::LeftDockWidgetArea | Qt::RightDockWidgetArea);
    skeleton_dock->setFeatures(main_dock->features() & ~QDockWidget::DockWidgetClosable);
    addDockWidget(Qt::RightDockWidgetArea, skeleton_dock);
    skeleton_menu->resize(400,400);
    skeleton_layout->setRowStretch(10, 100);

    QPushButton* show_skeleton = new QPushButton("Show Skeleton", skeleton_menu);
    show_skeleton->setCheckable(true);
    show_skeleton->setChecked(true);
    skeleton_layout->addWidget(show_skeleton, 0,0);

    QGroupBox* pparams_box = new QGroupBox("Pose Parameters", skeleton_menu);
    QGridLayout* pparams_lay = new QGridLayout(pparams_box);
    pose_params = new QComboBox(skeleton_menu);
    QStringList pose_params_list;
    pose_params_list << "pelvis_tilt"<<"pelvis_list"<<"pelvis_rotation"<<"hip_flexion_r"<<"hip_adduction_r"<<"hip_rotation_r"<<"knee_angle_r"<<"ankle_angle_r"<<"subtalar_angle_r"<<"mtp_angle_r"<<"hip_flexion_l"<<"hip_adduction_l"<<"hip_rotation_l"<<"knee_angle_l"<<"ankle_angle_l"<<"subtalar_angle_l"<<"mtp_angle_l"<<"lumbar_bending"<<"lumbar_extension"<<"lumbar_twist"<<"thorax_bending"<<"thorax_extension"<<"thorax_twist"<<"head_bending"<<"head_extension"<<"head_twist"<<"scapula_abduction_r"<<"scapula_elevation_r"<<"scapula_upward_rot_r"<<"shoulder_r_x"<<"shoulder_r_y"<<"shoulder_r_z"<<"elbow_flexion_r"<<"pro_sup_r"<<"wrist_flexion_r"<<"wrist_deviation_r"<<"scapula_abduction_l"<<"scapula_elevation_l"<<"scapula_upward_rot_l"<<"shoulder_l_x"<<"shoulder_l_y"<<"shoulder_l_z"<<"elbow_flexion_l"<<"pro_sup_l"<<"wrist_flexion_l"<<"wrist_deviation_l";
    pose_params->addItems(pose_params_list);
    QAbstractItemView* pparams_view = pose_params->view();
    pparams_view->setVerticalScrollBarPolicy(Qt::ScrollBarAsNeeded);
    pose_params->setMaxVisibleItems(10);
    pose_params->setCurrentIndex(0);
    pose_param_val = new QDoubleSpinBox(skeleton_menu);
    pose_param_val->setKeyboardTracking(false);
    pose_param_val->setMinimum(-7); // Make sure negative numbers up to approx -2pi can be entered
    param_range = new QLabel("Range: -1.570,1.570", skeleton_menu);
    pparams_lay->addWidget(pose_params, 0,0,1,3);
    pparams_lay->addWidget(param_range, 1,0,Qt::AlignLeft);
    pparams_lay->addWidget(pose_param_val, 1,2,Qt::AlignRight);
    pparams_box->setLayout(pparams_lay);
    skeleton_layout->addWidget(pparams_box, 1,0);

    skeleton_menu->setLayout(skeleton_layout);

    connect(model.get(), &Model::stateInitialized, this, [&](){
        model->addObject("skin", skel->skinVertices(), skel->skinElements());
        model->addObject("skeleton", skel->skeletonVertices(), skel->skeletonElements());
    });
    connect(skel.get(), &Skel::parametersChanged, this, [&](){
        model->updateObject("skin", skel->skinVertices(), skel->skinElements());
        model->updateObject("skeleton", skel->skeletonVertices(), skel->skeletonElements());
    });
    connect(gender, &QButtonGroup::idClicked, skel.get(), &Skel::changeGender);
    connect(show_skin, &QPushButton::clicked, model.get(), [&](bool click_val){
        model->setObjectVisibility("skin", click_val);
    });
    connect(show_skeleton, &QPushButton::clicked, model.get(), [&](bool click_val){
        model->setObjectVisibility("skeleton", click_val);
    });
    // Shape parameter values
    for(std::size_t i=0; i<shape_spin_boxes.size(); i++)
    {
        connect(shape_spin_boxes.at(i), &QDoubleSpinBox::valueChanged, skel.get(), [i, this](double val){
            if(val > SHAPE_MAX) val = SHAPE_MAX;
            else if(val < SHAPE_MIN) val = SHAPE_MIN;
            shape_spin_boxes.at(i)->setValue(val);
            skel->changeShapeParam(i, val);
        });
    }
    // Pose parameter names
    connect(pose_params, &QComboBox::currentTextChanged, skel.get(), [&](const QString &pose_name){

        int idx = pose_params->currentIndex();
        float pose_val = skel->getPoseValue(idx);

        std::pair<float, float> range = skel->getPoseLimits(pose_name.toStdString());
        pose_param_val->setValue((double)pose_val);
        pose_param_val->setMinimum(-7); // Make sure negative numbers up to approx -2pi can be entered

        const int PREC = 5;
        QString min = range.first < 0 ? QString::number(range.first).left(PREC+1) : QString::number(range.first).left(PREC);
        QString max = range.second < 0 ? QString::number(range.second).left(PREC+1) : QString::number(range.second).left(PREC);
        QString new_range_label = QString("Range: ") + min + QString(",") + max;
        param_range->setText(new_range_label);
    });
    // Pose parameter values
    connect(pose_param_val, &QDoubleSpinBox::valueChanged, skel.get(), [&](double val){
        std::pair<float, float> range = skel->getPoseLimits(pose_params->currentText().toStdString());

        if(val > range.second) val = range.second;
        else if(val < range.first) val = range.first;
        pose_param_val->setValue(val);

        int current_pidx = pose_params->currentIndex();
        skel->changePoseParam(current_pidx, (float)val);
    });
}