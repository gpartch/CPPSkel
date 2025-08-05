#include "../headers/Skel.hpp"

namespace
{
    bool floatEq(double a, double b, double epsilon = 0.001f) 
    {
        return std::fabs(a - b) < epsilon;
    }
}

Skel::Skel(std::string m_data_file, std::string f_data_file, char _gender, QObject* parent) : QObject(parent),
    male(m_data_file, 'm'), 
    female(f_data_file, 'f')
{
    setData(_gender);

    skin_v = nullptr;
    skin_f = nullptr;
    skeleton_v = nullptr;
    skeleton_f = nullptr;

    pose = std::make_shared<Tensor<double>>(std::vector<int>{NUM_POSE_PARAMS});
    shape = std::make_shared<Tensor<double>>(std::vector<int>{NUM_SHAPE_PARAMS});

    joints.push_back(std::make_unique<CustomJoint>(Tensor<double>(fv{0,0,1,1,0,0,0,1,0},iv{3,3}), Tensor<double>(fv{1,1,1},iv{3})));                  // 0 pelvis 
    joints.push_back(std::make_unique<CustomJoint>(Tensor<double>(fv{0,0,1,1,0,0,0,1,0},iv{3,3}), Tensor<double>(fv{1,1,1},iv{3})));                  // 1 femur_r 
    joints.push_back(std::make_unique<WalkerKnee>());                                                                                               // 2 tibia_r 
    joints.push_back(std::make_unique<PinJoint>(Tensor<double>(fv{0.175895, -0.105208, 0.0186622},iv{3})));                                          // 3 talus_r
    joints.push_back(std::make_unique<PinJoint>(Tensor<double>(fv{-1.76818999, 0.906223, 1.8196000},iv{3})));                                        // 4 calcn_r
    joints.push_back(std::make_unique<PinJoint>(Tensor<double>(fv{-3.141589999, 0.6199010, 0},iv{3})));                                              // 5 toes_r
    joints.push_back(std::make_unique<CustomJoint>(Tensor<double>(fv{0,0,1,1,0,0,0,1,0},iv{3,3}), Tensor<double>(fv{1,-1,-1},iv{3})));                // 6 femur_l 
    joints.push_back(std::make_unique<WalkerKnee>());                                                                                               // 7 tibia_l 
    joints.push_back(std::make_unique<PinJoint>(Tensor<double>(fv{0.175895, -0.105208, 0.0186622},iv{3})));                                          // 8 talus_l 
    joints.push_back(std::make_unique<PinJoint>(Tensor<double>(fv{1.768189999 ,-0.906223, 1.8196000},iv{3})));                                       // 9 calcn_l 
    joints.push_back(std::make_unique<PinJoint>(Tensor<double>(fv{-3.141589999, -0.6199010, 0},iv{3})));                                             // 10 toes_l 
    joints.push_back(std::make_unique<ConstCurveJoint>(Tensor<double>(fv{1,0,0,0,0,1,0,1,0},iv{3,3}), Tensor<double>(fv{1,1,1},iv{3})));              // 11 lumbar 
    joints.push_back(std::make_unique<ConstCurveJoint>(Tensor<double>(fv{1,0,0,0,0,1,0,1,0},iv{3,3}), Tensor<double>(fv{1,1,1},iv{3})));              // 12 thorax 
    joints.push_back(std::make_unique<ConstCurveJoint>(Tensor<double>(fv{1,0,0,0,0,1,0,1,0},iv{3,3}), Tensor<double>(fv{1,1,1},iv{3})));              // 13 head 
    joints.push_back(std::make_unique<EllipsoidJoint>(Tensor<double>(fv{0,1,0,0,0,1,1,0,0},iv{3,3}), Tensor<double>(fv{1,-1,-1},iv{3})));             // 14 scapula_r 
    joints.push_back(std::make_unique<CustomJoint>(Tensor<double>(fv{1,0,0,0,1,0,0,0,1},iv{3,3}), Tensor<double>(fv{1,1,1},iv{3})));                  // 15 humerus_r 
    joints.push_back(std::make_unique<CustomJoint>(Tensor<double>(fv{0.0494, 0.0366, 0.99810825},iv{1,3}), Tensor<double>(fv{1},iv{1,1})));           // 16 ulna_r 
    joints.push_back(std::make_unique<CustomJoint>(Tensor<double>(fv{-0.01716099, 0.99266564, -0.11966796},iv{1,3}), Tensor<double>(fv{1},iv{1,1}))); // 17 radius_r 
    joints.push_back(std::make_unique<CustomJoint>(Tensor<double>(fv{1,0,0,0,0,-1},iv{2,3}), Tensor<double>(fv{1,1},iv{2})));                         // 18 hand_r 
    joints.push_back(std::make_unique<EllipsoidJoint>(Tensor<double>(fv{0,1,0,0,0,1,1,0,0},iv{3,3}), Tensor<double>(fv{1,1,1},iv{3})));               // 19 scapula_l 
    joints.push_back(std::make_unique<CustomJoint>(Tensor<double>(fv{1,0,0,0,1,0,0,0,1},iv{3,3}), Tensor<double>(fv{1,1,1},iv{3})));                  // 20 humerus_l 
    joints.push_back(std::make_unique<CustomJoint>(Tensor<double>(fv{-0.0494, -0.0366, 0.99810825},iv{1,3}), Tensor<double>(fv{1},iv{1,1})));         // 21 ulna_l 
    joints.push_back(std::make_unique<CustomJoint>(Tensor<double>(fv{0.01716099, -0.99266564, -0.11966796},iv{1,3}), Tensor<double>(fv{1},iv{1,1}))); // 22 radius_l 
    joints.push_back(std::make_unique<CustomJoint>(Tensor<double>(fv{-1,0,0,0,0,-1},iv{2,3}), Tensor<double>(fv{1,1},iv{2})));                        // 23 hand_l

    skel_joints_name = 
    {
        "pelvis",       // 0
        "femur_r",      // 1
        "tibia_r",      // 2
        "talus_r",      // 3
        "calcn_r",      // 4
        "toes_r",       // 5
        "femur_l",      // 6
        "tibia_l",      // 7
        "talus_l",      // 8
        "calcn_l",      // 9
        "toes_l",       // 10
        "lumbar_body",  // 11
        "thorax",       // 12
        "head",         // 13
        "scapula_r",    // 14
        "humerus_r",    // 15
        "ulna_r",       // 16
        "radius_r",     // 17
        "hand_r",       // 18
        "scapula_l",    // 19
        "humerus_l",    // 20
        "ulna_l",       // 21
        "radius_l",     // 22
        "hand_l"        // 23
    };

    pose_param_names = 
    {
        "pelvis_tilt",          // 0 
        "pelvis_list",          // 1 
        "pelvis_rotation",      // 2 
        "hip_flexion_r",        // 3 
        "hip_adduction_r",      // 4 
        "hip_rotation_r",       // 5 
        "knee_angle_r",         // 6 
        "ankle_angle_r",        // 7 
        "subtalar_angle_r",     // 8 
        "mtp_angle_r",          // 9 
        "hip_flexion_l",        // 10
        "hip_adduction_l",      // 11
        "hip_rotation_l",       // 12
        "knee_angle_l",         // 13
        "ankle_angle_l",        // 14
        "subtalar_angle_l",     // 15
        "mtp_angle_l",          // 16
        "lumbar_bending",       // 17
        "lumbar_extension",     // 18
        "lumbar_twist",         // 19
        "thorax_bending",       // 20
        "thorax_extension",     // 21
        "thorax_twist",         // 22
        "head_bending",         // 23
        "head_extension",       // 24
        "head_twist",           // 25
        "scapula_abduction_r",  // 26
        "scapula_elevation_r",  // 27
        "scapula_upward_rot_r", // 28
        "shoulder_r_x",         // 29
        "shoulder_r_y",         // 30
        "shoulder_r_z",         // 31
        "elbow_flexion_r",      // 32
        "pro_sup_r",            // 33
        "wrist_flexion_r",      // 34
        "wrist_deviation_r",    // 35
        "scapula_abduction_l",  // 36
        "scapula_elevation_l",  // 37
        "scapula_upward_rot_l", // 38
        "shoulder_l_x",         // 39
        "shoulder_l_y",         // 40
        "shoulder_l_z",         // 41
        "elbow_flexion_l",      // 42
        "pro_sup_l",            // 43
        "wrist_flexion_l",      // 44
        "wrist_deviation_l"     // 45
    };

    pose_limits = 
    {
        {"scapula_abduction_r",     {-0.628, 0.628}},  
        {"scapula_elevation_r",     {-0.4, -0.1}},  
        {"scapula_upward_rot_r",    {-0.190, 0.319}},  

        {"scapula_abduction_l",     {-0.628, 0.628}},  
        {"scapula_elevation_l",     {-0.1, -0.4}},  
        {"scapula_upward_rot_l",    {-0.210, 0.219}},  

        {"elbow_flexion_r",         {0, (3.0/4.0)*M_PI}},  
        {"pro_sup_r",               {-3.0/4.0*M_PI/2.0, 3.0/4.0*M_PI/2.0}},  
        {"wrist_flexion_r",         {-M_PI/2.0, M_PI/2.0}},  
        {"wrist_deviation_r",       {-M_PI/4.0, M_PI/4.0}},  

        {"elbow_flexion_l",         {0, (3.0/4.0)*M_PI}},  
        {"pro_sup_l",               {-M_PI/2.0, M_PI/2.0}},  
        {"wrist_flexion_l",         {-M_PI/2.0, M_PI/2.0}},  
        {"wrist_deviation_l",       {-M_PI/4.0, M_PI/4.0}},  

        {"shoulder_r_y",            {-M_PI/2.0, M_PI/2.0}},  

        {"lumbar_bending",          {-2.0/3.0*M_PI/4.0, 2.0/3.0*M_PI/4.0}},  
        {"lumbar_extension",        {-M_PI/4.0, M_PI/4.0}},  
        {"lumbar_twist",            {-M_PI/4.0, M_PI/4.0}},  

        {"thorax_bending",          {-M_PI/4.0, M_PI/4.0}},  
        {"thorax_extension",        {-M_PI/4.0, M_PI/4.0}},  
        {"thorax_twist",            {-M_PI/4.0, M_PI/4.0}},  

        {"head_bending",            {-M_PI/4.0, M_PI/4.0}},  
        {"head_extension",          {-M_PI/4.0, M_PI/4.0}},  
        {"head_twist",              {-M_PI/4.0, M_PI/4.0}},

        {"ankle_angle_r",           {-M_PI/4.0, M_PI/4.0}},
        {"subtalar_angle_r",        {-M_PI/4.0, M_PI/4.0}},
        {"mtp_angle_r",             {-M_PI/4.0, M_PI/4.0}},

        {"ankle_angle_l",           {-M_PI/4.0, M_PI/4.0}},
        {"subtalar_angle_l",        {-M_PI/4.0, M_PI/4.0}},
        {"mtp_angle_l",             {-M_PI/4.0, M_PI/4.0}},

        {"knee_angle_r",            {0, 3.0/4.0*M_PI}},
        {"knee_angle_l",            {0, 3.0/4.0*M_PI}}
    };

    smpl_joint_corresp =
    {
        0,  // pelvis
        2,  // femur_r (The right femur is joint 2 in SMPL)
        5,  // tibia_r
        8,  // talus_r
        8,  // calcn_r
        11, // toes_r
        1,  // femur_l
        4,  // tibia_l
        7,  // talus_l
        7,  // calcn_l
        10, // toes_l
        3,  // lumbar_body
        6,  // thorax
        15, // head
        14, // scapula_r
        17, // humerus_r
        19, // ulna_r
        0,  // radius_r // Set it to 0 to ignore it, as Rsmpl[0] is not used to compute the pose dependant blend shapes
        21, // hand_r
        13, // scapula_l
        16, // humerus_l
        18, // ulna_l
        0,  // radius_l
        20, // hand_l
    };

    scaling_keypoints =
    {
        // Head
        {{13, 0, 2}, 
            {
                410,    // Between eyes
                384     // back of the head
            }}, 
        {{13, 1, 1}, 
            {
                414,    // Top of the head
                384     // Clavicula hole
            }}, 
        {{13, 2, 0}, 
            {
                196,    // One side of the head
                3708    // Other side
            }}, 
        // Right hand
        {{18, 0, 1}, 
            {
                6179,   // R end pinkie
                6137    // R middle finger end
            }},
        {{18, 1, 0}, 
            {
                5670,   // R wrist middle
                5906    // R middle finger end
            }},
        // Left hand
        {{23, 0, 1}, 
            {
                5670,   // R end pinkie
                5906    // R middle finger end
            }},
        {{23, 1, 0}, 
            {
                5670,   // R wrist middle
                5906    // R middle finger end
            }}
    };

    // Child index for each joint (or 0/root if none)
    for(int i=0; i<NUM_JOINTS; i++)
    {
        int child_idx = -1;
        // All indices in kin tree where i is the parent
        std::vector<int> j_array;
        for(int j=0; j<osim_kintree_table->shape().at(1); j++)
        {
            if((*osim_kintree_table)[0][j].value() == i) j_array.push_back((*osim_kintree_table)[1][j].value());
        }

        // If there are no child joints for this parent, set the child to the root (0)
        if(j_array.size() == 0) child_idx = 0;
        else
        {
            int j = j_array.at(0);
            if(j >= NUM_JOINTS || j<0) j=0; // Should only trigger for the root (0) which has a value of -1 (or UMax_32 in original skel code), indicating no parent
            else
            {
                child_idx = (*osim_kintree_table)[1][j].value();
            }
        }
        child_array.push_back(child_idx);
    }

    // Assemble parent array
    for(int i=1; i<(*osim_kintree_table).shape().at(1); i++)
    {
        parent_array.push_back((*osim_kintree_table)[0][i].value());
    }

    std::cerr << "Sucessfully imported skel data\n";

    // Initialize global translation values to 0
    trans = std::make_shared<Tensor<double>>(std::vector<int>{3});

    forward();
}

void Skel::setData(char _gender)
{
    switch(_gender)
    {
        case 'm': {data = &male; break;}
        case 'f': {data = &female; break;}
        default: {throw std::runtime_error("Invalid gender passed to model: " + std::string(1,gender));}
    }
    gender = _gender;

    // File data
    J_regressor         = data->getValue<Tensor<double>>("J_regressor");
    J_regressor_osim    = data->getValue<Tensor<double>>("J_regressor_osim");
    apose_rel_transfo   = data->getValue<Tensor<double>>("apose_rel_transfo");
    apose_transfo       = data->getValue<Tensor<double>>("apose_transfo");
    bone_names          = data->getValue<std::vector<std::string>>("bone_names");
    bone_verts_indices  = data->getValue<Tensor<int>>("bone_verts_indices");
    joints_name         = data->getValue<std::vector<std::string>>("joints_name");
    osim_kintree_table  = data->getValue<Tensor<int>>("osim_kintree_table");
    parameter_mapping   = data->getValue<Tensor<double>>("parameter_mapping");
    per_joint_rot       = data->getValue<Tensor<double>>("per_joint_rot");
    pose_params_name    = data->getValue<std::vector<std::string>>("pose_params_name");
    posedirs            = data->getValue<Tensor<double>>("posedirs");
    shapedirs           = data->getValue<Tensor<double>>("shapedirs");
    skel_template_f     = data->getValue<Tensor<int>>("skel_template_f");
    skel_template_v     = data->getValue<Tensor<double>>("skel_template_v");
    skel_weights        = data->getValue<Tensor<double>>("skel_weights");
    skel_weights_rigid  = data->getValue<Tensor<double>>("skel_weights_rigid");
    skin_template_f     = data->getValue<Tensor<int>>("skin_template_f");
    skin_template_v     = data->getValue<Tensor<double>>("skin_template_v");
    skin_weights        = data->getValue<Tensor<double>>("skin_weights");
    smpl_weights        = data->getValue<Tensor<double>>("smpl_weights");
    tpose_transfo       = data->getValue<Tensor<double>>("tpose_transfo");
    vert_sym_idxs       = data->getValue<Tensor<int>>("vert_sym_idxs");
    weights_prior       = data->getValue<Tensor<double>>("weights_prior");
}

void Skel::changeGender(int _gender)
{
    char gender_char = (char)_gender;
    if(gender_char != 'm' && gender_char != 'f') throw std::invalid_argument("Invalid gender [" + std::to_string(_gender) + "] passed to changeGender");
    if(gender_char != gender)
    {
        setData(gender_char);
        forward();
        emit parametersChanged();
    }
}
void Skel::changePoseParam(std::size_t idx, double value)
{
    if((int)idx >= 0 && (int)idx < NUM_POSE_PARAMS)
    {
        std::cout << "Changing pose parameter " << idx << " to " << value << "\n";
        if(!floatEq((*pose)[idx].value(),value))
        {
            (*pose)[idx] = value;
            forward();
            emit parametersChanged();
        }
    }
    else throw std::runtime_error("Attempted to set invalid pose parameter: " + std::to_string(idx));
}
void Skel::changeShapeParam(std::size_t idx, double value)
{
    if((int)idx >= 0 && (int)idx < NUM_SHAPE_PARAMS)
    {
        std::cerr << "Changing shape parameter " << idx << " to " << value << "\n";
        if(!floatEq((*shape)[idx].value(),value))
        {
            (*shape)[idx] = value;
            forward();
            emit parametersChanged();
        }
    }
    else throw std::runtime_error("Attempted to set invalid shape parameter: " + std::to_string(idx));
}

const Tensor<double>& Skel::skinVertices() {return *skin_v;}
const Tensor<int>& Skel::skinElements() {return *skin_f;}

const Tensor<double>& Skel::skeletonVertices() {return *skeleton_v;}
const Tensor<int>& Skel::skeletonElements() {return *skeleton_f;}

// Slice pose parameters to calculate rotation according to each degree of freedom for each joint
Tensor<double> Skel::poseParams2Rot()
{
    // 3x3 identity rotation matrix for each joint
    Tensor<double> rot_mats = identity<double>(3).view(std::vector{1,3,3}).expand(std::vector{NUM_JOINTS,3,3}).clone();

    std::size_t start, end;
    start = end = 0;
    for(int i=0; i<NUM_JOINTS; i++)
    {
        // Each joint has some number of degrees of freedom each of which correspond to a pose parameter
        // Slice off that many pose parameters to pass to that joint's pose2RotMatrix function for further calculations (see Joint.hpp)
        end = start + joints.at(i)->degsOfFreedom();
        std::string slice_str = std::to_string(start) + ":" + std::to_string(end);
        rot_mats[i] = joints.at(i)->pose2RotMatrix((*pose).slice(slice_str));
        start = end;
    }

    return rot_mats;
}

// Create rotation matrices to go from the anatomical standard (a-pose) to t-pose and align each bone between its parent and child joint
Tensor<double> Skel::computeBoneOrientation(Tensor<double>& j_rel)
{
    // Vectors the bones should be aligned to in t-pose
    Tensor<double> bone_vecs(j_rel.shape()); // (24,3)

    // Vectors the bones should be aligned to in a-pose (anatomical standard)
    Tensor<double> trans_vecs = (*apose_rel_transfo).slice(":,:3,3").clone().view({24,3});
    Tensor<double> trans_vecs_temp = trans_vecs.clone();

    // Initialize each vector to child pos since most bones are aligned between their parent and child joint
    for(int i=0; i<NUM_JOINTS; i++)
    {
        int child_idx = child_array.at(i);

        bone_vecs[i] = j_rel[child_idx].clone();
        trans_vecs[i] = trans_vecs_temp[child_idx].clone();
    }

    bone_vecs[16] = bone_vecs[16] + bone_vecs[17]; // Align ulna_r to radius_r
    bone_vecs[21] = bone_vecs[21] + bone_vecs[22]; // Same thing for ulna_l and radius_l
    bone_vecs[12] = bone_vecs[11].clone(); // Align the thorax on the thorax-lumbar segment

    trans_vecs[16] = trans_vecs[16] + trans_vecs[17]; // Align ulna_r to radius_r
    trans_vecs[21] = trans_vecs[21] + trans_vecs[22]; // Same thing for ulna_l and radius_l

    Tensor<double> rot_mats = identity<double>(3).view({1,3,3}).expand({NUM_JOINTS,3,3}).clone();

    // A-pose vectors corrected for learned rotated t-pose orientation
    Tensor<double> trans_vecs_corr = einsum<double>("bij,bj->bi", // = (24,3)
        {
            std::cref(*per_joint_rot), // (24,3,3)
            std::cref(trans_vecs) // (24,3)
        });

    // Indices of bones which orientation should not vary with beta in T pose
    std::vector<int> joint_idx_fixed_beta = {0, 5, 10, 13, 18, 23};
    // Find the matrix that rotates translation vectors to desired joint orientation
    for(int i=0; i<NUM_JOINTS; i++)
    {
        bool fixed_beta = false;
        for(std::size_t j=0; j<joint_idx_fixed_beta.size(); j++)
        {
            if(joint_idx_fixed_beta.at(j) == i) {fixed_beta = true; break;}
        }

        if(fixed_beta == false)
        {
            Tensor<double> trans_vec_i = trans_vecs_corr[i];
            Tensor<double> bone_vec_i = bone_vecs[i];
            rot_mats[i] = rotMatrixFromVectors(trans_vec_i, bone_vec_i);
        }
    }

    return einsum<double>("bij,bjk->bik",
        {
            std::cref(rot_mats), 
            std::cref(*per_joint_rot)
        });
}

// 
Tensor<double> Skel::computeBoneScale(Tensor<double>& j_rel_pos, Tensor<double>& v_shaped)
{
    Tensor<double> bone_scale = Tensor<double>(std::vector<double>{1},std::vector{1}).expand({NUM_JOINTS}).clone();

    // Anatomical joint location vectors
    Tensor<double> bsm_j_loc = (*apose_rel_transfo).slice(":,:3,3").clone(); // (24,4,4) -> (24,3)

    // Anatomical joint lengths
    Tensor<double> bsm_j_len({NUM_JOINTS,1});
    for(int i=0; i<NUM_JOINTS; i++)
    {
        bsm_j_len[i] = bsm_j_loc[i].norm();
    }

    // Posed joint lengths
    Tensor<double> smpl_j_len({NUM_JOINTS,1});
    for(int i=0; i<NUM_JOINTS; i++)
    {
        smpl_j_len[i] = j_rel_pos[i].norm();
    }

    // Ensure consistent scaling between parent/child joint pairs
    Tensor<double> bone_scale_parent = smpl_j_len/bsm_j_len;
    for(int i=0; i<NUM_JOINTS; i++)
    {
        int child_idx = child_array.at(i);
        // Joint is not a leaf node (eg not head, hands, feet)
        if(child_idx != 0)
        {
            bone_scale[i] = bone_scale_parent[child_idx];
        }
    }

    // Ulna should have the same scale as radius
    bone_scale[16] = bone_scale[17];
    bone_scale[21] = bone_scale[22];

    // Thorax scale is defined by the relative position of the thorax to its child joint, not parent joint as for other bones
    bone_scale[12] = bone_scale[11];

    // Lumbar scale is defined by the y relative position of the lumbar joint
    double bsm_lumbar_y = std::abs(bsm_j_loc[11][1].value());
    double smpl_lumbar_y = std::abs(j_rel_pos[11][1].value());
    double lumbar_scale = smpl_lumbar_y / bsm_lumbar_y;
    bone_scale[11] = lumbar_scale;

    // Expand to three dimensions
    Tensor<double> bone_scale_3d = bone_scale.view({NUM_JOINTS,1}).expand({NUM_JOINTS,3}).clone();

    for(std::size_t i=0; i<scaling_keypoints.size(); i++)
    {
        int jt_idx = scaling_keypoints.at(i).first.at(0);
        int xyz_idx_1 = scaling_keypoints.at(i).first.at(1);
        int xyz_idx_2 = scaling_keypoints.at(i).first.at(2);

        int v1 = scaling_keypoints.at(i).second.at(0);
        int v2 = scaling_keypoints.at(i).second.at(1);

        Tensor<double> value = ((v_shaped[v1] - v_shaped[v2]) / ((*skin_template_v)[v1] - (*skin_template_v)[v2]))[xyz_idx_2];

        bone_scale_3d[jt_idx][xyz_idx_1] = value;
    }

    // Adjust thorax front-back scaling
    int v1 = 3027; // Thorax back
    int v2 = 3495; // Thorax front
    double scale_thorax_up = ((v_shaped[v1] - v_shaped[v2]) / ((*skin_template_v)[v1] - (*skin_template_v)[v2]))[2].value(); // Good for larger people
    v2 = 3506; // Sternum
    double scale_thorax_sternum = ((v_shaped[v1] - v_shaped[v2]) / ((*skin_template_v)[v1] - (*skin_template_v)[v2]))[2].value(); // Good for smaller people
    bone_scale_3d[12][0] = std::min(scale_thorax_up, scale_thorax_sternum);

    // Adjust lumbar width to be the same as sternum
    bone_scale_3d[11][0] = bone_scale_3d[12][0];

    return bone_scale_3d;
}

void Skel::forward()
{
    // ------------------------- //
    // Calculate skin body shape //
    // ------------------------- //

    int num_skinv = (*skin_template_v).shape().at(0);
    int num_skelv = (*skel_template_v).shape().at(0);

    // Shape blendshapes truncated for the number of pose parameters
    Tensor<double> numq_shapedirs = (*shapedirs).slice(":,:,:" + std::to_string(NUM_SHAPE_PARAMS));

    // Line up dimensions for multiplication w/ shape betas - (3*6890,10)
    numq_shapedirs = numq_shapedirs.view(std::vector{3*num_skinv, NUM_SHAPE_PARAMS});

    // Multiply the shape coefficients (betas) with the corresponding offset directions (s-vectors) - (3*6890,10)*(10)->(3*6890)->(6890,3)
    Tensor<double> skin_offsets = einsum<double>("ij,j->i",
        {
            std::cref(numq_shapedirs), 
            std::cref(*shape)
        }).view(std::vector{num_skinv,3});

    // Add shape offsets to the skin template mesh
    Tensor<double> v_shaped = (*skin_template_v) + skin_offsets; 

    // --------------------------------------- //
    // Calculate joint positions and rotations //
    // --------------------------------------- //

    // Regress joint locations in t-pose
    Tensor<double> j_pos = einsum<double>("ik,ji->jk", // = (24,3)
        {
            std::cref(v_shaped), // (6890,3)
            std::cref(*J_regressor_osim) // (24,6890)
        });

    // Joint locations in t-pose relative to parent joint
    Tensor<double> j_rel_pos = j_pos.clone();
    // Take the last 23 elements (all except parent/root orientation) and subtract out the parent joint location
    // the result is the location of each joint relative to its parent
    for(int i=1; i<NUM_JOINTS; i++)
    {
        int par_idx = parent_array.at(i-1);
        j_rel_pos[i] = j_pos[i] - j_pos[par_idx];
    }

    // Need an unadjusted version of relative joint positions for computeBoneScale function
    Tensor<double> j_rel_orig = j_rel_pos.clone();

    // Rotation matrices to go from a-pose to t-pose orientation/ align bones to their child-parent joints
    Tensor<double> t_rot = computeBoneOrientation(j_rel_pos); // (24,3,3)

    // Rotation matrices to go from opensim unposed to A pose
    // Slice off the 3x3 rotation component from the 4x4 homogeneous matrix
    Tensor<double> a_rot = (*apose_rel_transfo).slice(":,:3,:3");

    // Rotation matrices to adjust bones for pose parameter values
    Tensor<double> param_rot = poseParams2Rot();

    Tensor<double> a_rot_inv = a_rot.permute({0,2,1});
    Tensor<double> t_rot_inv = t_rot.permute({0,2,1});
    // (24,3,3) Transforms bones from t-pose to unposed space, applies pose parameters, then transforms back to t-pose
    Tensor<double> bones_rot = einsum<double>("jab,jbc,jcd,jde,jef->jaf", 
    {
        std::cref(t_rot),       // a-pose to t-pose orientation
        std::cref(a_rot_inv),   // a-pose to unposed orientation
        std::cref(param_rot),   // pose parameter rotations
        std::cref(a_rot),       // unposed to a-pose orientation
        std::cref(t_rot_inv)    // t-pose to a-pose orientation
    }); // = (24,3,3)

    // ------------------------------------------------ //
    // Compute translation for non-pure rotation joints //
    // ------------------------------------------------ //

    // Scapula 
    double thorax_width = (j_pos[19] - j_pos[14]).norm(); // Distance between the two scapula joints
    double thorax_height = (j_pos[12] - j_pos[11]).norm(); // Distance between the throax and the lumbar spine

    double r_abduction = (*pose)[26].value();
    double r_elevation = (*pose)[27].value();
    j_rel_pos[14] = j_rel_pos[14] + (scapula(r_abduction, r_elevation, thorax_width, thorax_height, -1)
                                   - scapula(0,0, thorax_width, thorax_height, -1));

    double l_abduction = (*pose)[36].value();
    double l_elevation = (*pose)[37].value();
    j_rel_pos[19] = j_rel_pos[19] + (scapula(l_abduction, l_elevation, thorax_width, thorax_height, 1)
                                   - scapula(0,0, thorax_width, thorax_height, 1));

    // Spine
    double lumbar_bending = (*pose)[17].value();
    double lumbar_extension = (*pose)[18].value();
    double lumbar_length = std::abs(j_pos[11][1].value() - j_pos[0][1].value()); // Lumbar y coord - pelvis y coord
    j_rel_pos[11] = j_rel_pos[11] + 
                    spineCurve3D(lumbar_bending, lumbar_extension, 1, lumbar_length)
                -   spineCurve3D(0, 0, 1, lumbar_length);

    double thorax_bending = (*pose)[20].value();
    double thorax_extension = (*pose)[21].value();
    double thorax_length = std::abs(j_pos[12][1].value() - j_pos[11][1].value()); // Thorax y coord - lumbar y coord
    j_rel_pos[12] = j_rel_pos[12] + 
                    spineCurve3D(thorax_bending, thorax_extension, 1, thorax_length)
                -   spineCurve3D(0, 0, 1, thorax_length);

    double head_bending = (*pose)[23].value();
    double head_extension = (*pose)[24].value();
    double head_length = std::abs(j_pos[13][1].value() - j_pos[12][1].value()); // Head y coord - thorax y coord
    j_rel_pos[13] = j_rel_pos[13] + 
                    spineCurve3D(head_bending, head_extension, 1, head_length)
                -   spineCurve3D(0, 0, 1, head_length);

    // -------------------------------- //
    // Skin pose dependent deformations //
    // -------------------------------- //

    Tensor<double> pad_row = Tensor<double>({0,0,0,1},{1,1,4}).expand({24,1,4});
    Tensor<double> j_rel_pos_view = j_rel_pos.view({24,3,1});
    Tensor<double> body_mat_temp = cat<double>( // = (24,3,4)
        {
            std::cref(bones_rot), // (24,3,3)
            std::cref(j_rel_pos_view)  // (24,3,1)
        }, 2);
    // (24,4,4) Object space transformation matrices w/ pose parameter rotations and relative translations applied
    Tensor<double> body_mats = cat<double>( 
        {
            std::cref(body_mat_temp), // (24,3,4)
            std::cref(pad_row) // (24,1,4)
        }, 1); // = (24,4,4)
    
    Tensor<double> root_mat = body_mats[0].clone();
    std::vector<Tensor<double>> global_mats_vec = {root_mat.clone()};

    // Global transformation matrices w/ pose parameter rotations and translations applied
    Tensor<double> global_mats({NUM_JOINTS,4,4});
    global_mats[0] = body_mats[0].clone();
    
    for(int i=1; i<NUM_JOINTS; i++)
    {
        int parent_idx = parent_array.at(i-1);
        Tensor<double> parent_mat = global_mats[parent_idx];
        Tensor<double> child_mat = body_mats[i];
        global_mats[i] = einsum<double>("ij,jk->ik",
        {
            std::cref(parent_mat),
            std::cref(child_mat)
        });
    }

    // Calculate pose-dependent blend shapes

    Tensor<double> smpl_rot = identity<double>(3).view({1,3,3}).expand({NUM_JOINTS,3,3}).clone();

    Tensor<double> skin_rot = body_mats.slice(":,:3,:3"); // (24,3,3)

    // Translate skel joint rot matrices to smpl joint rot matrices for use with body shape calculations
    for(std::size_t i=0; i<smpl_joint_corresp.size(); i++)
    {
        std::size_t smpl_idx = smpl_joint_corresp.at(i);
        smpl_rot[smpl_idx] = skin_rot[i];
    }

    // Difference from the rest pose for all rot matrices except the root orientation (0)
    Tensor<double> pose_feature = smpl_rot.slice("1:,:,:") - identity<double>(3).view({1,3,3}).expand({NUM_JOINTS-1,3,3}); // (23,3,3)

    // Line up dimensions for skin pose offset multiplication
    Tensor<double> posedirs_temp = (*posedirs).view({num_skinv*3, 207}); // (20670,270)
    Tensor<double> pose_feature_temp = pose_feature.view({23*3*3}); // (207)

    // Accounts for changes in body shape due to pose deformations
    Tensor<double> pose_offsets = einsum<double>("i,ji->j", // = (20670)
    {
        std::cref(pose_feature_temp), // (207)
        std::cref(posedirs_temp) // (20670,270)
    }).view({num_skinv, 3}); // (6890,3)

    // Skin vertices with shape and pose dependent deformations applied
    Tensor<double> v_shaped_pd = v_shaped + pose_offsets; 

    // ------------------------ //
    // Skin pose transformation //
    // ------------------------ //

    Tensor<double> zero_pad_1({NUM_JOINTS,1});
    Tensor<double> j_pos_temp = j_pos.clone();
    Tensor<double> rest_temp = cat<double>( // = (24,4)
        {
            std::cref(j_pos_temp), // (24,3)
            std::cref(zero_pad_1) // (24,1)
        }, 1).view({NUM_JOINTS, 4, 1});
    
    Tensor<double> zero_pad_2({NUM_JOINTS,4,3});
    // T-posed global joint translation matrices w/ 0s everywhere else
    Tensor<double> rest = cat<double>( // = (24,4,4)
        {
            std::cref(zero_pad_2), // (24,4,3)
            std::cref(rest_temp) // (24,4,1)
        }, 2);

    // Compute global posed joint positions with t-pose orientation
    Tensor<double> global_rest = einsum<double>("bij,bjk->bik",
    {
        std::cref(global_mats), // (24,4,4)
        std::cref(rest) // (24,4,4)
    });

    // Transformation from global t-pose position to global posed position/orientation
    Tensor<double> global_skin_transfo = (global_mats - global_rest); // (24,4,4)
    Tensor<double> global_skin_transfo_temp = global_skin_transfo.view({24,4*4}); // (24,4,4) -> (24,16)

    // Cumulative transformation from t-pose to posed position/orientation to posed w/ blending applied
    Tensor<double> per_vert_transfo = einsum<double>("vj,ji->vi", // = (6890,16)
    {
        std::cref(*skin_weights), // (6890,24)
        std::cref(global_skin_transfo_temp) // (24,16)
    }).view({num_skinv, 4, 4}); // (6890,4,4)

    // Homogenize pose-dependent transformed skin vertex positions
    Tensor<double> ones_pad = Tensor<double>(std::vector<double>{1},std::vector<int>{1,1}).expand({6890,1}).clone();
    Tensor<double> rest_shape = cat<double>( // = (6890,4)
        {
            std::cref(v_shaped_pd), // (6890,3)
            std::cref(ones_pad) // (6890,1)
        }, 1);

    Tensor<double> v_posed = einsum<double>("vji,vi->vj", // = (6890,4)
        {
            std::cref(per_vert_transfo), // (6890,4,4)
            std::cref(rest_shape) // (6890,4)
        }).slice(":,:3"); // (6890,3)

    // Translate skin mesh according to global translation values
    Tensor<double> v_trans = v_posed + (*trans).view({1,3}).expand({num_skinv,3});

    // ----------------------------- //
    // Compute posed joint locations //
    // ----------------------------- //

    Tensor<double> posed_transfo({NUM_JOINTS,4,4});
    Tensor<double> homog_pad = Tensor<double>({0,0,0,1},{1,4});

    Tensor<double> root_rot = bones_rot[0].clone(); // (3,3)
    Tensor<double> root_trans = j_rel_pos[0].view({3,1}).clone(); // (3,1)
    Tensor<double> posed_root_temp = cat<double>({ // = (3,4)
        std::cref(root_rot),
        std::cref(root_trans)
    }, 1);
    posed_transfo[0] = cat<double>({ // = (4,4)
        std::cref(posed_root_temp), // (3,4)
        std::cref(homog_pad) // (1,4)
    }, 0);

    // Multiply each joint's parent by that joint's homogeneous transformation matrix to get the orientation of the joint in global space
    for(std::size_t i=0; i<parent_array.size(); i++) // parent idx i gives the parent for joint i+1
    {
        Tensor<double> bones_rot_i = bones_rot[i+1].clone(); // (3,3)
        Tensor<double> rel_pos_i = j_rel_pos[i+1].view({3,1}).clone(); // (3) -> (3,1)
        Tensor<double> transfo_i_temp = cat<double>({ // = (3,4)
            std::cref(bones_rot_i),
            std::cref(rel_pos_i)
        }, 1);
        Tensor<double> transfo_i = cat<double>({ // = (4,4)
            std::cref(transfo_i_temp), // (3,4)
            std::cref(homog_pad) // (1,4)
        }, 0);

        Tensor<double> parent_mat = posed_transfo[i];
        posed_transfo[i+1] = einsum<double>("ij,jk->ik",{
            std::cref(parent_mat), // (4,4)
            std::cref(transfo_i) // (4,4)
        });
    }
    
    // Slice off translation values for posed joint locations
    Tensor<double> posed_joint_locs = posed_transfo.slice(":,:3,3"); // (24,3)
    // Add global translations
    posed_joint_locs = posed_joint_locs + (*trans).view({1,3}).expand({NUM_JOINTS,3});

    // ------------------ //
    // Transform skeleton //
    // ------------------ //

    // Convert template skeleton shape to a homogeneous format by padding with a 1 at the end
    Tensor<double> bone_pad = Tensor<double>(std::vector<double>{1},{1,1}).expand({num_skelv, 1}).clone();
    Tensor<double> rest_bone_shape_h = cat<double>({ // = (bone_verts,4)
        std::cref(*skel_template_v), // (bone_verts,3)
        std::cref(bone_pad) // (bone_verts,1)
    }, 1).view({num_skelv,4,1});

    // Scaling multipliers for x, y, and z directions for each bone
    Tensor<double> bone_scale = computeBoneScale(j_rel_orig, v_shaped);

    // Pad bone scale multipliers as well
    Tensor<double> bone_scale_pad = Tensor<double>(std::vector<double>{1.0},{1,1}).expand({NUM_JOINTS,1}).clone();
    Tensor<double> bone_scale_h = cat<double>({ // = (24,4)
        std::cref(bone_scale), // (24,3)
        std::cref(bone_scale_pad) // (24,1)
    }, 1);

    // Assemble bone scaling matrices
    Tensor<double> j_scale_mats({24,4,4});
    for(int i=0; i<NUM_JOINTS; i++)
    {
        for(int j=0; j<4; j++)
        {
            j_scale_mats[i][j][j] = bone_scale_h[i][j];
        }
    }

    Tensor<double> j_pos_view = j_pos.view({24,3,1}).clone();
    Tensor<double> t_trans_mats_temp = cat<double>({ // = (24,3,4)
        std::cref(t_rot), // (24,3,3)
        std::cref(j_pos_view) // (24,3,1)
    }, 2);
    Tensor<double> j_homog_pad = homog_pad.view({1,1,4}).expand({NUM_JOINTS,1,4}).clone();
    // Bones are originally in 'canonical pose' - eg at the origin aligned along x-axis with the same orientation as the anatomical reference a-pose.
    // This transformation rotates to t-pose orientation then translates each bone to its global t-pose joint location
    Tensor<double> t_trans_mats = cat<double>({
        std::cref(t_trans_mats_temp), // (24,3,4)
        std::cref(j_homog_pad) // (24,1,4)
    }, 1);

    // Multiply in scaling mats to skeleton t-pose transformation
    Tensor<double> t_mats = einsum<double>("bij,bjk->bik",{ 
        std::cref(t_trans_mats), // (24,4,4)
        std::cref(j_scale_mats) // (24,4,4)
    }); // = (24,4,4)

    // Compute and apply the bone per vertex transformation to T pose
    Tensor<double> bone_per_vert_mats = einsum<double>("vj,jlm->vlm",{ 
        std::cref(*skel_weights_rigid), // (num_skelv,24)
        std::cref(t_mats) // (24,4,4)
    }); // = (num_skelv,4,4)
    // Skeleton vertices rigidly aligned with t-pose
    Tensor<double> skel_v_aligned = einsum<double>("bij,bjk->bik",{
        std::cref(bone_per_vert_mats), // (num_skelv,4,4)
        std::cref(rest_bone_shape_h) // (num_skelv,4,1)
    });

    Tensor<double> ident = identity<double>(3).view({1,3,3}).expand({NUM_JOINTS,3,3});
    Tensor<double> j_pos_inv = j_pos_view * -1.0;
    Tensor<double> t_to_unposed_temp = cat<double>({ // = (24,3,4)
        std::cref(ident), // (24,3,3)
        std::cref(j_pos_inv) // (24,3,1)
    }, 2);
    // Translates joints to unposed object space from t-pose positions
    Tensor<double> t_to_unposed = cat<double>({
        std::cref(t_to_unposed_temp), // (24,3,4)
        std::cref(j_homog_pad) // (24,1,4)
    }, 1);

    // Matrix to take joints from t-pose positions to posed positions + orientation 
    // eg goes from t-pose locations to unposed locations, then applies global transformation matrices w/ pose parameter rotations and translations
    Tensor<double> global_skel_transfo = einsum<double>("bij,bjk->bik",{ 
        std::cref(global_mats), // (24,4,4)
        std::cref(t_to_unposed) // (24,4,4)
    });

    // Compute and apply the bone per vertex blending transformation to posed space
    Tensor<double> skel_posed_mat = einsum<double>("vj,jlm->vlm",{ // (num_skelv,4,4)
        std::cref(*skel_weights), // (num_skelv,24)
        std::cref(global_skel_transfo) // (24,4,4)
    });

    Tensor<double> skel_v_posed = einsum<double>("bij,bjk->bik",{ // (num_skelv,4,1)
        std::cref(skel_posed_mat), // (num_skelv,4,4)
        std::cref(skel_v_aligned) // (num_skelv,4,1)
    }).slice(":,:3,0");

    skel_v_posed = skel_v_posed + (*trans).view({1,3}).expand({num_skelv,3});

    skin_v = std::make_shared<Tensor<double>>(v_trans);
    skin_f = skin_template_f;

    skeleton_v = std::make_shared<Tensor<double>>(skel_v_posed);
    skeleton_f = skel_template_f;
}