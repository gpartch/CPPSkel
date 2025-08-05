#include <QApplication>

#include "../headers/Model.hpp"
#include "../headers/Viewer.hpp"

int main(int argc, char* argv[])
{
    if(argc != 4) throw std::runtime_error("Please include the locations of the data files as shown: './executable <path_to_male_data_file> <path_to_female_data_file> <m/f>'");

    QApplication app(argc, argv);

    Viewer viewer;
    viewer.show();

    return app.exec();
}