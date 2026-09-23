#include <iostream>

struct Vec4 {
    float x;
    float y;
    float z;
    float w;
};

int main() {
    std::cout << "sizeof(Vec4)  = " << sizeof(Vec4) << "\n";
    std::cout << "alignof(Vec4) = " << alignof(Vec4) << "\n";

    Vec4 v;

    std::cout << "&v = " << static_cast<void*>(&v) << "\n";
}