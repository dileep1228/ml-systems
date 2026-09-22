#include <iostream>

class Test {
public:
    Test() {
        std::cout << "constructor\n";
    }

    ~Test() {
        std::cout << "destructor\n";
    }
};

int main() {
    Test t;

    std::cout << "inside main\n";
}