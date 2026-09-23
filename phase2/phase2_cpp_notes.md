# Phase 2 C++ Notes — Performance Track

These notes summarize the C++ concepts covered so far while preparing for ML systems / inference performance engineering.

---

# 1. Copy vs Move Semantics

## Copy

```cpp
std::string a = "hello";
std::string b = a;
```

`b` gets its own copy of the contents of `a`.

Conceptually:

```text
a -> "hello"
b -> "hello"
```

Changing `b` does not change `a`.

For resource-owning objects such as vectors or strings, copying may require allocating new memory and copying all elements.

## Move

```cpp
std::string a = "hello";
std::string b = std::move(a);
```

A move allows `b` to take over resources previously owned by `a`.

After the move:
- `b` owns the transferred resource.
- `a` is still a valid object.
- The exact contents of `a` are unspecified.
- Do not assume `a` is empty.

Important:

> `std::move()` does not itself move anything.

It converts an expression so that move construction / move assignment can be selected.

Mental model:

```text
copy -> duplicate resources
move -> transfer resources
```

---

# 2. lvalues and rvalues

## lvalue

An lvalue has a stable identity that can be referred to again.

```cpp
std::string a = "hello";
```

`a` is an lvalue.

Mental model:

> lvalue = named / persistent object with identity

## rvalue

An rvalue is typically a temporary or disposable value.

```cpp
std::string("hello")
```

This temporary object is an rvalue.

Mental model:

> rvalue = temporary / disposable value whose resources may be moved

## `std::move`

```cpp
std::move(a)
```

treats the lvalue `a` as an rvalue expression.

It tells C++:

> It is okay to consider moving resources from this object.

---

# 3. References

## Lvalue reference

```cpp
T&
```

Example:

```cpp
std::string& s;
```

Refers to an existing object.

## Const reference

```cpp
const T&
```

Example:

```cpp
void foo(const std::string& s);
```

Can bind to an existing object without copying it and prevents modification through that reference.

## Rvalue reference

```cpp
T&&
```

Example:

```cpp
void foo(std::string&& s);
```

Can bind to an rvalue / temporary.

Important:

```cpp
std::string&& x = std::string("hello");
```

Even though the type of `x` is `std::string&&`, the expression `x` is an **lvalue** because it has a name.

To treat it as an rvalue again:

```cpp
std::move(x)
```

---

# 4. Overload Example

```cpp
void foo(const std::string& s);
void foo(std::string&& s);

std::string a = "hello";

foo(a);                  // const std::string&
foo(std::move(a));       // std::string&&
foo(std::string("tmp")); // std::string&&
```

---

# 5. Why Move Semantics Matter for Performance

Large objects may own expensive resources:

```text
large vectors
buffers
threads
file handles
sockets
GPU memory wrappers
streams
events
```

Example with `std::vector`:

Copying may require:

```text
allocate memory
+
copy N elements
```

which is approximately O(N).

Moving can often transfer only:

```text
pointer
size
capacity
```

which is approximately O(1).

---

# 6. `std::thread` and Move Semantics

`std::thread` is movable but not copyable.

This fails:

```cpp
threads.push_back(t);
```

because it tries to copy `t`.

This works:

```cpp
threads.push_back(std::move(t));
```

because ownership of the running thread is transferred.

Better:

```cpp
threads.emplace_back(...);
```

which constructs the thread directly inside the vector.

When iterating:

```cpp
for (std::thread& t : threads) {
    t.join();
}
```

Use a reference because `std::thread` cannot be copied.

---

# 7. Object Lifetime

Consider:

```cpp
class Test {
public:
    Test() {
        std::cout << "constructor\n";
    }

    ~Test() {
        std::cout << "destructor\n";
    }
};
```

Then:

```cpp
int main() {
    Test t;
    std::cout << "inside main\n";
}
```

Output:

```text
constructor
inside main
destructor
```

The object is destroyed automatically when it goes out of scope.

---

# 8. Scope and Destruction Order

```cpp
int main() {
    Test a("a");

    {
        Test b("b");
        Test d("d");
    }

    Test c("c");
}
```

Objects in the same scope are destroyed in reverse order of construction.

Conceptually:

```text
construct a

construct b
construct d

destroy d
destroy b

construct c

destroy c
destroy a
```

Rule:

> Last constructed, first destroyed.

This is LIFO behavior.

---

# 9. RAII

RAII = **Resource Acquisition Is Initialization**

Core idea:

> Acquire a resource in an object's constructor and release it in its destructor.

Example:

```cpp
class Buffer {
public:
    Buffer(size_t n) : size(n) {
        data = new int[n];
    }

    ~Buffer() {
        delete[] data;
    }

private:
    int* data;
    size_t size;
};
```

Usage:

```cpp
{
    Buffer b(100);
} // memory automatically released here
```

RAII ties resource lifetime to object lifetime.

---

# 10. Problem With Naive Copying of Resource Owners

Suppose:

```cpp
class Buffer {
public:
    Buffer(size_t n) : size(n) {
        data = new int[n];
    }

    ~Buffer() {
        delete[] data;
    }

private:
    int* data;
    size_t size;
};
```

Then:

```cpp
Buffer a(100);
Buffer b = a;
```

The compiler-generated copy may copy only the pointer:

```text
a.data ----\
            -> same allocation
b.data ----/
```

Then both destructors may try to free the same memory.

That causes a double free / undefined behavior.

Two reasonable ownership designs are:

1. Deep copy the underlying buffer.
2. Transfer ownership using move semantics.

---

# 11. Move Constructor Concept

A move constructor for a resource-owning class may look conceptually like:

```cpp
Buffer(Buffer&& other) {
    data = other.data;
    size = other.size;

    other.data = nullptr;
    other.size = 0;
}
```

Afterward:

```text
other -> no longer owns buffer
this  -> owns buffer
```

Then only one object frees the resource.

---

# 12. `std::unique_ptr`

`unique_ptr` represents single ownership.

```cpp
auto p = std::make_unique<int>(42);
```

Conceptually:

```text
p -> owns int(42)
```

When `p` goes out of scope, the object is automatically destroyed.

Copying is forbidden:

```cpp
auto p2 = p; // error
```

Moving is allowed:

```cpp
auto p2 = std::move(p);
```

After the move:

```text
p  -> no ownership
p2 -> owns object
```

Mental model:

> `unique_ptr` = one owner, movable, not copyable.

---

# 13. `std::shared_ptr`

`shared_ptr` supports multiple owners.

```cpp
auto p1 = std::make_shared<int>(42);
auto p2 = p1;
auto p3 = p2;
```

All point to the same object.

```text
p1 ---\
p2 ----> int(42)
p3 ---/
```

Reference count:

```text
p1 created       -> 1
p2 copies p1     -> 2
p3 copies p2     -> 3
```

The object is destroyed only when the last owner disappears.

If:

```cpp
p2.reset();
```

the count decreases, but the object stays alive while other `shared_ptr`s still own it.

Do not manually delete:

```cpp
delete p2.get(); // wrong
```

The smart pointer still believes it owns the object, which can cause double deletion.

---

# 14. `shared_ptr` and Threads

If different threads hold their own `shared_ptr` copies, one thread may release its ownership without destroying the object while other owners remain.

Important distinction:

> `shared_ptr` protects object lifetime.

It does **not** automatically make the contents thread-safe.

For example:

```cpp
*p1 = 10;
*p2 = 20;
```

from two threads can still create a data race.

Lifetime safety and synchronization are different problems.

---

# 15. `std::weak_ptr`

`weak_ptr` is a non-owning observer of an object managed by `shared_ptr`.

It is useful for avoiding reference cycles.

Problem:

```text
A --shared_ptr--> B
^                |
|                |
+--shared_ptr----+
```

Both objects may keep each other's reference count above zero forever.

Solution:

```text
A --shared_ptr--> B
^                |
|                |
+---weak_ptr-----+
```

A `weak_ptr` does not increase the ownership count.

To safely access the object:

```cpp
if (auto ptr = weak.lock()) {
    // object is still alive
}
```

Summary:

```text
unique_ptr -> one owner
shared_ptr -> multiple owners
weak_ptr   -> non-owning observer
```

---

# 16. Memory Layout and Padding

Consider:

```cpp
struct A {
    char c;
    int i;
};
```

Typical sizes:

```text
sizeof(char) = 1
sizeof(int)  = 4
sizeof(A)    = 8
```

Typical layout:

```text
offset 0     char c
offset 1-3   padding
offset 4-7   int i
```

The compiler inserts padding so that `int` is properly aligned.

---

# 17. Member Order Can Change Struct Size

Example:

```cpp
struct B {
    char a;
    int i;
    char b;
};
```

Typical size:

```text
12 bytes
```

Layout:

```text
0       char a
1-3     padding
4-7     int i
8       char b
9-11    trailing padding
```

Reordered:

```cpp
struct C {
    int i;
    char a;
    char b;
};
```

Typical size:

```text
8 bytes
```

Layout:

```text
0-3     int i
4       char a
5       char b
6-7     trailing padding
```

Same fields, different memory footprint.

This matters for large arrays because smaller objects:
- fit more entries per cache line,
- consume less memory bandwidth,
- use less total memory.

---

# 18. `sizeof` vs `alignof`

```cpp
sizeof(T)
```

tells you how many bytes an object occupies.

```cpp
alignof(T)
```

tells you the alignment boundary expected by the type.

Example:

```cpp
struct C {
    int i;
    char a;
    char b;
};
```

Observed on the M2:

```text
sizeof(C)  = 8
alignof(C) = 4
```

Observed addresses:

```text
&x   = ...668
&x.i = ...668   offset 0
&x.a = ...66c   offset 4
&x.b = ...66d   offset 5
```

---

# 19. `alignas`

C++ allows explicit alignment requests.

```cpp
struct alignas(16) Vec4 {
    float x;
    float y;
    float z;
    float w;
};
```

Then typically:

```text
sizeof(Vec4)  = 16
alignof(Vec4) = 16
```

This is useful when working with SIMD-friendly layouts.

NEON vectors are:

```text
128 bits = 16 bytes
```

---

# 20. Aliasing

Aliasing means different pointers may refer to the same underlying memory.

Example:

```cpp
int x = 5;
int y = 10;

int* p1 = &x;
int* p2 = &x;
int* p3 = &y;
```

`p1` and `p2` alias.

`p3` does not alias them.

---

# 21. Why Aliasing Matters for Optimization

Consider:

```cpp
void add(float* a, float* b, float* c, int N) {
    for (int i = 0; i < N; i++) {
        c[i] = a[i] + b[i];
    }
}
```

The compiler has to consider whether `a`, `b`, and `c` overlap.

That uncertainty can restrict reordering or vectorization.

---

# 22. `__restrict`

With Clang/GCC, non-aliasing can sometimes be promised explicitly:

```cpp
void add(
    const float* __restrict a,
    const float* __restrict b,
    float* __restrict c,
    int N
);
```

This tells the compiler that the pointer accesses obey a non-overlap contract.

That may enable more aggressive optimization.

Important:

> If you promise non-aliasing but actually pass overlapping data, behavior can be undefined.

Mental model:

```text
possible aliasing
-> compiler must be conservative

known non-aliasing
-> compiler has more optimization freedom
```

---

# 23. Lambdas

A lambda is a small unnamed function defined inline.

```cpp
auto add = [](int a, int b) {
    return a + b;
};
```

Usage:

```cpp
add(2, 3);
```

---

# 24. Lambda Capture

Capture by value:

```cpp
int x = 10;

auto f = [x]() {
    std::cout << x;
};
```

The lambda stores a copy of `x`.

If the outer `x` later changes, the captured copy does not.

Capture by reference:

```cpp
int x = 10;

auto f = [&x]() {
    x += 1;
};
```

The lambda refers to the original `x`.

Capture shorthand:

```text
[x]   -> capture x by value
[&x]  -> capture x by reference
[=]   -> capture used outer variables by value
[&]   -> capture used outer variables by reference
```

---

# 25. `mutable` Lambdas

Captured-by-value variables are normally not modifiable inside the lambda.

```cpp
int x = 10;

auto f = [x]() mutable {
    x += 5;
    std::cout << x;
};
```

The lambda modifies its private copy.

After:

```cpp
f();
std::cout << x;
```

output is:

```text
15
10
```

The original `x` is unchanged.

---

# 26. Lambdas With Threads

Instead of passing a function directly:

```cpp
std::thread t(gemm_range, ...);
```

you can run a lambda:

```cpp
std::thread t([&]() {
    gemm_range(A, B, C, N, start, end);
});
```

Be careful with capture lifetime when threads outlive the scope that created the captured variables.

---

# 27. `constexpr`

`constexpr` means a value or computation can be evaluated at compile time when the required inputs are compile-time known.

Example:

```cpp
constexpr int x = 10;
```

`x` is a compile-time constant.

---

# 28. `constexpr` Functions

```cpp
constexpr int square(int x) {
    return x * x;
}
```

Compile-time use:

```cpp
constexpr int a = square(5);
```

The compiler can evaluate this as `25`.

Runtime use is also allowed:

```cpp
int n;
std::cin >> n;

int x = square(n);
```

Here it runs at runtime because `n` is not known at compile time.

Mental model:

```text
constexpr variable
-> must be compile-time constant

constexpr function
-> can run at compile time
-> can also run at runtime
```

---

# 29. Why `constexpr` Matters for Performance Code

Compile-time constants help with:
- fixed tile sizes,
- fixed array sizes,
- specialization,
- loop bounds,
- eliminating runtime branches,
- enabling stronger compiler optimization.

Example:

```cpp
constexpr int BLOCK = 16;
```

The compiler knows `BLOCK` is always 16.

---

# 30. Function Templates

Templates let one function work with multiple types.

```cpp
template <typename T>
T add(T a, T b) {
    return a + b;
}
```

Calls:

```cpp
add(2, 3);        // T = int
add(2.5, 3.5);    // T = double
add(2.5f, 3.5f);  // T = float
```

The compiler deduces `T`.

Conceptually, it generates concrete implementations for the required types.

---

# 31. Class Templates

Example:

```cpp
template <typename T>
class Box {
public:
    Box(T value) : value(value) {}

    T get() {
        return value;
    }

private:
    T value;
};
```

Usage:

```cpp
Box<int> a(10);
Box<double> b(3.14);
```

Conceptually:

```text
Box<int>    -> T = int
Box<double> -> T = double
```

They are distinct concrete types.

---

# 32. Member Initializer Lists

This:

```cpp
Box(T value) : value(value) {}
```

means:

```text
constructor parameter -> value
class member          -> value
```

The member variable is initialized directly from the constructor parameter.

Conceptually similar to:

```cpp
this->value = value;
```

but initializer lists perform initialization directly and are generally preferred.

---

# 33. Non-Type Template Parameters

Template parameters can also be compile-time values.

```cpp
template <typename T, int N>
struct Buffer {
    T data[N];
};
```

Usage:

```cpp
Buffer<float, 8> x;
```

Here:

```text
T = float
N = 8
```

This pattern is important in performance libraries:

```text
Tile<float, 16, 16>
Kernel<128>
Vector<float, 4>
```

The compiler knows those values at compile time.

---

# 34. Type Traits

Type traits ask questions about types at compile time.

Examples:

```cpp
std::is_integral_v<int>   // true
std::is_integral_v<float> // false

std::is_same_v<int, int>   // true
std::is_same_v<int, float> // false
```

They come from:

```cpp
#include <type_traits>
```

---

# 35. `if constexpr`

`if constexpr` selects branches at compile time.

```cpp
template <typename T>
void foo() {
    if constexpr (std::is_integral_v<T>) {
        std::cout << "integer\n";
    } else {
        std::cout << "not integer\n";
    }
}
```

Then:

```cpp
foo<int>();   // integer
foo<float>(); // not integer
```

The unused branch can be discarded during compilation.

This pattern is common in high-performance libraries for specializing behavior based on:

```text
dtype
tile size
architecture
vector width
integer vs floating-point type
```

---

# 36. C++ Concepts Completed So Far

For Phase 2, we have covered enough of:
- Copy vs move semantics
- lvalues and rvalues
- `T&`, `const T&`, `T&&`
- `std::move`
- RAII
- Object lifetime
- Construction / destruction order
- Basic resource ownership
- `unique_ptr`
- `shared_ptr`
- `weak_ptr`
- Memory layout
- Padding
- Alignment
- `alignas`
- Aliasing
- `__restrict` concept
- Lambdas
- Lambda capture
- `mutable`
- `constexpr`
- Function templates
- Class templates
- Non-type template parameters
- Type traits
- `if constexpr`

---

# 37. Connections to the CPU GEMM Work

These C++ ideas were not learned in isolation.

## Move semantics

Appeared naturally with:

```cpp
std::vector<std::thread>
```

because threads are movable but not copyable.

## References

Used when joining:

```cpp
for (std::thread& t : threads) {
    t.join();
}
```

to avoid trying to copy thread objects.

## Memory layout

Connects directly to:
- cache-line utilization,
- contiguous access,
- struct size,
- bandwidth usage.

## Alignment

Connects to SIMD data access and vector-friendly memory organization.

## Aliasing

Connects to compiler auto-vectorization.

The compiler can optimize more aggressively when it knows pointers do not overlap.

## Templates and `constexpr`

These become especially important later in:
- CUDA host code,
- kernel specialization,
- CUTLASS,
- tile sizes,
- dtype specialization,
- architecture-specific code.

---

# 38. Compact Reference Sheet

```text
COPY
    duplicate resources

MOVE
    transfer resources

lvalue
    object with stable identity

rvalue
    temporary / disposable value

T&
    lvalue reference

const T&
    read-only reference; avoids copy

T&&
    rvalue reference

std::move(x)
    treat x as an rvalue
    does NOT itself move anything

RAII
    resource lifetime tied to object lifetime

unique_ptr
    one owner

shared_ptr
    multiple owners via reference counting

weak_ptr
    non-owning observer

sizeof(T)
    storage occupied by T

alignof(T)
    required/preferred alignment

padding
    compiler-inserted unused bytes for alignment

aliasing
    multiple pointers may refer to same memory

__restrict
    non-aliasing contract to compiler

lambda
    inline unnamed callable

[x]
    capture x by value

[&x]
    capture x by reference

[=]
    capture used variables by value

[&]
    capture used variables by reference

constexpr
    compile-time-capable value/computation

template <typename T>
    type parameter

template <typename T, int N>
    type + compile-time value parameter

type traits
    compile-time questions about types

if constexpr
    compile-time branch
```

---

# 39. Next C++ Topics

Next planned topics:

1. Compilation model
   - source files
   - headers
   - object files
   - compiler vs linker

2. Multiple translation units

3. Static vs shared libraries

4. Basic CMake

5. Build one PyTorch C++ extension

After that, Phase 2 should end and the roadmap moves decisively toward CUDA / profiler work.
