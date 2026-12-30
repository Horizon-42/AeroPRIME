// Views of the arrays the masks read, and the one array they write.
//
// The masks compute on arrays that numpy owns: the binding (`bindings/module.cpp`) hands the core a pointer and the
// shape, and the core reads the numbers in place, without a copy. The answers are new arrays that the core owns
// (`BoolMatrix`) and the binding copies into numpy.
//
// C++ NOTES FOR THE READER
// - `template <typename T> struct Matrix` is a class template: one definition, which the compiler writes out again for
//   every T it is used with (`Matrix<const double>`, `Matrix<const bool>`, ...). It plays the part that a generic
//   class plays in Python's typing, but the code is generated at compile time, so it costs nothing at run time.
// - `const T*` is a pointer to T that may not be written through: a `Matrix<const double>` can read numpy's buffer but
//   not change it. The compiler refuses a write.
// - `std::size_t` is the unsigned integer type of sizes and indices in the standard library.
// - `operator()` lets an object be called like a function: `m(i, j)` reads row i, column j. It is `inline` because it
//   is defined in the class body, so the compiler puts the arithmetic at the place of the call.
// - `std::vector<std::uint8_t>`, not `std::vector<bool>`: the standard library stores `vector<bool>` one bit per value,
//   so it has no `bool*` to give out and is slow to index. One byte per value is what numpy's bool arrays hold, too.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace masks {

// A read-only row-major [rows, cols] array: the element (i, j) is at data[i * cols + j] (numpy's C order).
template <typename T>
struct Matrix {
    T* data = nullptr;
    std::size_t rows = 0;
    std::size_t cols = 0;

    T& operator()(std::size_t i, std::size_t j) const { return data[i * cols + j]; }
};

// A [rows, cols] array of booleans that the core owns: the answer of a mask.
struct BoolMatrix {
    std::vector<std::uint8_t> values;  // 1 permitted, 0 not; row-major
    std::size_t rows = 0;
    std::size_t cols = 0;

    BoolMatrix() = default;
    // Every value starts as `fill`.
    BoolMatrix(std::size_t rows_, std::size_t cols_, bool fill)
        : values(rows_ * cols_, fill ? 1 : 0), rows(rows_), cols(cols_) {}

    std::uint8_t& operator()(std::size_t i, std::size_t j) { return values[i * cols + j]; }
    std::uint8_t operator()(std::size_t i, std::size_t j) const { return values[i * cols + j]; }
};

// A read-only view of a `BoolMatrix`. Its bytes hold 0 or 1, the two values a `bool` may hold, so the buffer is read
// as `const bool*`: `reinterpret_cast` tells the compiler to read the same memory as another type, without a copy.
inline Matrix<const bool> view(const BoolMatrix& m) {
    return Matrix<const bool>{reinterpret_cast<const bool*>(m.values.data()), m.rows, m.cols};
}

}  // namespace masks
