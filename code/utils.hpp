#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

template <typename T>
std::vector<std::vector<T>> matAdd(const std::vector<std::vector<T>> &a,
                                   const std::vector<std::vector<T>> &b) {
  size_t m = a.size();
  size_t n = a[0].size();
  size_t b_rows = b.size();

  std::vector<std::vector<T>> sum(m, std::vector<T>(n));

  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      // If b has only one row, use row 0 for every row of a (Broadcasting)
      // Otherwise, use the corresponding row i
      size_t b_row_idx = (b_rows == 1) ? 0 : i;
      sum[i][j] = a[i][j] + b[b_row_idx][j];
    }
  }
  return sum;
}

template <typename T>
void matAdd(std::vector<std::vector<T>> &a,
            const std::vector<std::vector<T>> &b) {

  // mxn and nxp
  size_t m = a.size();
  size_t n = a[0].size();

  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      a[i][j] = a[i][j] + b[i][j];
    }
  }
}

template <typename T>
std::vector<std::vector<T>> matMul(const std::vector<std::vector<T>> &a,
                                   const std::vector<std::vector<T>> &b) {

  // mxn and nxp
  size_t m = a.size();
  size_t n = b.size();
  size_t p = b[0].size();

  std::vector<std::vector<T>> product(m, std::vector<T>(p));

  for (int i = 0; i < m; i++) {
    for (int k = 0; k < n; k++) {
      for (int j = 0; j < p; j++) {
        product[i][j] += a[i][k] * b[k][j];
      }
    }
  }

  return product;
}

template <typename T>
std::vector<std::vector<T>>
matMul(const std::vector<std::vector<T>> &a, int sacol, int eacol,
       const std::vector<std::vector<T>> &b, int sbrow, int ebrow) {

  // mxn and nxp
  size_t m = a.size();
  size_t n = eacol - sacol;
  size_t p = b[0].size();

  std::vector<std::vector<T>> product(m, std::vector<T>(p));

  for (int i = 0; i < m; i++) {
    for (int k = 0; k < n; k++) {
      for (int j = 0; j < p; j++) {
        product[i][j] += a[i][k + sacol] * b[k + sbrow][j];
      }
    }
  }

  return product;
}

template <typename T>
std::vector<std::vector<T>> matMul(const std::vector<std::vector<T>> &a,
                                   const std::vector<std::vector<T>> &b,
                                   int sbcol, int ebcol) {
  size_t m = a.size();
  size_t n = a[0].size();

  size_t p = b[0].size();

  std::vector<std::vector<T>> product(m, std::vector<T>(p, 0));

  for (size_t i = 0; i < m; i++) {
    for (size_t k = 0; k < n; k++) {
      for (int j = sbcol; j < ebcol; j++) {
        product[i][j - sbcol] += a[i][k] * b[k][j];
      }
    }
  }

  return product;
}

template <typename T>
std::vector<std::vector<T>> matMul(const std::vector<std::vector<T>> &a,
                                   int sarow, int earow,
                                   const std::vector<std::vector<T>> &b) {
  size_t m = a.size();
  size_t n = a[0].size();

  size_t p = b[0].size();

  std::vector<std::vector<T>> product(m, std::vector<T>(p, 0));

  for (size_t i = sarow; i < earow; i++) {
    for (size_t k = 0; k < n; k++) {
      for (int j = 0; j < p; j++) {
        product[i - sarow][j] += a[i][k] * b[k][j];
      }
    }
  }

  return product;
}

template <typename T>
std::vector<std::vector<T>>
matTranspose(const std::vector<std::vector<T>> &input) {
  size_t m = input.size();
  size_t n = input[0].size();

  std::vector<std::vector<T>> output(n, std::vector<T>(m));

  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      output[j][i] = input[i][j];
    }
  }

  return output;
}

inline float bf16Tof32(uint16_t input) {
  uint32_t temp = static_cast<uint32_t>(input)
                  << 16; // add 16bits padding to signficad
  float out;
  std::memcpy(&out, &temp, sizeof(out));

  return out;
}

inline std::vector<std::vector<float>>
matbf16Tof32(const std::vector<std::vector<uint16_t>> &input) {

  size_t m = input.size();
  size_t n = input[0].size();

  std::vector<std::vector<float>> output(m, std::vector<float>(n));
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      output[i][j] = bf16Tof32(input[i][j]);
    }
  }

  return output;
}

inline int matrixRowsCount(const std::vector<std::vector<float>> &input) {
  return input.size();
}

inline int matrixColsCount(const std::vector<std::vector<float>> &input) {
  return input[0].size();
}

/*
 *
 * math related functions
 *
 * */

// inplace replace
inline void softMax(std::vector<std::vector<float>> &input) {
  size_t nrows = input.size();
  size_t ncols = input[0].size();
  float neg_inf = -std::numeric_limits<float>::infinity();

  for (int i = 0; i < nrows; i++) {
    float max_in_row = *std::max_element(input[i].begin(), input[i].end());

    float sum_exp = 0.0;

    for (int j = 0; j < ncols; j++) {
      if (input[i][j] == neg_inf)
        input[i][j] = 0.0;
      else {
        float e = std::exp(input[i][j] - max_in_row);
        input[i][j] = e;
        sum_exp += e;
      }
    }

    if (sum_exp > 0.0f) {
      const float inv_sum = 1.0f / sum_exp;
      for (int j = 0; j < ncols; j++) {
        input[i][j] *= inv_sum;
      }
    }
  }
}

inline void silu(std::vector<std::vector<float>> &input) {
  for (auto &row : input) {
    for (auto &val : row) {
      val = val * (1.0f / (1.0f + std::exp(-val)));
    }
  }
}

inline void rmsNorm(std::vector<std::vector<float>> &input,
                    const std::vector<std::vector<float>> &weight) {
  size_t nrows = input.size();
  size_t ncols = input[0].size();
  float eps = 1e-6f; // Prevents division by zero

  for (size_t i = 0; i < nrows; i++) {
    float sum_sq = 0.0f;

    // 1. Calculate the sum of squares for the current token/row
    for (size_t j = 0; j < ncols; j++) {
      sum_sq += input[i][j] * input[i][j];
    }

    // 2. Compute the inverse RMS: 1 / sqrt(mean(squares) + eps)
    float inv_rms = 1.0f / std::sqrt(sum_sq / ncols + eps);

    // 3. Normalize the row and apply the learnable gain (weight)
    for (size_t j = 0; j < ncols; j++) {
      input[i][j] = (input[i][j] * inv_rms) * weight[0][j];
    }
  }
}

inline void applyRope(std::vector<std::vector<float>> &m, int head_dim,
                      float theta) {
  int half = head_dim / 2;
  int n_heads = m[0].size() / head_dim;
  for (size_t pos = 0; pos < m.size(); pos++) {
    for (int h = 0; h < n_heads; h++) {
      float *v = &m[pos][h * head_dim];
      for (int d = 0; d < half; d++) {
        float angle = pos * std::pow(theta, -2.0f * d / head_dim);
        float c = std::cos(angle), s = std::sin(angle);
        float x0 = v[d], x1 = v[d + half];
        v[d] = x0 * c - x1 * s;
        v[d + half] = x1 * c + x0 * s;
      }
    }
  }
}

/*
*
* print utils
*
* */
inline void print_int_vec(const std::vector<int> &vec) {
  for (int v : vec) {
    printf("%d ", v);
  }
  printf("\n");
}
