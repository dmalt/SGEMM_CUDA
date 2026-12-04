#pragma once
#include <cuda_runtime.h>

__global__ void sgemm_naive_dmalt(int M, int N, int K, float alpha,
                                  const float *A, const float *B, float beta,
                                  float *C) {
  const uint x = blockIdx.x * blockDim.x + threadIdx.x; // row number
  const uint y = blockIdx.y * blockDim.y + threadIdx.y; // col number

  if (x < M && y < N) {
    float acc = 0.0;
    for (int i = 0; i < K; i++) {
      acc += A[x * K + i] * B[i * N + y];
    }
    C[x * N + y] = alpha * acc + beta * C[x * N + y];
  }
}

__global__ void sgemm_coalesce_indswap_dmalt(int M, int N, int K, float alpha,
                                             const float *A, const float *B,
                                             float beta, float *C) {
  // Let's say that C is 9 x 9 matrix and the block size is 3x3.
  // The following mapping would translate to the following dispatch order
  // of computation of the elements of C:
  // 01 02 03 10 11 12 19 20 21
  // 04 05 06 13 14 15 22 23 24
  // 07 08 09 16 17 18 25 26 27
  // 28 29 30 37 38 39 46 47 48
  // 31 32 33 40 41 42 49 50 51
  // 34 35 36 43 44 45 52 53 54
  // 55 56 57 64 65 66 73 74 75
  // 58 59 60 67 68 69 76 77 78
  // 61 62 63 70 71 72 79 80 81
  const uint cCol = blockIdx.x * blockDim.x + threadIdx.x;
  const uint cRow = blockIdx.y * blockDim.y + threadIdx.y;

  if (cRow < M && cCol < N) {
    float acc = 0.0;
    for (int i = 0; i < K; i++) {
      acc += A[cRow * K + i] * B[i * N + cCol];
    }
    C[cRow * N + cCol] = alpha * acc + beta * C[cRow * N + cCol];
  }
}

template <const uint BLOCKSIZE>
__global__ void sgemm_coalesce_dmalt(int M, int N, int K, float alpha,
                                     const float *A, const float *B, float beta,
                                     float *C) {
  // Let's say that C is 9 x 9 matrix and the block size is 3x3.
  // The following mapping would translate to the following dispatch order
  // of computation of the elements of C:
  // 01 02 03 28 29 30 55 56 57
  // 04 05 06 31 32 33 58 59 60
  // 07 08 09 34 35 36 61 62 63
  // 10 11 12 37 38 39 64 65 66
  // 13 14 15 40 41 42 67 68 69
  // 16 17 18 43 44 45 70 71 72
  // 19 20 21 46 47 48 73 74 75
  // 22 23 24 49 50 51 76 77 78
  // 25 26 27 52 53 54 79 80 81
  const uint iRow = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);
  const uint iCol = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);

  if (iRow < M && iCol < N) {
    float acc = 0.0;
    for (int i = 0; i < K; i++) {
      acc += A[iRow * K + i] * B[i * N + iCol];
    }
    C[iRow * N + iCol] = alpha * acc + beta * C[iRow * N + iCol];
  }
}

__global__ void sgemm_coalesce_gridswap_dmalt(int M, int N, int K, float alpha,
                                              const float *A, const float *B,
                                              float beta, float *C) {
  // Dispatch order is the same as for sgemm_coalesce_dmalt
  const uint cCol = blockIdx.y * blockDim.x + threadIdx.x;
  const uint cRow = blockIdx.x * blockDim.y + threadIdx.y;

  if (cRow < M && cCol < N) {
    float acc = 0.0;
    for (int i = 0; i < K; i++) {
      acc += A[cRow * K + i] * B[i * N + cCol];
    }
    C[cRow * N + cCol] = alpha * acc + beta * C[cRow * N + cCol];
  }
}

// k25
template <const uint BLOCKSIZE>
__global__ void sgemm_shared_mem_block_dmalt(int M, int N, int K, float alpha,
                                             const float *A, const float *B,
                                             float beta, float *C) {

  __shared__ float As[BLOCKSIZE * BLOCKSIZE];
  __shared__ float Bs[BLOCKSIZE * BLOCKSIZE];

  const uint bkRow = blockIdx.x;
  const uint bkCol = blockIdx.y;

  const uint tCol = threadIdx.x % BLOCKSIZE; // thread column
  const uint tRow = threadIdx.x / BLOCKSIZE; // thread row

  A += bkRow * BLOCKSIZE * K;
  B += bkCol * BLOCKSIZE;
  C += BLOCKSIZE * (bkRow * N + bkCol);

  float acc = 0.0;
  for (int bkIdx = 0; bkIdx < K; bkIdx += BLOCKSIZE) {
    As[tRow * BLOCKSIZE + tCol] = A[tRow * K + tCol];
    Bs[tRow * BLOCKSIZE + tCol] = B[tRow * N + tCol];
    __syncthreads();

    A += BLOCKSIZE;
    B += BLOCKSIZE * N;

    for (int i = 0; i < BLOCKSIZE; i++) {
      acc += As[tRow * BLOCKSIZE + i] * Bs[i * BLOCKSIZE + tCol];
    }
    __syncthreads();
  }
  C[tRow * N + tCol] = alpha * acc + C[tRow * N + tCol] * beta;
}

// k26
template <const uint BM, const uint BN, const uint BK, const uint TM>
__global__ void sgemm1DBlocktilingDmalt(int M, int N, int K, float alpha,
                                        const float *A, const float *B,
                                        float beta, float *C) {
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  float threadResults[TM] = {0.0};

  const uint bkRow = blockIdx.y;
  const uint bkCol = blockIdx.x;

  const uint tCol = threadIdx.x % BN;
  const uint tRow = threadIdx.x / BN;

  const uint innerColA = threadIdx.x % BK;
  const uint innerRowA = threadIdx.x / BK;
  const uint innerColB = threadIdx.x % BN;
  const uint innerRowB = threadIdx.x / BN;

  A += bkRow * K * BM;
  B += bkCol * BN;
  C += bkRow * N * BM + bkCol * BN;

  for (int bkIdx = 0; bkIdx < K; bkIdx += BK) {
    As[innerRowA * BK + innerColA] = A[innerRowA * K + innerColA];
    Bs[innerRowB * BN + innerColB] = B[innerRowB * N + innerColB];

    __syncthreads();
    A += BK;
    B += BK * N;

    for (int iDot = 0; iDot < BK; ++iDot) {
      float tmp = Bs[iDot * BN + tCol];
      for (int iRes = 0; iRes < TM; ++iRes) {
        threadResults[iRes] += As[(tRow * TM + iRes) * BK + iDot] * tmp;
      }
    }

    __syncthreads();
  }

  for (int iRes = 0; iRes < TM; ++iRes) {
    C[(tRow * TM + iRes) * N + tCol] =
        alpha * threadResults[iRes] + beta * C[(tRow * TM + iRes) * N + tCol];
  }
}

// k27
template <const uint BM, const uint BN, const uint BK, const uint TM,
          const uint TN>
__global__ void sgemm2DBlocktilingDmalt(int M, int N, int K, float alpha,
                                        const float *A, const float *B,
                                        float beta, float *C) {
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  float threadResults[TM * TN] = {0.0};
  float regTM[TM] = {0.0};
  float regTN[TN] = {0.0};

  int totalResultsBlocktile = BM * BN;
  int numThreadsBlocktile = totalResultsBlocktile / (TM * TN);

  const uint k = BN / TN;

  const uint strideA = numThreadsBlocktile / BK;
  const uint strideB = numThreadsBlocktile / BN;

  const uint bkRow = blockIdx.y;
  const uint bkCol = blockIdx.x;

  const uint tCol = threadIdx.x % k;
  const uint tRow = threadIdx.x / k;

  const uint innerColA = threadIdx.x % BK;
  const uint innerRowA = threadIdx.x / BK;
  const uint innerColB = threadIdx.x % BN;
  const uint innerRowB = threadIdx.x / BN;

  A += bkRow * K * BM;
  B += bkCol * BN;
  C += bkRow * N * BM + bkCol * BN;

  for (int bkIdx = 0; bkIdx < K; bkIdx += BK) {
    for (int load_offset = 0; load_offset < BM; load_offset += strideA) {
      As[(innerRowA + load_offset) * BK + innerColA] =
          A[(innerRowA + load_offset) * K + innerColA];
    }
    for (int load_offset = 0; load_offset < BK; load_offset += strideB) {
      Bs[(innerRowB + load_offset) * BN + innerColB] =
          B[(innerRowB + load_offset) * N + innerColB];
    }

    __syncthreads();
    A += BK;
    B += BK * N;

    for (int iDot = 0; iDot < BK; ++iDot) {
      for (int iTM = 0; iTM < TM; ++iTM) {
        regTM[iTM] = As[(iTM + tRow * TM) * BK + iDot];
      }
      for (int iTN = 0; iTN < TN; ++iTN) {
        regTN[iTN] = Bs[iDot * BN + iTN + tCol * TN];
      }

      for (int iTM = 0; iTM < TM; ++iTM) {
        for (int iTN = 0; iTN < TN; ++iTN) {
          threadResults[iTM * TN + iTN] += regTM[iTM] * regTN[iTN];
        }
      }
    }

    __syncthreads();
  }
  uint index;
  for (int iTM = 0; iTM < TM; ++iTM) {
    for (int iTN = 0; iTN < TN; ++iTN) {
      index = (tRow * TM + iTM) * N + tCol * TN + iTN;
      C[index] = alpha * threadResults[iTM * TN + iTN] + beta * C[index];
    }
  }
}

// k28
template <const uint BM, const uint BN, const uint BK, const uint TM,
          const uint TN>
__global__ void sgemmVectorizeDmalt(int M, int N, int K, float alpha, float *A,
                                    float *B, float beta, float *C) {
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  float threadResults[TM * TN] = {0.0};
  float regTM[TM] = {0.0};
  float regTN[TN] = {0.0};

  const uint k = BN / TN;

  const uint bkRow = blockIdx.y;
  const uint bkCol = blockIdx.x;

  const uint tCol = threadIdx.x % k;
  const uint tRow = threadIdx.x / k;

  const uint innerColA = threadIdx.x % (BK / 4);
  const uint innerRowA = threadIdx.x / (BK / 4);
  const uint innerColB = threadIdx.x % (BN / 4);
  const uint innerRowB = threadIdx.x / (BN / 4);

  A += bkRow * K * BM;
  B += bkCol * BN;
  C += bkRow * N * BM + bkCol * BN;

  for (int bkIdx = 0; bkIdx < K; bkIdx += BK) {
    float4 tmp =
        reinterpret_cast<float4 *>(&A[innerRowA * K + innerColA * 4])[0];
    As[(innerColA * 4 + 0) * BM + innerRowA] = tmp.x;
    As[(innerColA * 4 + 1) * BM + innerRowA] = tmp.y;
    As[(innerColA * 4 + 2) * BM + innerRowA] = tmp.z;
    As[(innerColA * 4 + 3) * BM + innerRowA] = tmp.w;

    reinterpret_cast<float4 *>(&Bs[innerRowB * BN + innerColB * 4])[0] =
        reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];
    __syncthreads();

    A += BK;
    B += BK * N;

    for (int iDot = 0; iDot < BK; ++iDot) {
      for (int iTM = 0; iTM < TM; ++iTM) {
        regTM[iTM] = As[iDot * BM + tRow * TM + iTM];
      }
      for (int iTN = 0; iTN < TN; ++iTN) {
        regTN[iTN] = Bs[iDot * BN + iTN + tCol * TN];
      }

      for (int iTM = 0; iTM < TM; ++iTM) {
        for (int iTN = 0; iTN < TN; ++iTN) {
          threadResults[iTM * TN + iTN] += regTM[iTM] * regTN[iTN];
        }
      }
    }

    __syncthreads();
  }
  for (int iTM = 0; iTM < TM; iTM += 1) {
    for (int iTN = 0; iTN < TN; iTN += 4) {
      float4 tmp = reinterpret_cast<float4 *>(
          &C[(tRow * TM + iTM) * N + tCol * TN + iTN])[0];
      tmp.x = alpha * threadResults[iTM * TN + iTN + 0] + beta * tmp.x;
      tmp.y = alpha * threadResults[iTM * TN + iTN + 1] + beta * tmp.y;
      tmp.z = alpha * threadResults[iTM * TN + iTN + 2] + beta * tmp.z;
      tmp.w = alpha * threadResults[iTM * TN + iTN + 3] + beta * tmp.w;
      reinterpret_cast<float4 *>(
          &C[(tRow * TM + iTM) * N + tCol * TN + iTN])[0] = tmp;
    }
  }
}

// k29
template <const uint BM, const uint BN, const uint BK, const uint TM,
          const uint TN>
__global__ void sgemmResolveBankConflictsDmalt(int M, int N, int K, float alpha,
                                               float *A, float *B, float beta,
                                               float *C) {
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  float threadResults[TM * TN] = {0.0};
  float regTM[TM] = {0.0};
  float regTN[TN] = {0.0};

  const uint k = BN / TN;

  const uint bkRow = blockIdx.y;
  const uint bkCol = blockIdx.x;

  const uint tCol = threadIdx.x % k;
  const uint tRow = threadIdx.x / k;

  const uint innerColA = threadIdx.x % (BK / 4);
  const uint innerRowA = threadIdx.x / (BK / 4);
  const uint innerColB = threadIdx.x % (BN / 4);
  const uint innerRowB = threadIdx.x / (BN / 4);

  A += bkRow * K * BM;
  B += bkCol * BN;
  C += bkRow * N * BM + bkCol * BN;

  for (int bkIdx = 0; bkIdx < K; bkIdx += BK) {
    float4 tmp =
        reinterpret_cast<float4 *>(&A[innerRowA * K + innerColA * 4])[0];
    As[(innerColA * 4 + 0) * BM + innerRowA] = tmp.x;
    As[(innerColA * 4 + 1) * BM + innerRowA] = tmp.y;
    As[(innerColA * 4 + 2) * BM + innerRowA] = tmp.z;
    As[(innerColA * 4 + 3) * BM + innerRowA] = tmp.w;

    tmp = reinterpret_cast<float4 *>(&B[innerRowB * N + innerColB * 4])[0];
    Bs[innerRowB * BN + ((innerColB * 4 + 0) % TN) * k +
       (innerColB * 4 + 0) / TN] = tmp.x;
    Bs[innerRowB * BN + ((innerColB * 4 + 1) % TN) * k +
       (innerColB * 4 + 1) / TN] = tmp.y;
    Bs[innerRowB * BN + ((innerColB * 4 + 2) % TN) * k +
       (innerColB * 4 + 2) / TN] = tmp.z;
    Bs[innerRowB * BN + ((innerColB * 4 + 3) % TN) * k +
       (innerColB * 4 + 3) / TN] = tmp.w;
    __syncthreads();

    A += BK;
    B += BK * N;

    for (int iDot = 0; iDot < BK; ++iDot) {
      for (int iTM = 0; iTM < TM; ++iTM) {
        regTM[iTM] = As[iDot * BM + tRow * TM + iTM];
      }
      for (int iTN = 0; iTN < TN; ++iTN) {
        regTN[iTN] = Bs[iDot * BN + iTN * k + tCol];
      }

      for (int iTM = 0; iTM < TM; ++iTM) {
        for (int iTN = 0; iTN < TN; ++iTN) {
          threadResults[iTM * TN + iTN] += regTM[iTM] * regTN[iTN];
        }
      }
    }

    __syncthreads();
  }
  for (int iTM = 0; iTM < TM; iTM += 1) {
    for (int iTN = 0; iTN < TN; iTN += 4) {
      float4 tmp = reinterpret_cast<float4 *>(
          &C[(tRow * TM + iTM) * N + tCol * TN + iTN])[0];
      tmp.x = alpha * threadResults[iTM * TN + iTN + 0] + beta * tmp.x;
      tmp.y = alpha * threadResults[iTM * TN + iTN + 1] + beta * tmp.y;
      tmp.z = alpha * threadResults[iTM * TN + iTN + 2] + beta * tmp.z;
      tmp.w = alpha * threadResults[iTM * TN + iTN + 3] + beta * tmp.w;
      reinterpret_cast<float4 *>(
          &C[(tRow * TM + iTM) * N + tCol * TN + iTN])[0] = tmp;
    }
  }
}

// k40, k41, k42
template <const uint BM, const uint BN, const uint BK, const uint WM,
          const uint WN, const uint LM, const uint LN,
          const uint MIN_BLOCKS = 1>
__global__ void __launch_bounds__((BM * BN) / ((WM / LM) * (WN / LN)),
                                  MIN_BLOCKS)
    sgemmWarptilingDmalt(int M, int N, int K, float alpha, float *A, float *B,
                         float beta, float *C) {
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  constexpr uint TM = WM / LM;
  constexpr uint TN = WN / LN;

  float threadResults[TM * TN] = {0.0};
  float regTM[TM] = {0.0};
  float regTN[TN] = {0.0};

  const uint bkRow = blockIdx.y;
  const uint bkCol = blockIdx.x;

  const uint iWarp = threadIdx.x / 32;
  // warp grid is BN / WN x BM / WM
  const uint wN = BN / WN; // number of warp tiles in a block tile along N
  const uint wCol = iWarp % wN;
  const uint wRow = iWarp / wN;

  const uint iLane = threadIdx.x % 32;
  const uint lRow = iLane / LN;
  const uint lCol = iLane % LN;

  constexpr uint ls = 4; // load stride
  constexpr uint ltN =
      WN / ls / LN; // num of lane tiles in a warp tile along N; =4

  const uint innerColA = threadIdx.x % (BK / ls);
  const uint innerRowA = threadIdx.x / (BK / ls);
  const uint innerColB = threadIdx.x % (BN / ls);
  const uint innerRowB = threadIdx.x / (BN / ls);

  A += bkRow * K * BM;
  B += bkCol * BN;
  C += bkRow * N * BM + bkCol * BN;

  constexpr uint globalLoadIter = BK * TN * TM / BN / ls;
  // A rows covered by one pass of all threads (k10-style strided mapping)
  constexpr uint rowStrideA = (BM * BN) / (TM * TN) / (BK / ls);
  // B rows covered by one pass of all threads
  constexpr uint rowStrideB = (BM * BN) / (TM * TN) / (BN / ls);

  for (int bkIdx = 0; bkIdx < K; bkIdx += BK) {
    for (int i = 0; i != globalLoadIter; ++i) {
      const uint rowA = innerRowA + i * rowStrideA;
      float4 tmp =
          reinterpret_cast<float4 *>(&A[rowA * K + innerColA * 4])[0];
      As[(innerColA * 4 + 0) * BM + rowA] = tmp.x;
      As[(innerColA * 4 + 1) * BM + rowA] = tmp.y;
      As[(innerColA * 4 + 2) * BM + rowA] = tmp.z;
      As[(innerColA * 4 + 3) * BM + rowA] = tmp.w;

      const uint rowB = innerRowB + i * rowStrideB;
      reinterpret_cast<float4 *>(&Bs[rowB * BN + innerColB * 4])[0] =
          reinterpret_cast<float4 *>(&B[rowB * N + innerColB * 4])[0];
    }
    __syncthreads();
    A += BK;
    B += BK * N;

    for (int iDot = 0; iDot < BK; ++iDot) {
      for (int iTM = 0; iTM < TM; ++iTM) {
        regTM[iTM] = As[iDot * BM + wRow * WM + lRow * TM + iTM];
      }
      for (int ltCol = 0; ltCol < ltN; ++ltCol) { // lane tile column
#pragma unroll
        for (int i = 0; i < ls; ++i) {
          regTN[ltCol * ls + i] =
              Bs[iDot * BN + wCol * WN + ltCol * ls * LN + lCol * ls + i];
        }
      }
      for (int iTM = 0; iTM < TM; ++iTM) {
        for (int iTN = 0; iTN < TN; ++iTN) {
          threadResults[iTM * TN + iTN] += regTM[iTM] * regTN[iTN];
        }
      }
    }
    __syncthreads();
  }
  for (int ltCol = 0; ltCol < ltN; ++ltCol) { // lane tile column
    uint c = wCol * WN + ltCol * ls * LN + lCol * ls;
    for (int iTM = 0; iTM < TM; iTM += 1) {
      uint r = wRow * WM + lRow * TM + iTM;
      float4 tmp = reinterpret_cast<float4 *>(&C[r * N + c])[0];
      tmp.x = alpha * threadResults[iTM * TN + ltCol * ls + 0] + beta * tmp.x;
      tmp.y = alpha * threadResults[iTM * TN + ltCol * ls + 1] + beta * tmp.y;
      tmp.z = alpha * threadResults[iTM * TN + ltCol * ls + 2] + beta * tmp.z;
      tmp.w = alpha * threadResults[iTM * TN + ltCol * ls + 3] + beta * tmp.w;
      reinterpret_cast<float4 *>(&C[r * N + c])[0] = tmp;
    }
  }
}

// k43
template <const uint BM, const uint BN, const uint BK, const uint WM,
          const uint WN, const uint LM, const uint LN>
__global__ void sgemmWarptilingDmalt2(int M, int N, int K, float alpha,
                                      float *A, float *B, float beta,
                                      float *C) {
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  constexpr uint TM = WM / LM;
  constexpr uint TN = WN / LN;

  float threadResults[TM * TN] = {0.0};
  float regTM[TM] = {0.0};
  float regTN[TN] = {0.0};

  const uint bkRow = blockIdx.y;
  const uint bkCol = blockIdx.x;

  const uint iWarp = threadIdx.x / 32;
  // warp grid is BN / WN x BM / WM
  const uint wN = BN / WN; // number of warp tiles in a block tile along N
  const uint wCol = iWarp % wN;
  const uint wRow = iWarp / wN;

  const uint iLane = threadIdx.x % 32;
  const uint lRow = iLane / LN;
  const uint lCol = iLane % LN;

  constexpr uint ls = 4; // load stride
  constexpr uint ltN =
      WN / ls / LN; // num of lane tiles in a warp tile along N; =4

  const uint innerColA = threadIdx.x % (BK / ls);
  const uint innerRowA = threadIdx.x / (BK / ls);
  const uint innerColB = threadIdx.x % (BN / ls);
  const uint innerRowB = threadIdx.x / (BN / ls);

  A += bkRow * K * BM;
  B += bkCol * BN;
  C += bkRow * N * BM + bkCol * BN;

  constexpr uint globalLoadIter = BK * TN * TM / BN / ls;
  const uint qSwap = (iLane / 8) & 1;

  for (int bkIdx = 0; bkIdx < K; bkIdx += BK) {
    for (int i = 0; i != globalLoadIter; ++i) {
      float4 tmp = reinterpret_cast<float4 *>(
          &A[(innerRowA * globalLoadIter + i) * K + innerColA * 4])[0];
      As[(innerColA * 4 + 0) * BM + innerRowA * globalLoadIter + i] = tmp.x;
      As[(innerColA * 4 + 1) * BM + innerRowA * globalLoadIter + i] = tmp.y;
      As[(innerColA * 4 + 2) * BM + innerRowA * globalLoadIter + i] = tmp.z;
      As[(innerColA * 4 + 3) * BM + innerRowA * globalLoadIter + i] = tmp.w;

      reinterpret_cast<float4 *>(
          &Bs[(innerRowB * globalLoadIter + i) * BN + innerColB * 4])[0] =
          reinterpret_cast<float4 *>(
              &B[(innerRowB * globalLoadIter + i) * N + innerColB * 4])[0];
    }
    __syncthreads();
    A += BK;
    B += BK * N;

    for (int iDot = 0; iDot < BK; ++iDot) {
      for (int iTM = 0; iTM < TM; ++iTM) {
        regTM[iTM] = As[iDot * BM + wRow * WM + lRow * TM + iTM];
      }
      for (int ltCol = 0; ltCol < ltN; ++ltCol) { // lane tile column
        // for warp quarters 1 and 3 we swap the odd and even lane tiles to
        // reduce wavefronts by allowing the merges. The idea is based on the
        // following:
        // 1. LDS.128 is performed in 4 quarter-warps
        // 2. Quarter-warps could be merged into 1 wavefront if they read from
        // different banks. This is to be confirmed.
        // 3. Within the quarter-warp the broadcasts work as usual
        // 4. Between the quarters reading the same element is not broadcast
        // anymore So the idea is for quarters 1 and 3 to read the different 16
        // elements to enable merges (0, 1) and (2, 3). If the fix works, we
        // expect 4 -> 2 wavefronts reduction per the Bs load.
        int p = ltCol ^ qSwap;
#pragma unroll
        for (int i = 0; i < ls; ++i) {
          regTN[ltCol * ls + i] =
              Bs[iDot * BN + wCol * WN + p * ls * LN + lCol * ls + i];
        }
      }
      for (int iTM = 0; iTM < TM; ++iTM) {
        for (int iTN = 0; iTN < TN; ++iTN) {
          threadResults[iTM * TN + iTN] += regTM[iTM] * regTN[iTN];
        }
      }
    }
    __syncthreads();
  }
  for (int iTM = 0; iTM < TM; iTM += 1) {
    int r = wRow * WM + lRow * TM + iTM;
    for (int ltCol = 0; ltCol < ltN; ++ltCol) { // lane tile column
      int p = ltCol ^ qSwap;
      int c = wCol * WN + p * ls * LN + lCol * ls;
      float4 tmp = reinterpret_cast<float4 *>(&C[r * N + c])[0];
      tmp.x = alpha * threadResults[iTM * TN + ltCol * ls + 0] + beta * tmp.x;
      tmp.y = alpha * threadResults[iTM * TN + ltCol * ls + 1] + beta * tmp.y;
      tmp.z = alpha * threadResults[iTM * TN + ltCol * ls + 2] + beta * tmp.z;
      tmp.w = alpha * threadResults[iTM * TN + ltCol * ls + 3] + beta * tmp.w;
      reinterpret_cast<float4 *>(&C[r * N + c])[0] = tmp;
    }
  }
}
// ---------------------------------------------------------------------------
// Experiment: how much of kernel 25's win comes from compile-time geometry
// (full unroll + immediate shared offsets) rather than from data locality?
//
// Both variants keep the SHARED ALLOCATION STATIC at 32x32, so the only thing
// that changes versus 25 is what the compiler can resolve at compile time.
// Correctness requires the host to pass bs == 32.
// ---------------------------------------------------------------------------

// Kernel 30: full runtime geometry. `bs` replaces BLOCKSIZE everywhere, so the
// index math becomes integer div/mod and the inner loop cannot be unrolled.
__global__ void sgemm_shared_mem_block_runtime_dmalt(int M, int N, int K,
                                                     float alpha,
                                                     const float *A,
                                                     const float *B, float beta,
                                                     float *C, int bs) {

  __shared__ float As[32 * 32];
  __shared__ float Bs[32 * 32];

  const uint bkRow = blockIdx.x;
  const uint bkCol = blockIdx.y;

  const uint tCol = threadIdx.x % bs; // runtime modulo
  const uint tRow = threadIdx.x / bs; // runtime division

  A += bkRow * bs * K;
  B += bkCol * bs;
  C += bs * (bkRow * N + bkCol);

  float acc = 0.0;
  for (int bkIdx = 0; bkIdx < K; bkIdx += bs) {
    As[tRow * bs + tCol] = A[tRow * K + tCol];
    Bs[tRow * bs + tCol] = B[tRow * N + tCol];
    __syncthreads();

    A += bs;
    B += bs * N;

    for (int i = 0; i < bs; i++) {
      acc += As[tRow * bs + i] * Bs[i * bs + tCol];
    }
    __syncthreads();
  }
  C[tRow * N + tCol] = alpha * acc + C[tRow * N + tCol] * beta;
}

// Kernel 31: identical to 25 EXCEPT the inner loop trip count comes from `bs`.
// All index arithmetic stays compile-time. This isolates the unrolling effect
// alone, with no integer div/mod and no runtime strides.
template <const uint BLOCKSIZE>
__global__ void
sgemm_shared_mem_block_nounroll_dmalt(int M, int N, int K, float alpha,
                                      const float *A, const float *B,
                                      float beta, float *C, int bs) {

  __shared__ float As[BLOCKSIZE * BLOCKSIZE];
  __shared__ float Bs[BLOCKSIZE * BLOCKSIZE];

  const uint bkRow = blockIdx.x;
  const uint bkCol = blockIdx.y;

  const uint tCol = threadIdx.x % BLOCKSIZE;
  const uint tRow = threadIdx.x / BLOCKSIZE;

  A += bkRow * BLOCKSIZE * K;
  B += bkCol * BLOCKSIZE;
  C += BLOCKSIZE * (bkRow * N + bkCol);

  float acc = 0.0;
  for (int bkIdx = 0; bkIdx < K; bkIdx += BLOCKSIZE) {
    As[tRow * BLOCKSIZE + tCol] = A[tRow * K + tCol];
    Bs[tRow * BLOCKSIZE + tCol] = B[tRow * N + tCol];
    __syncthreads();

    A += BLOCKSIZE;
    B += BLOCKSIZE * N;

    for (int i = 0; i < bs; i++) { // runtime trip count, everything else static
      acc += As[tRow * BLOCKSIZE + i] * Bs[i * BLOCKSIZE + tCol];
    }
    __syncthreads();
  }
  C[tRow * N + tCol] = alpha * acc + C[tRow * N + tCol] * beta;
}
template <const uint BLOCKSIZE, const uint STRIDE>
__global__ void alignment_experiment(int M, int N, int K, float alpha,
                                     const float *A, const float *B, float beta,
                                     float *C) {

  // Rows of As are STRIDE floats apart; only the first BLOCKSIZE of each are
  // used.
  __shared__ float As[BLOCKSIZE * STRIDE];
  __shared__ float Bs[BLOCKSIZE * BLOCKSIZE];

  const uint bkRow = blockIdx.x;
  const uint bkCol = blockIdx.y;

  const uint tCol = threadIdx.x % BLOCKSIZE; // thread column
  const uint tRow = threadIdx.x / BLOCKSIZE; // thread row

  A += bkRow * BLOCKSIZE * K;
  B += bkCol * BLOCKSIZE;
  C += BLOCKSIZE * (bkRow * N + bkCol);

  float acc = 0.0;
  for (int bkIdx = 0; bkIdx < K; bkIdx += BLOCKSIZE) {
    As[tRow * STRIDE + tCol] = A[tRow * K + tCol];
    Bs[tRow * BLOCKSIZE + tCol] = B[tRow * N + tCol];
    __syncthreads();

    A += BLOCKSIZE;
    B += BLOCKSIZE * N;

    for (int i = 0; i < BLOCKSIZE; i++) {
      acc += As[tRow * STRIDE + i] * Bs[i * BLOCKSIZE + tCol];
    }
    __syncthreads();
  }
  C[tRow * N + tCol] = alpha * acc + C[tRow * N + tCol] * beta;
}

// Coalesced kernel with the row length of A known at compile time (KDIM).
// The launcher must pass K == KDIM. With ASSUME_ALIGNED the compiler is also
// told that the pointer A is 16-byte aligned.
template <const uint BLOCKSIZE, const uint KDIM, const bool ASSUME_ALIGNED>
__global__ void sgemm_coalesce_static_k_dmalt(int M, int N, int K, float alpha,
                                              const float *A, const float *B,
                                              float beta, float *C) {
  const uint iRow = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);
  const uint iCol = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);

  if (ASSUME_ALIGNED) {
    A = static_cast<const float *>(__builtin_assume_aligned(A, 16));
  }

  if (iRow < M && iCol < N) {
    float acc = 0.0;
    for (int i = 0; i < KDIM; i++) {
      acc += A[iRow * KDIM + i] * B[i * N + iCol];
    }
    C[iRow * N + iCol] = alpha * acc + beta * C[iRow * N + iCol];
  }
}

// Shared memory blocking with the rows of As starting OFFSET floats into the
// array, so OFFSET = 1 puts every row 4 bytes past a 16-byte boundary.
template <const uint BLOCKSIZE, const uint OFFSET>
__global__ void sgemm_shared_mem_block_offset_dmalt(int M, int N, int K,
                                                    float alpha, const float *A,
                                                    const float *B, float beta,
                                                    float *C) {

  __shared__ float As[BLOCKSIZE * BLOCKSIZE + OFFSET];
  __shared__ float Bs[BLOCKSIZE * BLOCKSIZE];

  const uint bkRow = blockIdx.x;
  const uint bkCol = blockIdx.y;

  const uint tCol = threadIdx.x % BLOCKSIZE; // thread column
  const uint tRow = threadIdx.x / BLOCKSIZE; // thread row

  A += bkRow * BLOCKSIZE * K;
  B += bkCol * BLOCKSIZE;
  C += BLOCKSIZE * (bkRow * N + bkCol);

  float acc = 0.0;
  for (int bkIdx = 0; bkIdx < K; bkIdx += BLOCKSIZE) {
    As[OFFSET + tRow * BLOCKSIZE + tCol] = A[tRow * K + tCol];
    Bs[tRow * BLOCKSIZE + tCol] = B[tRow * N + tCol];
    __syncthreads();

    A += BLOCKSIZE;
    B += BLOCKSIZE * N;

    for (int i = 0; i < BLOCKSIZE; i++) {
      acc += As[OFFSET + tRow * BLOCKSIZE + i] * Bs[i * BLOCKSIZE + tCol];
    }
    __syncthreads();
  }
  C[tRow * N + tCol] = alpha * acc + C[tRow * N + tCol] * beta;
}
