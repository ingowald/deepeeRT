// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stdint.h>

namespace miniapp {

  /*! TinyMT32: a small-state (127-bit) variant of the Mersenne
      Twister, by Saito and Matsumoto. Much cheaper to seed and to
      keep around than std::mt19937 (16 bytes of state instead of
      ~2.5KB). Uses the reference implementation's default parameter
      set, so a given seed always produces the same sequence. */
  struct TinyMT32 {
    TinyMT32(uint32_t seed) { init(seed); }

    /*! next 32-bit random number */
    uint32_t nextUInt()
    {
      nextState();
      return temper();
    }

    /*! uniformly distributed double in [0,1) */
    double nextDouble() { return nextUInt() * (1.0/4294967296.0); }

    /*! uniformly distributed double in [lo,hi) */
    double uniform(double lo, double hi)
    { return lo + (hi-lo)*nextDouble(); }

  private:
    enum : uint32_t {
      MAT1 = 0x8f7011ee,
      MAT2 = 0xfc78ff1f,
      TMAT = 0x3793fdff,
      MASK = 0x7fffffff
    };

    void init(uint32_t seed)
    {
      s[0] = seed;
      s[1] = MAT1;
      s[2] = MAT2;
      s[3] = TMAT;
      for (uint32_t i=1;i<8;i++)
        s[i&3] ^= i + 1812433253u * (s[(i-1)&3] ^ (s[(i-1)&3] >> 30));
      // period certification: all-zero state would be a fixed point
      if ((s[0] & MASK) == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0) {
        s[0] = 'T'; s[1] = 'I'; s[2] = 'N'; s[3] = 'Y';
      }
      for (int i=0;i<8;i++)
        nextState();
    }

    void nextState()
    {
      uint32_t y = s[3];
      uint32_t x = (s[0] & MASK) ^ s[1] ^ s[2];
      x ^= (x << 1);
      y ^= (y >> 1) ^ x;
      s[0] = s[1];
      s[1] = s[2];
      s[2] = x ^ (y << 10);
      s[3] = y;
      const uint32_t m = 0u - (y & 1u);
      s[1] ^= m & MAT1;
      s[2] ^= m & MAT2;
    }

    uint32_t temper() const
    {
      uint32_t t0 = s[3];
      uint32_t t1 = s[0] + (s[2] >> 8);
      t0 ^= t1;
      t0 ^= (0u - (t1 & 1u)) & TMAT;
      return t0;
    }

    uint32_t s[4];
  };

}
