/* Authors: Lutong Wang and Bangqi Xu */
/*
 * Copyright (c) 2019, The Regents of the University of California
 * All rights reserved.
 * 
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *     * Redistributions of source code must retain the above copyright
 *       notice, this list of conditions and the following disclaimer.
 *     * Redistributions in binary form must reproduce the above copyright
 *       notice, this list of conditions and the following disclaimer in the
 *       documentation and/or other materials provided with the distribution.
 *     * Neither the name of the University nor the
 *       names of its contributors may be used to endorse or promote products
 *       derived from this software without specific prior written permission.
 * 
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE REGENTS BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#ifndef _FLEX_WF_H
#define _FLEX_WF_H

#include <queue>
#include <cstdint>
#include <limits>
#include <bitset>
#include <vector>
#include "frBaseTypes.h"
#include "dr/FlexMazeTypes.h"
#include <memory>
#include "global.h"

namespace fr {
  class FlexWavefrontGrid {
  public:
    FlexWavefrontGrid() = default;
    FlexWavefrontGrid(int x, int y, int z, frCoord viaX, frCoord viaY,
                      bool viaUp, frCoord distance, frCost path, frCost total,
                      std::bitset<WAVEFRONTBITSIZE> history = {})
        : xIdx(x), yIdx(y), zIdx(z), pathCost(path), cost(total),
          vLengthX(viaX), vLengthY(viaY), dist(distance), prevViaUp(viaUp),
          backTraceBuffer(history.to_ulong()) {}

    // priority_queue puts the highest-priority grid at the top.
    bool operator<(const FlexWavefrontGrid& other) const {
      if (cost != other.cost) {
        return cost > other.cost;
      }
      if (dist != other.dist) {
        return dist > other.dist; // closer to the pin gravity center
      }
      if (zIdx != other.zIdx) {
        return zIdx < other.zIdx; // higher routing layer
      }
      return pathCost < other.pathCost; // deeper path first
    }
    // getters
    frMIdx x() const {
      return xIdx;
    }
    frMIdx y() const {
      return yIdx;
    }
    frMIdx z() const {
      return zIdx;
    }
    frCost getPathCost() const {
      return pathCost;
    }
    frCost getCost() const {
      return cost;
    }
    std::bitset<WAVEFRONTBITSIZE> getBackTraceBuffer() const {
      return backTraceBuffer;
    }
    void getVLength(frCoord &vLengthXIn, frCoord &vLengthYIn) const {
      vLengthXIn = vLengthX;
      vLengthYIn = vLengthY;
    }
    bool isPrevViaUp() const {
      return prevViaUp;
    }
    frDirEnum getLastDir() const {
      return static_cast<frDirEnum>(backTraceBuffer & ((1u << DIRBITSIZE) - 1));
    }
    frDirEnum shiftAddBuffer(frDirEnum dir) {
      const auto oldest = backTraceBuffer >> (WAVEFRONTBITSIZE - DIRBITSIZE);
      constexpr unsigned mask = (1u << WAVEFRONTBITSIZE) - 1;
      backTraceBuffer = ((backTraceBuffer << DIRBITSIZE) | static_cast<unsigned>(dir)) & mask;
      return static_cast<frDirEnum>(oldest);
    }

  private:
    frMIdx xIdx = -1, yIdx = -1, zIdx = -1;
    frCost pathCost = 0;
    frCost cost = 0; // path + estimated cost
    frCoord vLengthX = std::numeric_limits<frCoord>::max();
    frCoord vLengthY = std::numeric_limits<frCoord>::max();
    frCoord dist = 0; // distance to maze center
    bool prevViaUp = false;
    // Keep the recent directions beside the via flag in each queue entry.
    static_assert(WAVEFRONTBITSIZE <= 8);
    std::uint8_t backTraceBuffer = 0;
  };

  class myPriorityQueue: public std::priority_queue<FlexWavefrontGrid> {
  public:
    void cleanup() {
      this->c.clear();
    }
    void fit() {
      this->c.clear();
      this->c.shrink_to_fit();
    }
    void init(int val) {
      this->c.reserve(val);
    }
  };

  class FlexWavefront {
  public:
    bool empty() const {
      return wavefrontPQ.empty();
    }
    const FlexWavefrontGrid& top() const {
      return wavefrontPQ.top();
    }
    void pop() {
      wavefrontPQ.pop();
    }
    void push(const FlexWavefrontGrid &in) {
      wavefrontPQ.push(in);
    }
    unsigned int size() const {
      return wavefrontPQ.size();
    }
    void cleanup() {
      wavefrontPQ.cleanup();
    }
    void fit() {
      wavefrontPQ.fit();
    }
  protected:
    myPriorityQueue wavefrontPQ;
  };
}

#endif
