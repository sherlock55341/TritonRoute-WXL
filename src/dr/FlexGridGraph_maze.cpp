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

#include "dr/FlexGridGraph.h"
#include "dr/FlexDR.h"

using namespace std;
using namespace fr;

void FlexGridGraph::expand(const FlexWavefrontGrid& currGrid, frDirEnum dir, const FlexMazeIdx& nextIdx,
                           const SearchTarget& target, const frPoint& centerPt) {
  const auto length = getEdgeLength(currGrid.x(), currGrid.y(), currGrid.z(), dir);
  const auto nextEstCost = getEstCost(nextIdx, target, dir);
  const auto nextPathCost = getNextPathCost(currGrid, dir, length);
  frPoint currPt;
  getPoint(currPt, nextIdx.x(), nextIdx.y());
  const auto currDist = abs(currPt.x() - centerPt.x()) + abs(currPt.y() - centerPt.y());

  // vlength calculation
  frCoord currVLengthX = 0;
  frCoord currVLengthY = 0;
  currGrid.getVLength(currVLengthX, currVLengthY);
  auto nextVLengthX = currVLengthX;
  auto nextVLengthY = currVLengthY;
  bool nextIsPrevViaUp = currGrid.isPrevViaUp();
  if (dir == frDirEnum::U || dir == frDirEnum::D) {
    nextVLengthX = 0;
    nextVLengthY = 0;
    nextIsPrevViaUp = (dir == frDirEnum::D); // up via if current path goes down
  } else {
    if (currVLengthX != std::numeric_limits<frCoord>::max() &&
        currVLengthY != std::numeric_limits<frCoord>::max()) {
      if (dir == frDirEnum::W || dir == frDirEnum::E) {
        nextVLengthX += length;
      } else { 
        nextVLengthY += length;
      }
    }
  }
  
  FlexWavefrontGrid next(nextIdx.x(), nextIdx.y(), nextIdx.z(), nextVLengthX, nextVLengthY,
                         nextIsPrevViaUp, currDist, nextPathCost, nextPathCost + nextEstCost,
                         currGrid.getBackTraceBuffer());
  const auto tailDir = next.shiftAddBuffer(dir);
  if (tailDir != frDirEnum::UNKNOWN) {
    const auto tail = getTailIdx(currGrid);
    const auto previous = getPrevAstarNodeDir(tail.x(), tail.y(), tail.z());
    if (previous != frDirEnum::UNKNOWN && previous != tailDir) {
      return;
    }
    setPrevAstarNodeDir(tail.x(), tail.y(), tail.z(), tailDir);
  }
  wavefront.push(next);
}

void FlexGridGraph::expandWavefront(const FlexWavefrontGrid& grid, const SearchTarget& target,
                                    const frPoint& center) {
  // Preserve insertion order for equal priorities. reverse advances to the
  // neighbor and returns the direction back to this cell.
  for (auto dir : {frDirEnum::N, frDirEnum::E, frDirEnum::S,
                   frDirEnum::W, frDirEnum::U, frDirEnum::D}) {
    auto x = grid.x(), y = grid.y(), z = grid.z();
    if (!hasEdge(x, y, z, dir)) {
      continue;
    }
    auto back = dir;
    reverse(x, y, z, back);
    if (grid.getLastDir() == back || isSrc(x, y, z) ||
        getPrevAstarNodeDir(x, y, z) != frDirEnum::UNKNOWN) {
      continue;
    }
    expand(grid, dir, FlexMazeIdx(x, y, z), target, center);
  }
}

frCost FlexGridGraph::getEstCost(const FlexMazeIdx& src, const SearchTarget& target, frDirEnum dir) {
  // bend cost
  int bendCnt = 0;
  int forbiddenPenalty = 0;
  frPoint srcPoint;
  getPoint(srcPoint, src.x(), src.y());
  const auto height = getZHeight(src.z());
  const auto minCostX = max(max(target.low.x() - srcPoint.x(), srcPoint.x() - target.high.x()), 0);
  const auto minCostY = max(max(target.low.y() - srcPoint.y(), srcPoint.y() - target.high.y()), 0);
  const auto minCostZ = max(max(target.lowHeight - height, height - target.highHeight), 0);

  bendCnt += (minCostX && dir != frDirEnum::UNKNOWN && dir != frDirEnum::E && dir != frDirEnum::W) ? 1 : 0;
  bendCnt += (minCostY && dir != frDirEnum::UNKNOWN && dir != frDirEnum::S && dir != frDirEnum::N) ? 1 : 0;
  bendCnt += (minCostZ && dir != frDirEnum::UNKNOWN && dir != frDirEnum::U && dir != frDirEnum::D) ? 1 : 0;
  // Only the late GF14 boundary-pin penalty looks one step ahead.
  if (target.singlePoint && getTech()->isGF14() && drWorker &&
      drWorker->getDRIter() >= 30 && drWorker->getRipupMode() == 0) {
    auto gridX = src.x(), gridY = src.y(), gridZ = src.z();
    getNextGrid(gridX, gridY, gridZ, dir);
    if (gridZ == target.lowLayer && isValid(gridX, gridY, gridZ)) {
      frPoint nextPoint;
      getPoint(nextPoint, gridX, gridY);
      auto layerNum = (gridZ + 1) * 2;
      auto layer = getDesign()->getTech()->getLayer(layerNum);
      bool isH = (layer->getDir() == frPrefRoutingDirEnum::frcHorzPrefRoutingDir);
      if (isH) {
        auto gap = abs(nextPoint.y() - target.low.y());
        if (gap &&
            (getDesign()->getTech()->isVia2ViaForbiddenLen(gridZ, false, false, false, gap, false) || layerNum - 2 < getTech()->bottomRoutingLayer()) &&
            (getDesign()->getTech()->isVia2ViaForbiddenLen(gridZ, true, true, false, gap, false) || layerNum + 2 > getDesign()->getTech()->getTopLayerNum())) {
          forbiddenPenalty = layer->getPitch() * ggDRCCost * 20;
        }
      } else {
        auto gap = abs(nextPoint.x() - target.low.x());
        if (gap &&
            (getDesign()->getTech()->isVia2ViaForbiddenLen(gridZ, false, false, true, gap, false) || layerNum - 2 < getTech()->bottomRoutingLayer()) &&
            (getDesign()->getTech()->isVia2ViaForbiddenLen(gridZ, true, true, true, gap, false) || layerNum + 2 > getDesign()->getTech()->getTopLayerNum())) {
          forbiddenPenalty = layer->getPitch() * ggDRCCost * 20;
        }
      }
    }
  }

  return (minCostX + minCostY + minCostZ + bendCnt + forbiddenPenalty);

}

frDirEnum FlexGridGraph::getLastDir(const std::bitset<WAVEFRONTBITSIZE> &buffer) {
  auto currDirVal = buffer.to_ulong() & 0b111u;
  return static_cast<frDirEnum>(currDirVal);
}

namespace {
// A predecessor is one step opposite the direction recorded during expansion.
void stepGrid(frMIdx& x, frMIdx& y, frMIdx& z, frDirEnum direction, int step) {
  switch (direction) {
    case frDirEnum::E: x += step; break;
    case frDirEnum::W: x -= step; break;
    case frDirEnum::N: y += step; break;
    case frDirEnum::S: y -= step; break;
    case frDirEnum::U: z += step; break;
    case frDirEnum::D: z -= step; break;
    default: break;
  }
}
} // namespace

void FlexGridGraph::getNextGrid(frMIdx& x, frMIdx& y, frMIdx& z, frDirEnum direction) {
  stepGrid(x, y, z, direction, 1);
}

void FlexGridGraph::getPrevGrid(frMIdx& x, frMIdx& y, frMIdx& z, frDirEnum direction) const {
  stepGrid(x, y, z, direction, -1);
}

frCost FlexGridGraph::getNextPathCost(const FlexWavefrontGrid& grid, frDirEnum dir, frCoord length) {
  const auto x = grid.x();
  const auto y = grid.y();
  const auto z = grid.z();
  const auto previous = grid.getLastDir();
  auto cost = grid.getPathCost();
  if (previous != dir && previous != frDirEnum::UNKNOWN) {
    ++cost;
  }

  const bool via = dir == frDirEnum::U || dir == frDirEnum::D;
  const bool previousViaDown = !grid.isPrevViaUp();
  if (via) {
    frCoord xLength, yLength;
    grid.getVLength(xLength, yLength);
    const bool down = dir == frDirEnum::D;
    auto forbidden = [&](bool alongX, frCoord span) {
      return getTech()->isVia2ViaForbiddenLen(z, previousViaDown, down, alongX, span);
    };
    bool violation = false;
    if (xLength == 0 && yLength > 0) {
      violation = forbidden(false, yLength);
    } else if (xLength > 0 && yLength == 0) {
      violation = forbidden(true, xLength);
    } else if (xLength > 0 && yLength > 0) {
      violation = forbidden(false, yLength) && forbidden(true, xLength);
    }
    if (violation) {
      cost += (drWorker && drWorker->getDRIter() >= 3 ? ggMarkerCost : ggDRCCost) * length;
    }
  } else if (previous != dir) {
    // The turn-length penalty applies to an incoming planar segment and a planar step.
    const bool alongX = previous == frDirEnum::W || previous == frDirEnum::E;
    const bool alongY = previous == frDirEnum::S || previous == frDirEnum::N;
    if (alongX || alongY) {
      frCoord xLength, yLength;
      grid.getVLength(xLength, yLength);
      if (getTech()->isViaForbiddenTurnLen(z, previousViaDown, alongX, alongX ? xLength : yLength)) {
        cost += (drWorker && drWorker->getDRIter() >= 3 ? ggDRCCost : ggMarkerCost) * length;
      }
    }
  }

  const auto penalties = getRoutingCosts(x, y, z, dir);
  cost += length
          + (hasGridCost(x, y, z, dir) ? GRIDCOST * length : 0)
          + (penalties.drc ? ggDRCCost * length : 0)
          + (penalties.marker ? ggMarkerCost * length : 0)
          + (penalties.shape ? SHAPECOST * length : 0)
          + (hasGuide(x, y, z, dir) ? 0 : GUIDECOST * length);
  if (isBlocked(x, y, z, dir)) {
    cost += BLOCKCOST * getTech()->getLayer(getLayerNum(z))->getWidth() * 20;
  }
  return cost;
}

FlexMazeIdx FlexGridGraph::getTailIdx(const FlexWavefrontGrid& grid) const {
  // The first step back from the new neighbor always lands on grid.
  auto x = grid.x(), y = grid.y(), z = grid.z();
  auto history = grid.getBackTraceBuffer();
  for (int i = 1; i < WAVEFRONTBUFFERSIZE; ++i) {
    getPrevGrid(x, y, z, static_cast<frDirEnum>(history.to_ulong() & directionMask));
    history >>= DIRBITSIZE;
  }
  return FlexMazeIdx(x, y, z);
}

// Traceback adds each traversed cell to the connected component. The route path
// records direction changes and the final endpoint.
void FlexGridGraph::traceBackPath(const FlexWavefrontGrid &currGrid, vector<FlexMazeIdx> &path, vector<FlexMazeIdx> &root,
                                  FlexMazeIdx &ccMazeIdx1, FlexMazeIdx &ccMazeIdx2) {
  bool logTrace = false;
  if (logTrace) {
    cout << "    start traceBackPath...\n";
  }
  frDirEnum prevDir = frDirEnum::UNKNOWN, currDir = frDirEnum::UNKNOWN;
  int currX = currGrid.x(), currY = currGrid.y(), currZ = currGrid.z();
  // Start at the destination. The wavefront stores the most recent directions.
  auto backTraceBuffer = currGrid.getBackTraceBuffer();
  for (int i = 0; i < WAVEFRONTBUFFERSIZE; ++i) {
    if (isSrc(currX, currY, currZ)) {
      break;
    }
    currDir = getLastDir(backTraceBuffer);
    backTraceBuffer >>= DIRBITSIZE;
    if (currDir == frDirEnum::UNKNOWN) {
      cout << "Warning: unexpected direction in tracBackPath\n";
      break;
    }
    root.push_back(FlexMazeIdx(currX, currY, currZ));
    if (currDir != prevDir) {
      path.push_back(FlexMazeIdx(currX, currY, currZ));
      if (logTrace) {
        cout <<" -- (" <<currX <<", " <<currY <<", " <<currZ <<")";
      }
    }
    getPrevGrid(currX, currY, currZ, currDir);
    prevDir = currDir;
  }
  // Continue from the current cell using its grid predecessors.
  while (isSrc(currX, currY, currZ) == false) {
    currDir = getPrevAstarNodeDir(currX, currY, currZ);
    root.push_back(FlexMazeIdx(currX, currY, currZ));
    if (currDir == frDirEnum::UNKNOWN) {
      cout << "Warning: unexpected direction in tracBackPath\n";
      break;
    }
    if (currDir != prevDir) {
      path.push_back(FlexMazeIdx(currX, currY, currZ));
      if (logTrace) {
        cout <<" -- (" <<currX <<", " <<currY <<", " <<currZ <<")";
      }
    }
    getPrevGrid(currX, currY, currZ, currDir);
    prevDir = currDir;
  }
  // Append the last point to the accumulated path, then update its bounds.
  if (!path.empty()) {
    path.push_back(FlexMazeIdx(currX, currY, currZ));
    if (logTrace) {
      cout <<" -- (" <<currX <<", " <<currY <<", " <<currZ <<")";
    }
  }
  for (auto &mi: path) {
    ccMazeIdx1.set(min(ccMazeIdx1.x(), mi.x()),
                   min(ccMazeIdx1.y(), mi.y()),
                   min(ccMazeIdx1.z(), mi.z()));
    ccMazeIdx2.set(max(ccMazeIdx2.x(), mi.x()),
                   max(ccMazeIdx2.y(), mi.y()),
                   max(ccMazeIdx2.z(), mi.z()));
  }
  if (logTrace) {
    cout <<endl;
  }
}

bool FlexGridGraph::search(vector<FlexMazeIdx> &connComps, drPin* nextPin, vector<FlexMazeIdx> &path,
                           FlexMazeIdx &ccMazeIdx1, FlexMazeIdx &ccMazeIdx2, const frPoint &centerPt) {
  bool logSearch = false;
  int visitedCount = 0;

  // Bound the destination pin across all of its access points.
  frMIdx xDim, yDim, zDim;
  getDim(xDim, yDim, zDim);
  FlexMazeIdx dstMin(xDim - 1, yDim - 1, zDim - 1);
  FlexMazeIdx dstMax(0, 0, 0);
  FlexMazeIdx accessIdx;
  for (auto &accessPattern: nextPin->getAccessPatterns()) {
    accessPattern->getMazeIdx(accessIdx);
    dstMin.set(min(dstMin.x(), accessIdx.x()),
               min(dstMin.y(), accessIdx.y()),
               min(dstMin.z(), accessIdx.z()));
    dstMax.set(max(dstMax.x(), accessIdx.x()),
               max(dstMax.y(), accessIdx.y()),
               max(dstMax.z(), accessIdx.z()));
  }

  SearchTarget target;
  getPoint(target.low, dstMin.x(), dstMin.y());
  getPoint(target.high, dstMax.x(), dstMax.y());
  target.lowHeight = getZHeight(dstMin.z());
  target.highHeight = getZHeight(dstMax.z());
  target.lowLayer = dstMin.z();
  target.singlePoint = dstMin == dstMax;

  // Equal-priority entries have no further tie-breaker. Keep the source insertion order.
  wavefront.cleanup();
  frPoint sourcePoint;
  for (auto &source: connComps) {
    if (isDst(source.x(), source.y(), source.z())) {
      if (logSearch) {
        cout <<"message: astarSearch dst covered (" <<source.x() <<", " <<source.y() <<", " <<source.z() <<")" <<endl;
      }
      path.push_back(FlexMazeIdx(source.x(), source.y(), source.z()));
      return true;
    }
    getPoint(sourcePoint, source.x(), source.y());
    frCoord centerDistance = abs(sourcePoint.x() - centerPt.x()) + abs(sourcePoint.y() - centerPt.y());
    // A source has no previous via or turn.
    constexpr frCoord noPreviousLength = std::numeric_limits<frCoord>::max();
    FlexWavefrontGrid sourceGrid(source.x(), source.y(), source.z(),
                                 noPreviousLength, noPreviousLength, true,
                                 centerDistance, 0, getEstCost(source, target, frDirEnum::UNKNOWN));
    wavefront.push(sourceGrid);
    if (logSearch) {
      cout <<"src add to wavefront (" <<source.x() <<", " <<source.y() <<", " <<source.z() <<")" <<endl;
    }
  }
  while (!wavefront.empty()) {
    auto current = wavefront.top();
    wavefront.pop();
    if (getPrevAstarNodeDir(current.x(), current.y(), current.z()) != frDirEnum::UNKNOWN) {
      continue;
    }

    if (logSearch) {
      ++visitedCount;
    }
    if (isDst(current.x(), current.y(), current.z())) {
      traceBackPath(current, path, connComps, ccMazeIdx1, ccMazeIdx2);
      if (logSearch) {
        cout << "path found. stepCnt = " << visitedCount << "\n";
      }
      return true;
    }
    expandWavefront(current, target, centerPt);
  }
  return false;
}
