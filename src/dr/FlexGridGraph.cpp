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
#include <iostream>
#include <map>
#include <fstream>

using namespace std;
using namespace fr;

void FlexGridGraph::initGrids(const map<frCoord, map<frLayerNum, frTrackPattern* > > &xMap,
                              const map<frCoord, map<frLayerNum, frTrackPattern* > > &yMap,
                              const map<frLayerNum, frPrefRoutingDirEnum> &zMap,
                              bool followGuide) {
  initializeCells(xMap, yMap, zMap, followGuide, AStarStorage::allocate);
}

void FlexGridGraph::initializeCells(const map<frCoord, map<frLayerNum, frTrackPattern* > > &xMap,
                                    const map<frCoord, map<frLayerNum, frTrackPattern* > > &yMap,
                                    const map<frLayerNum, frPrefRoutingDirEnum> &zMap,
                                    bool followGuide, AStarStorage storage) {
  bool enableOutput = false;
  // initialize coord vectors
  xCoords.clear();
  yCoords.clear();
  zCoords.clear();
  zHeights.clear();
  zDirs.clear();
  for (auto &[k, v]: xMap) {
    xCoords.push_back(k);
  }
  for (auto &[k, v]: yMap) {
    yCoords.push_back(k);
  }
  frCoord zHeight = 0;
  for (auto &[k, v]: zMap) {
    zCoords.push_back(k);

      zHeight += getTech()->getLayer(k)->getPitch() * VIACOST;
    zHeights.push_back(zHeight);
    zDirs.push_back((v == frPrefRoutingDirEnum::frcHorzPrefRoutingDir));

  }
  // initialize all grids
  frMIdx xDim, yDim, zDim;
  getDim(xDim, yDim, zDim);
  bits.clear();
  bits.resize(xDim*yDim*zDim, 0);
  astarCosts.clear();
  srcs.clear();
  dsts.clear();
  if (storage == AStarStorage::allocate) {
    astarCosts.resize(bits.size(), UINT_MAX);
  }
  initPrevDirs(bits.size());
  srcs.resize(xDim*yDim*zDim, 0);
  dsts.resize(xDim*yDim*zDim, 0);
  guides.clear();
  if (followGuide) {
    guides.resize(xDim*yDim*zDim, 0);
  } else {
    guides.resize(xDim*yDim*zDim, 1);
  }

  if (enableOutput) {
    cout <<"x ";
    for (auto &k: xCoords) {
      cout <<" " <<k;
    }
    cout <<endl;
    cout <<"y ";   
    for (auto &k: yCoords) {
      cout <<" " <<k;
    }
    cout <<endl;
    cout <<"z ";   
    for (auto &k: zCoords) {
      cout <<" " <<k;
    }
    cout <<endl;
    cout <<"z height ";   
    for (auto &k: zHeights) {
      cout <<" " <<k;
    }
    cout <<endl;
  }
}

void FlexGridGraph::initEdges(const map<frCoord, map<frLayerNum, frTrackPattern* > > &xMap,
                              const map<frCoord, map<frLayerNum, frTrackPattern* > > &yMap,
                              const map<frLayerNum, frPrefRoutingDirEnum> &zMap,
                              const frBox &bbox, bool initDR) {
  // A missing layer and a null track pattern are different. The latter
  // represents an off-grid coordinate that may be usable at extra cost.
  struct Crossing {
    bool upper;
    bool offGrid;
    bool nonPreferred;
  };
  vector<Crossing> crossings;
  crossings.reserve(max(xMap.size(), yMap.size()));
  const auto* tech = getTech();
  frMIdx z = -1;
  for (const auto& [layer, direction] : zMap) {
    ++z;
    const bool horizontal = direction == frcHorzPrefRoutingDir;
    if (!horizontal && direction != frcVertPrefRoutingDir) {
      continue;
    }
    const bool enabled = layer >= tech->bottomRoutingLayer() && layer <= tech->topRoutingLayer();
    const bool allowNonPreferred = enabled && tech->useNonPreferredTracks();
    const auto upper = layer + 2;
    const auto adjacent = upper <= tech->getTopLayerNum() ? upper :
                          (layer - 2 >= tech->getBottomLayerNum() ? layer - 2 : layer);
    const bool onGridOnly = tech->getLayer(layer)->getLef58RightWayOnGridOnlyConstraint() != nullptr;
    const bool adjacentOnGridOnly = tech->getLayer(adjacent)->getLef58RightWayOnGridOnlyConstraint() != nullptr;

    // Resolve each crossing once per layer, then walk contiguous cells in
    // the grid's preferred direction. Each cell owns its E, N and U bits.
    const auto& tracks = horizontal ? yMap : xMap;
    const auto& perpendicular = horizontal ? xMap : yMap;
    crossings.clear();
    for (const auto& entry : perpendicular) {
      const auto& layers = entry.second;
      const auto it = layers.find(upper);
      const bool found = it != layers.end();
      const bool offGrid = found && it->second == nullptr;
      const bool nonPreferred = allowNonPreferred &&
                                (adjacent == upper ? found : layers.count(adjacent) != 0);
      crossings.push_back({found && (!offGrid || !adjacentOnGridOnly), offGrid, nonPreferred});
    }

    frMIdx track = -1;
    for (const auto& entry : tracks) {
      ++track;
      const auto it = entry.second.find(layer);
      const bool offGrid = it != entry.second.end() && it->second == nullptr;
      const bool usable = it != entry.second.end() && (!offGrid || !onGridOnly);
      for (frMIdx along = 0; along < static_cast<frMIdx>(crossings.size()); ++along) {
        const auto x = horizontal ? along : track;
        const auto y = horizontal ? track : along;
        const auto& crossing = crossings[along];
        if (usable && enabled) {
          addEdge(x, y, z, horizontal ? frDirEnum::E : frDirEnum::N, bbox, initDR);
          if (offGrid) {
            if (horizontal) {
              setGridCostE(x, y, z);
            } else {
              setGridCostN(x, y, z);
            }
          }
        }
        // Via availability is independent of the planar routing range.
        if (usable && crossing.upper) {
          addEdge(x, y, z, frDirEnum::U, bbox, initDR);
          if (offGrid || crossing.offGrid) {
            setGridCostU(x, y, z);
          }
        }
        if (crossing.nonPreferred) {
          if (horizontal) {
            addEdge(x, y, z, frDirEnum::N, bbox, initDR);
            setGridCostN(x, y, z);
          } else {
            addEdge(x, y, z, frDirEnum::E, bbox, initDR);
            setGridCostE(x, y, z);
          }
        }
      }
    }
  }
}

// initialization: update grid graph topology, does not assign edge cost
void FlexGridGraph::init(const frBox &routeBBox, const frBox &extBBox,
                         map<frCoord, map<frLayerNum, frTrackPattern* > > &xMap,
                         map<frCoord, map<frLayerNum, frTrackPattern* > > &yMap,
                         bool initDR, bool followGuide) {
  initialize(routeBBox, extBBox, xMap, yMap, initDR, followGuide, AStarStorage::allocate);
}

void FlexGridGraph::initialize(const frBox &routeBBox, const frBox &extBBox,
                               map<frCoord, map<frLayerNum, frTrackPattern* > > &xMap,
                               map<frCoord, map<frLayerNum, frTrackPattern* > > &yMap,
                               bool initDR, bool followGuide, AStarStorage storage) {
  bool enableOutput = false;

  halfViaEncArea = getDRWorker()->getDR()->getHalfViaEncArea();
  via2viaMinLen  = getDRWorker()->getDR()->getVia2ViaMinLen();
  via2turnMinLen = getDRWorker()->getDR()->getVia2TurnMinLen();
  via2viaMinLenNew = getDRWorker()->getDR()->getVia2ViaMinLenNew();

  // get tracks intersecting with the Maze bbox
  map<frLayerNum, frPrefRoutingDirEnum> zMap;
  initTracks(xMap, yMap, zMap, extBBox);
  initializeCells(xMap, yMap, zMap, followGuide, storage);
  initEdges(xMap, yMap, zMap, routeBBox, initDR); // add edges and edgeCost
  if (enableOutput) {
    for(int i = 0; i < (int)xCoords.size(); i++) {
      for(int j = 0; j < (int)yCoords.size(); j++) {
        for(int k = 0; k < (int)zCoords.size(); k++) {
          cout <<"test x/y/z/E/N/U = "  <<i <<" " <<j <<" " <<k <<" "
               <<hasGridCostE(i, j, k) <<" "
               <<hasGridCostN(i, j, k) <<" "
               <<"0" <<" " <<endl;
        }
      }
    }
  }
}

// initialization helpers
// get all tracks inetersecting with the Maze bbox, left/bottom are inclusive
void FlexGridGraph::initTracks(map<frCoord, map<frLayerNum, frTrackPattern* > > &xMap,
                               map<frCoord, map<frLayerNum, frTrackPattern* > > &yMap,
                               map<frLayerNum, frPrefRoutingDirEnum> &zMap,
                               const frBox &bbox) {
  bool enableOutput = false;
  for (auto &layer: getTech()->getLayers()) {
    if (layer->getType() != frLayerTypeEnum::ROUTING) {
      continue;
    }
    if (enableOutput) {
      cout <<"initTracks: " <<layer->getName() <<endl <<flush;
    }
    frLayerNum currLayerNum = layer->getLayerNum();
    frPrefRoutingDirEnum currPrefRouteDir = layer->getDir();
    for (auto &tp: getDesign()->getTopBlock()->getTrackPatterns(currLayerNum)) {
      const bool followsLayerDirection =
          (tp->isHorizontal() && currPrefRouteDir == frcVertPrefRoutingDir) ||
          (!tp->isHorizontal() && currPrefRouteDir == frcHorzPrefRoutingDir);
      if (!getTech()->useNonPreferredTracks() || followsLayerDirection) {
        int trackNum = ((tp->isHorizontal() ? bbox.left() : bbox.bottom()) - tp->getStartCoord()) / (int)tp->getTrackSpacing();
        if (trackNum < 0) {
          trackNum = 0;
        }
        if (trackNum * (int)tp->getTrackSpacing() + tp->getStartCoord() < (tp->isHorizontal() ? bbox.left() : bbox.bottom())) {
          ++trackNum;
        }
        for (; 
             trackNum < (int)tp->getNumTracks() && 
             trackNum * (int)tp->getTrackSpacing() + tp->getStartCoord() < (tp->isHorizontal() ? bbox.right() : bbox.top()); 
             ++trackNum) {
          frCoord trackLoc = trackNum * tp->getTrackSpacing() + tp->getStartCoord();
          if (tp->isHorizontal()) {
            xMap[trackLoc][currLayerNum] = tp.get();
          } else {
            yMap[trackLoc][currLayerNum] = tp.get();
          }
        }
      }
    }
      zMap[currLayerNum] = currPrefRouteDir;
  }
  if (enableOutput) {
    cout <<"finish initTracks" <<endl <<flush;
  }
}

void FlexGridGraph::resetStatus() {

  resetSrc();
  resetDst();
  resetAStarCosts();
  resetPrevNodeDir();
}

void FlexGridGraph::resetSrc() {
  srcs.assign(srcs.size(), 0);
}

void FlexGridGraph::resetDst() {
  dsts.assign(dsts.size(), 0);
}

void FlexGridGraph::resetAStarCosts() {
  astarCosts.assign(astarCosts.size(), UINT_MAX);
}

void FlexGridGraph::resetPrevNodeDir() {
  prevDirs.assign(prevDirs.size(), 0);
}

// print the grid graph with edge and vertex for debug purpose
void FlexGridGraph::print(const std::string& path) {
  ofstream mazeLog(path);
  if (mazeLog.is_open()) {
    // print edges
    frBox gridBBox;
    getBBox(gridBBox);
    mazeLog << "printing Maze grid (" << gridBBox.left()  << ", " << gridBBox.bottom() << ") -- (" 
                                      << gridBBox.right() << ", " << gridBBox.top()    << ")\n";
    frMIdx xDim, yDim, zDim;
    getDim(xDim, yDim, zDim);

    if (xDim == 0 || yDim == 0 || zDim == 0) {
      cout << "Error: dimension == 0\n";
      return;
    } else {
      cout << "extBBox (xDim, yDim, zDim) = (" << xDim << ", " << yDim << ", " << zDim << ")\n";
    }

    frPoint p;
    for (frMIdx xIdx = 0; xIdx < xDim; ++xIdx) {
      for (frMIdx yIdx = 0; yIdx < yDim; ++yIdx) {
        for (frMIdx zIdx = 0; zIdx < zDim; ++zIdx) {
          if (hasEdge(xIdx, yIdx, zIdx, frDirEnum::N)) {
            if (yIdx + 1 >= yDim) {
              cout <<"Error: no edge (" <<xIdx <<", " <<yIdx <<", " <<zIdx <<", N) " <<yDim <<endl;
              continue;
            } 
            mazeLog << "Edge: " << getPoint(p, xIdx, yIdx).x()   << " " << getPoint(p, xIdx, yIdx).y()   << " " << zIdx
                    << " "      << getPoint(p, xIdx, yIdx+1).x() << " " << getPoint(p, xIdx, yIdx+1).y() << " " << zIdx << "\n";
          }
          if (hasEdge(xIdx, yIdx, zIdx, frDirEnum::E)) {
            if (xIdx + 1 >= xDim) {
              cout <<"Error: no edge (" <<xIdx <<", " <<yIdx <<", " <<zIdx <<", E) " << xDim <<endl;
              continue;
            }
            mazeLog << "Edge: " << getPoint(p, xIdx, yIdx).x()   << " " << getPoint(p, xIdx, yIdx).y()   << " " << zIdx
                    << " "      << getPoint(p, xIdx+1, yIdx).x() << " " << getPoint(p, xIdx+1, yIdx).y() << " " << zIdx << "\n";
          }
          if (hasEdge(xIdx, yIdx, zIdx, frDirEnum::U)) {
            if (zIdx + 1 >= zDim) {
              cout <<"Error: no edge (" <<xIdx <<", " <<yIdx <<", " <<zIdx <<", U) " <<zDim <<endl;
              continue;
            }
            mazeLog << "Edge: " << getPoint(p, xIdx, yIdx).x() << " " << getPoint(p, xIdx, yIdx).y() << " " << zIdx
                    << " "      << getPoint(p, xIdx, yIdx).x() << " " << getPoint(p, xIdx, yIdx).y() << " " << zIdx + 1 << "\n";
          }
        }
      }
    }
  } else {
    cout << "Error: Fail to open maze log\n";
  }
}
