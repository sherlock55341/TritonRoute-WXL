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

#include "dr/FlexDR.h"
#include "gc/FlexGC.h"
#include <chrono>
#include <boost/multiprecision/cpp_int.hpp>
#include <algorithm>
#include <random>

using namespace std;
using namespace fr;

void FlexDRWorker::routeNet_postAstarPatchMinAreaVio(drNet* net, const vector<FlexMazeIdx> &path, const map<FlexMazeIdx, frCoord> &areaMap) {
  if (path.empty()) {
    return;
  }
  // get path with separated (stacked vias)
  vector<FlexMazeIdx> points;
  for (int i = 0; i < (int)path.size() - 1; ++i) {
    auto currIdx = path[i];
    auto nextIdx = path[i+1];
    if (currIdx.z() == nextIdx.z()) {
      points.push_back(currIdx);
    } else {
      if (currIdx.z() < nextIdx.z()) {
        for (auto z = currIdx.z(); z < nextIdx.z(); ++z) {
          FlexMazeIdx tmpIdx(currIdx.x(), currIdx.y(), z);
          points.push_back(tmpIdx);
        }
      } else {
        for (auto z = currIdx.z(); z > nextIdx.z(); --z) {
          FlexMazeIdx tmpIdx(currIdx.x(), currIdx.y(), z);
          points.push_back(tmpIdx);
        }
      }
    }
  }
  points.push_back(path.back());

  auto layerNum = gridGraph.getLayerNum(points.front().z());
  auto minAreaConstraint = getDesign()->getTech()->getLayer(layerNum)->getAreaConstraint();
  //frCoord currArea = (minAreaConstraint) ? minAreaConstraint->getMinArea() : 0;
  frCoord currArea = 0;
  if (ENABLE_BOUNDARY_MAR_FIX) {
    if (areaMap.find(points[0]) != areaMap.end()) {
      currArea = areaMap.find(points[0])->second;
      //if (TEST) {
      //  cout <<"currArea[0] = " <<currArea <<", from areaMap" <<endl;
      //}
    } else {
      currArea = (minAreaConstraint) ? minAreaConstraint->getMinArea() : 0;
      //if (TEST) {
      //  cout <<"currArea[0] = " <<currArea <<", from rule" <<endl;
      //}
    }
  } else {
    currArea = (minAreaConstraint) ? minAreaConstraint->getMinArea() : 0;
  }
  frCoord startViaHalfEncArea = 0, endViaHalfEncArea = 0;
  FlexMazeIdx prevIdx = points[0], currIdx;
  int i;
  int prev_i = 0; // path start point
  for (i = 1; i < (int)points.size(); ++i) {
    currIdx = points[i];
    // check minAreaViolation when change layer, or last segment
    if (currIdx.z() != prevIdx.z()) {
      layerNum = gridGraph.getLayerNum(prevIdx.z());
      minAreaConstraint = getDesign()->getTech()->getLayer(layerNum)->getAreaConstraint();
      frCoord reqArea = (minAreaConstraint) ? minAreaConstraint->getMinArea() : 0;
      // add next via enclosure
      if (currIdx.z() < prevIdx.z()) {
        currArea += gridGraph.getHalfViaEncArea(prevIdx.z() - 1, false);
        endViaHalfEncArea = gridGraph.getHalfViaEncArea(prevIdx.z() - 1, false);
      } else {
        currArea += gridGraph.getHalfViaEncArea(prevIdx.z(), true);
        endViaHalfEncArea = gridGraph.getHalfViaEncArea(prevIdx.z(), true);
      }
      // push to minArea violation
      if (currArea < reqArea) {
        //if (TEST) {
        //  cout <<"currArea[" <<i <<"] = " <<currArea <<", add pwire " <<i - 2 <<", " <<i - 1 <<endl;
        //}
        FlexMazeIdx bp, ep;
        frCoord gapArea = reqArea - (currArea - startViaHalfEncArea - endViaHalfEncArea) - std::min(startViaHalfEncArea, endViaHalfEncArea);
        // bp = std::min(prevIdx, currIdx);
        // ep = std::max(prevIdx, currIdx);
        // new
        bool bpPatchStyle = true; // style 1: left only; 0: right only
        bool epPatchStyle = false;
        // stack via
        if (i - 1 == prev_i) {
          bp = points[i-1];
          ep = points[i-1];
          bpPatchStyle = true;
          epPatchStyle = false;
        // planar
        } else {
          // bp = points[prev_i];
          // ep = points[i-1];
          // if (points[prev_i] < points[prev_i+1]) {
          //   bpPatchStyle = true;
          // } else {
          //   bpPatchStyle = false;
          // }
          // if (points[i-1] < points[i-2]) {
          //   epPatchStyle = true;
          // } else {
          //   epPatchStyle = false;
          // }
          bp = points[prev_i];
          ep = points[i-1];
          if (getDesign()->getTech()->getLayer(layerNum)->getDir() == frPrefRoutingDirEnum::frcHorzPrefRoutingDir) {
            if (points[prev_i].x() < points[prev_i+1].x()) {
              bpPatchStyle = true;
            } else if (points[prev_i].x() > points[prev_i+1].x()) {
              bpPatchStyle = false;
            } else {
              if (points[prev_i].x() < points[i-1].x()) {
                bpPatchStyle = true;
              } else {
                bpPatchStyle = false;
              }
            }
            if (points[i-1].x() < points[i-2].x()) {
              epPatchStyle = true;
            } else if (points[i-1].x() > points[i-2].x()) {
              epPatchStyle = false;
            } else {
              if (points[i-1].x() < points[prev_i].x()) {
                epPatchStyle = true;
              } else {
                epPatchStyle = false;
              }
            }
          } else {
            if (points[prev_i].y() < points[prev_i+1].y()) {
              bpPatchStyle = true;
            } else if (points[prev_i].y() > points[prev_i+1].y()) {
              bpPatchStyle = false;
            } else {
              if (points[prev_i].y() < points[i-1].y()) {
                bpPatchStyle = true;
              } else {
                bpPatchStyle = false;
              }
            }
            if (points[i-1].y() < points[i-2].y()) {
              epPatchStyle = true;
            } else if (points[i-1].y() > points[i-2].y()) {
              epPatchStyle = false;
            } else {
              if (points[i-1].y() < points[prev_i].y()) {
                epPatchStyle = true;
              } else {
                epPatchStyle = false;
              }
            }
          }
        }
        // old
        //if (i - 2 >= 0 && points[i-1].z() == points[i-2].z()) {
        //  bp = std::min(points[i-1], points[i-2]);
        //  ep = std::max(points[i-1], points[i-2]);
        //} else {
        //  bp = points[i-1];
        //  ep = points[i-1];
        //}
        auto patchWidth = getDesign()->getTech()->getLayer(layerNum)->getWidth();
        // FlexDRMinAreaVio minAreaVio(net, bp, ep, reqArea - (currArea - startViaHalfEncArea) - std::min(startViaHalfEncArea, endViaHalfEncArea));
        // minAreaVios.push_back(minAreaVio);
        // non-pref dir boundary add patch on other end
        //if ((getDesign()->getTech()->getLayer(layerNum)->getDir() == frPrefRoutingDirEnum::frcHorzPrefRoutingDir &&
        //     bp.x() == ep.x() && bp.y() != ep.y()) ||
        //    (getDesign()->getTech()->getLayer(layerNum)->getDir() == frPrefRoutingDirEnum::frcVertPrefRoutingDir &&
        //     bp.y() == ep.y() && bp.x() != ep.x())
        //    ) {
        //  frPoint pt1, pt2;
        //  gridGraph.getPoint(pt1, bp.x(), bp.y());
        //  gridGraph.getPoint(pt2, ep.x(), ep.y());
        //  if (!getRouteBox().contains(pt1, false)) {
        //    bp.set(ep);
        //  } else if (!getRouteBox().contains(pt2, false)) {
        //    ep.set(bp);
        //  }
        //}
        // old
        //routeNet_postAstarAddPatchMetal(net, bp, ep, gapArea, patchWidth);
        // new
        routeNet_postAstarAddPatchMetal(net, bp, ep, gapArea, patchWidth, bpPatchStyle, epPatchStyle);
      } else {
        //if (TEST) {
        //  cout <<"currArea[" <<i <<"] = " <<currArea <<", no pwire" <<endl;
        //}
      }
      // init for next path
      if (currIdx.z() < prevIdx.z()) {
        currArea = gridGraph.getHalfViaEncArea(prevIdx.z() - 1, true);
        startViaHalfEncArea = gridGraph.getHalfViaEncArea(prevIdx.z() - 1, true);
      } else {
        currArea = gridGraph.getHalfViaEncArea(prevIdx.z(), false);
        startViaHalfEncArea = gridGraph.getHalfViaEncArea(prevIdx.z(), false);
      }
      prev_i = i;
    }
    // add the wire area
    else {
      layerNum = gridGraph.getLayerNum(prevIdx.z());
      minAreaConstraint = getDesign()->getTech()->getLayer(layerNum)->getAreaConstraint();
      frCoord reqArea = (minAreaConstraint) ? minAreaConstraint->getMinArea() : 0;
      auto pathWidth = getDesign()->getTech()->getLayer(layerNum)->getWidth();
      frPoint bp, ep;
      gridGraph.getPoint(bp, prevIdx.x(), prevIdx.y());
      gridGraph.getPoint(ep, currIdx.x(), currIdx.y());
      frCoord pathLength = abs(bp.x() - ep.x()) + abs(bp.y() - ep.y());
      if (currArea < reqArea) {
        currArea += pathLength * pathWidth;
      }
      //if (TEST) {
      //  cout <<"currArea[" <<i <<"] = " <<currArea <<", no pwire planar" <<endl;
      //}
    }
    prevIdx = currIdx;
  }
  // add boundary area for last segment
  if (ENABLE_BOUNDARY_MAR_FIX) {
    layerNum = gridGraph.getLayerNum(prevIdx.z());
    minAreaConstraint = getDesign()->getTech()->getLayer(layerNum)->getAreaConstraint();
    frCoord reqArea = (minAreaConstraint) ? minAreaConstraint->getMinArea() : 0;
    if (areaMap.find(prevIdx) != areaMap.end()) {
      currArea += areaMap.find(prevIdx)->second;
    }
    endViaHalfEncArea = 0;
    if (currArea < reqArea) {
      //if (TEST) {
      //  cout <<"currArea[" <<i <<"] = " <<currArea <<", add pwire end" <<endl;
      //}
      FlexMazeIdx bp, ep;
      frCoord gapArea = reqArea - (currArea - startViaHalfEncArea - endViaHalfEncArea) - std::min(startViaHalfEncArea, endViaHalfEncArea);
      // bp = std::min(prevIdx, currIdx);
      // ep = std::max(prevIdx, currIdx);
      // new
      bool bpPatchStyle = true; // style 1: left only; 0: right only
      bool epPatchStyle = false;
      // stack via
      if (i - 1 == prev_i) {
        bp = points[i-1];
        ep = points[i-1];
        bpPatchStyle = true;
        epPatchStyle = false;
      // planar
      } else {
        bp = points[prev_i];
        ep = points[i-1];
        if (getDesign()->getTech()->getLayer(layerNum)->getDir() == frPrefRoutingDirEnum::frcHorzPrefRoutingDir) {
          if (points[prev_i].x() < points[prev_i+1].x()) {
            bpPatchStyle = true;
          } else if (points[prev_i].x() > points[prev_i+1].x()) {
            bpPatchStyle = false;
          } else {
            if (points[prev_i].x() < points[i-1].x()) {
              bpPatchStyle = true;
            } else {
              bpPatchStyle = false;
            }
          }
          if (points[i-1].x() < points[i-2].x()) {
            epPatchStyle = true;
          } else if (points[i-1].x() > points[i-2].x()) {
            epPatchStyle = false;
          } else {
            if (points[i-1].x() < points[prev_i].x()) {
              epPatchStyle = true;
            } else {
              epPatchStyle = false;
            }
          }
        } else {
          if (points[prev_i].y() < points[prev_i+1].y()) {
            bpPatchStyle = true;
          } else if (points[prev_i].y() > points[prev_i+1].y()) {
            bpPatchStyle = false;
          } else {
            if (points[prev_i].y() < points[i-1].y()) {
              bpPatchStyle = true;
            } else {
              bpPatchStyle = false;
            }
          }
          if (points[i-1].y() < points[i-2].y()) {
            epPatchStyle = true;
          } else if (points[i-1].y() > points[i-2].y()) {
            epPatchStyle = false;
          } else {
            if (points[i-1].y() < points[prev_i].y()) {
              epPatchStyle = true;
            } else {
              epPatchStyle = false;
            }
          }
        }
      }
      //if (i - 2 >= 0 && points[i-1].z() == points[i-2].z()) {
      //  bp = std::min(points[i-1], points[i-2]);
      //  ep = std::max(points[i-1], points[i-2]);
      //} else {
      //  bp = points[i-1];
      //  ep = points[i-1];
      //}
      auto patchWidth = getDesign()->getTech()->getLayer(layerNum)->getWidth();
      // FlexDRMinAreaVio minAreaVio(net, bp, ep, reqArea - (currArea - startViaHalfEncArea) - std::min(startViaHalfEncArea, endViaHalfEncArea));
      // minAreaVios.push_back(minAreaVio);
      // non-pref dir boundary add patch on other end to avoid pwire in the middle of non-pref dir routing segment
      //if ((getDesign()->getTech()->getLayer(layerNum)->getDir() == frPrefRoutingDirEnum::frcHorzPrefRoutingDir &&
      //     bp.x() == ep.x() && bp.y() != ep.y()) ||
      //    (getDesign()->getTech()->getLayer(layerNum)->getDir() == frPrefRoutingDirEnum::frcVertPrefRoutingDir &&
      //     bp.y() == ep.y() && bp.x() != ep.x())
      //    ) {
      //  frPoint pt1, pt2;
      //  gridGraph.getPoint(pt1, bp.x(), bp.y());
      //  gridGraph.getPoint(pt2, ep.x(), ep.y());
      //  if (!getRouteBox().contains(pt1, false)) {
      //    bp.set(ep);
      //  } else if (!getRouteBox().contains(pt2, false)) {
      //    ep.set(bp);
      //  }
      //}
      routeNet_postAstarAddPatchMetal(net, bp, ep, gapArea, patchWidth, bpPatchStyle, epPatchStyle);
    } else {
      //if (TEST) {
      //  cout <<"currArea[" <<i <<"] = " <<currArea <<", no pwire end" <<endl;
      //}
    }
  }
}

// void FlexDRWorker::routeNet_postRouteAddPatchMetalCost(drNet* net) {
//   for (auto &patch: net->getRoutePatchConnFigs()) {
//     addPathCost(patch.get());
//   }
// }

// assumes patchWidth == defaultWidth
// the cost checking part is sensitive to how cost is stored (1) planar + via; or (2) N;E;U
int FlexDRWorker::routeNet_postAstarAddPathMetal_isClean(const FlexMazeIdx &bpIdx,
                                                         bool isPatchHorz, bool isPatchLeft,
                                                         frCoord patchLength) {
  //bool enableOutput = true;
  bool enableOutput = false;
  int cost = 0;
  frPoint origin, patchEnd;
  gridGraph.getPoint(origin, bpIdx.x(), bpIdx.y());
  frLayerNum layerNum = gridGraph.getLayerNum(bpIdx.z());
  if (isPatchHorz) {
    if (isPatchLeft) {
      patchEnd.set(origin.x() - patchLength, origin.y());
    } else {
      patchEnd.set(origin.x() + patchLength, origin.y());
    }
  } else {
    if (isPatchLeft) {
      patchEnd.set(origin.x(), origin.y() - patchLength);
    } else {
      patchEnd.set(origin.x(), origin.y() + patchLength);
    }
  }
  if (enableOutput) {
    double dbu = getDesign()->getTopBlock()->getDBUPerUU();
    cout <<"    patchOri@(" <<origin.x() / dbu   <<", " <<origin.y() / dbu   <<")" <<endl;
    cout <<"    patchEnd@(" <<patchEnd.x() / dbu <<", " <<patchEnd.y() / dbu <<")" <<endl;
  }
  // for wire, no need to bloat width
  frPoint patchLL = min(origin, patchEnd);
  frPoint patchUR = max(origin, patchEnd);
  if (!getRouteBox().contains(patchEnd)) {
    cost = std::numeric_limits<int>::max();
  } else {
    FlexMazeIdx startIdx, endIdx;
    startIdx.set(0, 0, layerNum);
    endIdx.set(0, 0, layerNum);
    //gridGraph.getMazeIdx(startIdx, patchLL, layerNum);
    //gridGraph.getMazeIdx(endIdx, patchUR, layerNum);
    frBox patchBox(patchLL, patchUR);
    gridGraph.getIdxBox(startIdx, endIdx, patchBox);
    if (enableOutput) {
      //double dbu = getDesign()->getTopBlock()->getDBUPerUU();
      cout <<"    patchOriIdx@(" <<startIdx.x() <<", " <<startIdx.y() <<")" <<endl;
      cout <<"    patchEndIdx@(" <<endIdx.x()   <<", " <<endIdx.y()   <<")" <<endl;
    }
    if (isPatchHorz) {
      // in gridgraph, the planar cost is checked for xIdx + 1
      for (auto xIdx = max(0, startIdx.x() - 1); xIdx < endIdx.x(); ++xIdx) {
        if (gridGraph.hasDRCCost(xIdx, bpIdx.y(), bpIdx.z(), frDirEnum::E)) {
          cost += gridGraph.getEdgeLength(xIdx, bpIdx.y(), bpIdx.z(), frDirEnum::E) * workerDRCCost;
          if (enableOutput) {
            cout <<"    (" <<xIdx <<", " <<bpIdx.y() <<", " <<bpIdx.z() <<") drc cost" <<endl;
          }
        }
        if (gridGraph.hasShapeCost(xIdx, bpIdx.y(), bpIdx.z(), frDirEnum::E)) {
          cost += gridGraph.getEdgeLength(xIdx, bpIdx.y(), bpIdx.z(), frDirEnum::E) * SHAPECOST;
          if (enableOutput) {
            cout <<"    (" <<xIdx <<", " <<bpIdx.y() <<", " <<bpIdx.z() <<") shape cost" <<endl;
          }
        }
        if (gridGraph.hasMarkerCost(xIdx, bpIdx.y(), bpIdx.z(), frDirEnum::E)) {
          cost += gridGraph.getEdgeLength(xIdx, bpIdx.y(), bpIdx.z(), frDirEnum::E) * workerMarkerCost;
          if (enableOutput) {
            cout <<"    (" <<xIdx <<", " <<bpIdx.y() <<", " <<bpIdx.z() <<") marker cost" <<endl;
          }
        }
        //if (apSVia.find(FlexMazeIdx(xIdx, bpIdx.y(), bpIdx.z() - 1)) != apSVia.end()) { // avoid covering upper layer of apSVia
        //  cost += gridGraph.getEdgeLength(xIdx, bpIdx.y(), bpIdx.z() - 1, frDirEnum::U) * workerDRCCost;
        //}
      }
    } else {
      // in gridgraph, the planar cost is checked for yIdx + 1
      for (auto yIdx = max(0, startIdx.y() - 1); yIdx < endIdx.y(); ++yIdx) {
        if (enableOutput) {
          cout <<"    check (" <<bpIdx.x() <<", " <<yIdx <<", " <<bpIdx.z() <<") N" <<endl;
        }
        if (gridGraph.hasDRCCost(bpIdx.x(), yIdx, bpIdx.z(), frDirEnum::N)) {
          cost += gridGraph.getEdgeLength(bpIdx.x(), yIdx, bpIdx.z(), frDirEnum::N) * workerDRCCost;
          if (enableOutput) {
            cout <<"    (" <<bpIdx.x() <<", " <<yIdx <<", " <<bpIdx.z() <<") drc cost" <<endl;
          }
        }
        if (gridGraph.hasShapeCost(bpIdx.x(), yIdx, bpIdx.z(), frDirEnum::N)) {
          cost += gridGraph.getEdgeLength(bpIdx.x(), yIdx, bpIdx.z(), frDirEnum::N) * SHAPECOST;
          if (enableOutput) {
            cout <<"    (" <<bpIdx.x() <<", " <<yIdx <<", " <<bpIdx.z() <<") shape cost" <<endl;
          }
        }
        if (gridGraph.hasMarkerCost(bpIdx.x(), yIdx, bpIdx.z(), frDirEnum::N)) {
          cost += gridGraph.getEdgeLength(bpIdx.x(), yIdx, bpIdx.z(), frDirEnum::N) * workerMarkerCost;
          if (enableOutput) {
            cout <<"    (" <<bpIdx.x() <<", " <<yIdx <<", " <<bpIdx.z() <<") marker cost" <<endl;
          }
        }
        //if (apSVia.find(FlexMazeIdx(bpIdx.x(), yIdx, bpIdx.z() - 1)) != apSVia.end()) { // avoid covering upper layer of apSVia
        //  cost += gridGraph.getEdgeLength(bpIdx.x(), yIdx, bpIdx.z() - 1, frDirEnum::U) * workerDRCCost;
        //}
      }
    }
  }
  return cost;
}

void FlexDRWorker::routeNet_postAstarAddPatchMetal_addPWire(drNet* net, const FlexMazeIdx &bpIdx,
                                                            bool isPatchHorz, bool isPatchLeft,
                                                            frCoord patchLength, frCoord patchWidth) {
  frPoint origin, patchEnd;
  gridGraph.getPoint(origin, bpIdx.x(), bpIdx.y());
  frLayerNum layerNum = gridGraph.getLayerNum(bpIdx.z());
  // actual offsetbox
  frPoint patchLL, patchUR;
  if (isPatchHorz) {
    if (isPatchLeft) {
      patchLL.set(0 - patchLength, 0 - patchWidth / 2);
      patchUR.set(0,               0 + patchWidth / 2);
    } else {
      patchLL.set(0,               0 - patchWidth / 2);
      patchUR.set(0 + patchLength, 0 + patchWidth / 2);
    }
  } else {
    if (isPatchLeft) {
      patchLL.set(0 - patchWidth / 2, 0 - patchLength);
      patchUR.set(0 + patchWidth / 2, 0              );
    } else {
      patchLL.set(0 - patchWidth / 2, 0              );
      patchUR.set(0 + patchWidth / 2, 0 + patchLength);
    }
  }

  auto tmpPatch = make_unique<drPatchWire>();
  tmpPatch->setLayerNum(layerNum);
  tmpPatch->setOrigin(origin);
  tmpPatch->setOffsetBox(frBox(patchLL, patchUR));
  tmpPatch->addToNet(net);
  unique_ptr<drConnFig> tmp(std::move(tmpPatch));
  auto &workerRegionQuery = getWorkerRegionQuery();
  workerRegionQuery.add(tmp.get());
  net->addRoute(tmp);
  //if (TEST) {
  //  double dbu = getDesign()->getTopBlock()->getDBUPerUU();
  //  cout <<"pwire@(" <<origin.x() / dbu <<", " <<origin.y() / dbu <<"), ("
  //       <<patchLL.x() / dbu <<", " <<patchLL.y() / dbu <<", "
  //       <<patchUR.x() / dbu <<", " <<patchUR.y() / dbu
  //       <<endl;
  //}
}

void FlexDRWorker::routeNet_postAstarAddPatchMetal(drNet* net,
                                                   const FlexMazeIdx &bpIdx,
                                                   const FlexMazeIdx &epIdx,
                                                   frCoord gapArea,
                                                   frCoord patchWidth,
                                                   bool bpPatchStyle, bool epPatchStyle) {
  bool isPatchHorz;
  //bool isLeftClean = true;
  frLayerNum layerNum = gridGraph.getLayerNum(bpIdx.z());
  frCoord patchLength = frCoord(ceil(1.0 * gapArea / patchWidth / getDesign()->getTech()->getManufacturingGrid())) *
                        getDesign()->getTech()->getManufacturingGrid();
  //if (gapArea % patchWidth != 0) {
  //  ++patchLength;
  //}
  //frPoint origin;
  //auto &workerRegionQuery = getWorkerRegionQuery();
  //// stacked via
  //if (bpIdx.x() == epIdx.x() && bpIdx.y() == epIdx.y()) {
  //  if (getDesign()->getTech()->getLayer(layerNum)->getDir() == frcHorzPrefRoutingDir) {
  //    isPatchHorz = true;
  //  } else {
  //    isPatchHorz = false;
  //  }
  //}
  //// vertical patch
  //else if (bpIdx.x() == epIdx.x()) {
  //  isPatchHorz = false;
  //}
  //// horizontal patch
  //else {
  //  isPatchHorz = true;
  //}

  // always patch to pref dir
  if (getDesign()->getTech()->getLayer(layerNum)->getDir() == frcHorzPrefRoutingDir) {
    isPatchHorz = true;
  } else {
    isPatchHorz = false;
  }

  //if (QUICKDRCTEST) {
  //  cout <<"  pwire L" <<endl;
  //}
  auto costL = routeNet_postAstarAddPathMetal_isClean(bpIdx, isPatchHorz, bpPatchStyle, patchLength);
  //if (QUICKDRCTEST) {
  //  cout <<"  pwire R" <<endl;
  //}
  auto costR = routeNet_postAstarAddPathMetal_isClean(epIdx, isPatchHorz, epPatchStyle, patchLength);
  //if (QUICKDRCTEST) {
  //  double dbu = getDesign()->getTopBlock()->getDBUPerUU();
  //  frPoint bp, ep;
  //  gridGraph.getPoint(bp, bpIdx.x(), bpIdx.y());
  //  gridGraph.getPoint(ep, epIdx.x(), epIdx.y());
  //  cout <<"  pwire L@(" <<bpIdx.x()    <<", " <<bpIdx.y()           <<", " <<bpIdx.z() <<") ("
  //                       <<bp.x() / dbu <<", " <<bp.y() / dbu <<") " <<getDesign()->getTech()->getLayer(layerNum)->getName() <<", cost="
  //                       <<costL <<endl;
  //  cout <<"  pwire R@(" <<epIdx.x()    <<", " <<epIdx.y()           <<", " <<epIdx.z() <<") ("
  //                       <<ep.x() / dbu <<", " <<ep.y() / dbu <<") " <<getDesign()->getTech()->getLayer(layerNum)->getName() <<", cost="
  //                       <<costR <<endl;
  //}
  if (costL <= costR) {
    routeNet_postAstarAddPatchMetal_addPWire(net, bpIdx, isPatchHorz, bpPatchStyle, patchLength, patchWidth);
    //if (TEST) {
    //  cout <<"pwire added L" <<endl;
    //}
  } else {
    routeNet_postAstarAddPatchMetal_addPWire(net, epIdx, isPatchHorz, epPatchStyle, patchLength, patchWidth);
    //if (TEST) {
    //  cout <<"pwire added R" <<endl;
    //}
  }
}

//void FlexDRWorker::routeNet_postAstarAddPatchMetal(drNet* net,
//                                                   const FlexMazeIdx &bpIdx,
//                                                   const FlexMazeIdx &epIdx,
//                                                   frCoord gapArea,
//                                                   frCoord patchWidth) {
//  bool isPatchHorz;
//  bool isLeftClean = true;
//  frLayerNum layerNum = gridGraph.getLayerNum(bpIdx.z());
//  frCoord patchLength = frCoord(ceil(1.0 * gapArea / patchWidth / getDesign()->getTech()->getManufacturingGrid())) *
//                        getDesign()->getTech()->getManufacturingGrid();
//  //if (gapArea % patchWidth != 0) {
//  //  ++patchLength;
//  //}
//  frPoint origin;
//  auto &workerRegionQuery = getWorkerRegionQuery();
//  // stacked via
//  if (bpIdx.x() == epIdx.x() && bpIdx.y() == epIdx.y()) {
//    if (getDesign()->getTech()->getLayer(layerNum)->getDir() == frcHorzPrefRoutingDir) {
//      isPatchHorz = true;
//    } else {
//      isPatchHorz = false;
//    }
//  }
//  // vertical patch
//  else if (bpIdx.x() == epIdx.x()) {
//    isPatchHorz = false;
//  }
//  // horizontal patch
//  else {
//    isPatchHorz = true;
//  }
//
//  // try bottom / left option
//  if (isPatchHorz) {
//    gridGraph.getPoint(origin, bpIdx.x(), bpIdx.y());
//    frPoint patchEnd(origin.x() - patchLength, origin.y());
//    if (!getRouteBox().contains(patchEnd)) {
//      isLeftClean = false;
//    } else {
//      // patch metal length is manufacturing grid, additional half widht is required
//      frPoint patchLL(origin.x() - patchLength/* - patchWidth / 2*/, origin.y() - patchWidth / 2);
//      //frPoint patchLL(origin.x() - patchLength - patchWidth / 2, origin.y() - patchWidth / 2);
//      frPoint patchUR(origin.x(), origin.y() + patchWidth / 2);
//      FlexMazeIdx startIdx, endIdx;
//      gridGraph.getMazeIdx(startIdx, patchLL, layerNum);
//      gridGraph.getMazeIdx(endIdx, patchUR, layerNum);
//      for (auto xIdx = startIdx.x(); xIdx < endIdx.x(); ++xIdx) {
//        for (auto yIdx = startIdx.y(); yIdx < endIdx.y(); ++yIdx) {
//          // origin should not be checked cost
//          if (xIdx == bpIdx.x() && yIdx == bpIdx.y()) {
//            continue;
//          }
//          if (gridGraph.hasDRCCost(xIdx, yIdx, bpIdx.z(), frDirEnum::E) ||
//              gridGraph.hasDRCCost(xIdx, yIdx, bpIdx.z(), frDirEnum::N) ||
//              gridGraph.hasShapeCost(xIdx, yIdx, bpIdx.z(), frDirEnum::E) ||
//              gridGraph.hasShapeCost(xIdx, yIdx, bpIdx.z(), frDirEnum::N) ||
//              gridGraph.hasMarkerCost(xIdx, yIdx, bpIdx.z(), frDirEnum::E) ||
//              gridGraph.hasMarkerCost(xIdx, yIdx, bpIdx.z(), frDirEnum::N) //||
//              //apSVia.find(FlexMazeIdx(xIdx, yIdx, bpIdx.z() - 1)) != apSVia.end() // avoid covering upper layer of apSVia
//              ) {
//            isLeftClean = false;
//            break;
//          }
//        }
//      }
//    }
//    // add patch if clean
//    if (isLeftClean) {
//      frPoint patchLL(origin.x() - patchLength, origin.y() - patchWidth / 2);
//      frPoint patchUR(origin.x(), origin.y() + patchWidth / 2);
//      auto tmpPatch = make_unique<drPatchWire>();
//      tmpPatch->setLayerNum(layerNum);
//      tmpPatch->setOrigin(origin);
//      // tmpPatch->setBBox(frBox(patchLL, patchUR));
//      tmpPatch->setOffsetBox(frBox(-patchLength, -patchWidth / 2, 0, patchWidth / 2));
//      tmpPatch->addToNet(net);
//      unique_ptr<drConnFig> tmp(std::move(tmpPatch));
//      workerRegionQuery.add(tmp.get());
//      net->addRoute(tmp);
//    }
//  } else {
//    gridGraph.getPoint(origin, bpIdx.x(), bpIdx.y());
//    frPoint patchEnd(origin.x(), origin.y() - patchLength);
//    if (!getRouteBox().contains(patchEnd)) {
//      isLeftClean = false;
//    } else {
//      // patch metal length is manufacturing grid, additional half widht is required
//      frPoint patchLL(origin.x() - patchWidth / 2, origin.y() - patchLength/* - patchWidth / 2*/);
//      //frPoint patchLL(origin.x() - patchWidth / 2, origin.y() - patchLength - patchWidth / 2);
//      frPoint patchUR(origin.x() + patchWidth / 2, origin.y());
//      FlexMazeIdx startIdx, endIdx;
//      gridGraph.getMazeIdx(startIdx, patchLL, layerNum);
//      gridGraph.getMazeIdx(endIdx, patchUR, layerNum);
//      for (auto xIdx = startIdx.x(); xIdx < endIdx.x(); ++xIdx) {
//        for (auto yIdx = startIdx.y(); yIdx < endIdx.y(); ++yIdx) {
//          // origin should not be checked cost
//          if (xIdx == bpIdx.x() && yIdx == bpIdx.y()) {
//            continue;
//          }
//          if (gridGraph.hasDRCCost(xIdx, yIdx, bpIdx.z(), frDirEnum::E) ||
//              gridGraph.hasDRCCost(xIdx, yIdx, bpIdx.z(), frDirEnum::N) ||
//              gridGraph.hasShapeCost(xIdx, yIdx, bpIdx.z(), frDirEnum::E) ||
//              gridGraph.hasShapeCost(xIdx, yIdx, bpIdx.z(), frDirEnum::N) ||
//              gridGraph.hasMarkerCost(xIdx, yIdx, bpIdx.z(), frDirEnum::E) ||
//              gridGraph.hasMarkerCost(xIdx, yIdx, bpIdx.z(), frDirEnum::N) //||
//              //apSVia.find(FlexMazeIdx(xIdx, yIdx, bpIdx.z() - 1)) != apSVia.end() // avoid covering upper layer of apSVia
//             ) {
//            isLeftClean = false;
//            break;
//          }
//        }
//      }
//    }
//    // add patch if clean
//    if (isLeftClean) {
//      frPoint patchLL(origin.x() - patchWidth / 2, origin.y() - patchLength);
//      frPoint patchUR(origin.x() + patchWidth / 2, origin.y());
//      auto tmpPatch = make_unique<drPatchWire>();
//      tmpPatch->setLayerNum(layerNum);
//      tmpPatch->setOrigin(origin);
//      // tmpPatch->setBBox(frBox(patchLL, patchUR));
//      tmpPatch->setOffsetBox(frBox(-patchWidth / 2, -patchLength, patchWidth / 2, 0));
//      tmpPatch->addToNet(net);
//      unique_ptr<drConnFig> tmp(std::move(tmpPatch));
//      workerRegionQuery.add(tmp.get());
//      net->addRoute(tmp);
//    }
//  }
//  // use top / right option if bottom / left is not usable
//  if (!isLeftClean) {
//    gridGraph.getPoint(origin, epIdx.x(), epIdx.y());
//    if (isPatchHorz) {
//      frPoint patchLL(origin.x(), origin.y() - patchWidth / 2);
//      frPoint patchUR(origin.x() + patchLength, origin.y() + patchWidth / 2);
//
//      auto tmpPatch = make_unique<drPatchWire>();
//      tmpPatch->setLayerNum(layerNum);
//      tmpPatch->setOrigin(origin);
//      // tmpPatch->setBBox(frBox(patchLL, patchUR));
//      tmpPatch->setOffsetBox(frBox(0, -patchWidth / 2, patchLength, patchWidth / 2));
//      tmpPatch->addToNet(net);
//      unique_ptr<drConnFig> tmp(std::move(tmpPatch));
//      workerRegionQuery.add(tmp.get());
//      net->addRoute(tmp);
//    } else {
//      frPoint patchLL(origin.x() - patchWidth / 2, origin.y());
//      frPoint patchUR(origin.x() + patchWidth / 2, origin.y() + patchLength);
//
//      auto tmpPatch = make_unique<drPatchWire>();
//      tmpPatch->setLayerNum(layerNum);
//      tmpPatch->setOrigin(origin);
//      // tmpPatch->setBBox(frBox(patchLL, patchUR));
//      tmpPatch->setOffsetBox(frBox(-patchWidth / 2, 0, patchWidth / 2, patchLength));
//      tmpPatch->addToNet(net);
//      unique_ptr<drConnFig> tmp(std::move(tmpPatch));
//      workerRegionQuery.add(tmp.get());
//      net->addRoute(tmp);
//    }
//  }
//
//}
