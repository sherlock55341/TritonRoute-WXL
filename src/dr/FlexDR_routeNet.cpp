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

void FlexDRWorker::routeNet_prep(drNet* net, set<drPin*, frBlockObjectComp> &unConnPins,
                                 map<FlexMazeIdx, set<drPin*, frBlockObjectComp> > &mazeIdx2unConnPins,
                                 set<FlexMazeIdx> &apMazeIdx,
                                 set<FlexMazeIdx> &realPinAPMazeIdx/*,
                                 map<FlexMazeIdx, frViaDef*> &apSVia*/) {
  //bool enableOutput = true;
  bool enableOutput = false;
  for (auto &pin: net->getPins()) {
    if (enableOutput) {
      cout <<"pin set target@";
    }
    unConnPins.insert(pin.get());
    for (auto &ap: pin->getAccessPatterns()) {
      FlexMazeIdx mi;
      ap->getMazeIdx(mi);
      mazeIdx2unConnPins[mi].insert(pin.get());
      if (pin->hasFrTerm()) {
        realPinAPMazeIdx.insert(mi);
        // if (net->getFrNet()->getName() == string("pci_devsel_oe_o")) {
        //   cout <<"apMazeIdx (" <<mi.x() <<", " <<mi.y() <<", " <<mi.z() <<")\n";
        //   auto routeBox = getRouteBox();
        //   double dbu = getDesign()->getTopBlock()->getDBUPerUU();
        //   std::cout <<"routeBox (" <<routeBox.left() / dbu <<", " <<routeBox.bottom() / dbu <<") ("
        //                            <<routeBox.right()/ dbu <<", " <<routeBox.top()    / dbu <<")" <<std::endl;
        // }
      }
      apMazeIdx.insert(mi);
      gridGraph.setDst(mi);
      if (enableOutput) {
        cout <<" (" <<mi.x() <<", " <<mi.y() <<", " <<mi.z() <<")";
      }
    }
    if (enableOutput) {
      cout <<endl;
    }
  }
}

void FlexDRWorker::routeNet_setSrc(set<drPin*, frBlockObjectComp> &unconnectedPins,
                                   map<FlexMazeIdx, set<drPin*, frBlockObjectComp> > &pinsAtDestination,
                                   vector<FlexMazeIdx> &connectedPoints,
                                   FlexMazeIdx &lowerBound, FlexMazeIdx &upperBound, frPoint &center) {
  frMIdx xDim, yDim, zDim;
  gridGraph.getDim(xDim, yDim, zDim);
  lowerBound.set(xDim - 1, yDim - 1, zDim - 1);
  upperBound.set(0, 0, 0);
  // Each pin with access contributes its first access point to the center.
  center.set(0, 0);
  int pinsWithAccess = 0;
  frCoord meanX = 0;
  frCoord meanY = 0;
  frCoord meanZ = 0;
  FlexMazeIdx index;
  frPoint point;
  for (auto &pin: unconnectedPins) {
    for (auto &ap: pin->getAccessPatterns()) {
      ap->getMazeIdx(index);
      ap->getPoint(point);
      meanX += point.x();
      meanY += point.y();
      center.set(center.x() + point.x(), center.y() + point.y());
      meanZ += gridGraph.getZHeight(index.z());
      pinsWithAccess++;
      break;
    }
  }
  meanX /= pinsWithAccess;
  meanY /= pinsWithAccess;
  meanZ /= pinsWithAccess;
  center.set(center.x() / pinsWithAccess, center.y() / pinsWithAccess);

  // Choose the farthest access point. Equal distances favor the last pin visited.
  drPin* sourcePin = nullptr;
  frCoord farthestDistance = 0;
  for (auto &pin: unconnectedPins) {
    for (auto &ap: pin->getAccessPatterns()) {
      ap->getMazeIdx(index);
      ap->getPoint(point);
      frCoord distance = abs(meanX - point.x()) + abs(meanY - point.y()) + abs(meanZ - gridGraph.getZHeight(index.z()));
      if (distance >= farthestDistance) {
        farthestDistance = distance;
        sourcePin  = pin;
      }
    }
  }

  unconnectedPins.erase(sourcePin);
  for (auto &ap: sourcePin->getAccessPatterns()) {
    ap->getMazeIdx(index);
    connectedPoints.push_back(index);
    lowerBound.set(min(lowerBound.x(), index.x()),
                   min(lowerBound.y(), index.y()),
                   min(lowerBound.z(), index.z()));
    upperBound.set(max(upperBound.x(), index.x()),
                   max(upperBound.y(), index.y()),
                   max(upperBound.z(), index.z()));
    auto destination = pinsAtDestination.find(index);
    if (destination == pinsAtDestination.end()) {
      continue;
    }
    auto sourceEntry = destination->second.find(sourcePin);
    if (sourceEntry == destination->second.end()) {
      continue;
    }
    destination->second.erase(sourceEntry);

    gridGraph.setSrc(index);
    // remove dst label only when no other pins share the same loc
    if (destination->second.empty()) {
      pinsAtDestination.erase(destination);
      gridGraph.resetDst(index);
    }
  }
}

drPin* FlexDRWorker::routeNet_getNextDst(FlexMazeIdx &ccMazeIdx1, FlexMazeIdx &ccMazeIdx2,
                                         map<FlexMazeIdx, set<drPin*, frBlockObjectComp> > &mazeIdx2unConnPins) {
  frPoint pt;
  frPoint ll, ur;
  gridGraph.getPoint(ll, ccMazeIdx1.x(), ccMazeIdx1.y());
  gridGraph.getPoint(ur, ccMazeIdx2.x(), ccMazeIdx2.y());
  frCoord currDist = std::numeric_limits<frCoord>::max();
  drPin* nextDst = nullptr;

  // for (auto &[mazeIdx, setS]: mazeIdx2unConnPins) {
  //   gridGraph.getPoint(pt, mazeIdx.x(), mazeIdx.y());
  //   if (pt.y() >= ll.y() && pt.y() <= ur.y()) {
  //     nextDst = *(setS.begin());
  //     break;
  //   }
  // }

  if (!nextDst)
    for (auto &[mazeIdx, setS]: mazeIdx2unConnPins) {
      gridGraph.getPoint(pt, mazeIdx.x(), mazeIdx.y());
      frCoord dx = max(max(ll.x() - pt.x(), pt.x() - ur.x()), 0);
      frCoord dy = max(max(ll.y() - pt.y(), pt.y() - ur.y()), 0);
      frCoord dz = max(max(gridGraph.getZHeight(ccMazeIdx1.z()) - gridGraph.getZHeight(mazeIdx.z()),
                           gridGraph.getZHeight(mazeIdx.z()) - gridGraph.getZHeight(ccMazeIdx2.z())), 0);
      // if (DBPROCESSNODE == "GF14_13M_3Mx_2Cx_4Kx_2Hx_2Gx_LB") {
      //   if (dx + MISALIGNMENTCOST * dy + dz < currDist) {
      //     currDist = dx + MISALIGNMENTCOST * dy + dz;
      //     nextDst = *(setS.begin());
      //   }
      // } else {
        if (dx + dy + dz < currDist) {
          currDist = dx + dy + dz;
          nextDst = *(setS.begin());
        }
      // }
      if (currDist == 0) {
        break;
      }
    }
  return nextDst;
}

void FlexDRWorker::mazePinInit() {
  gridGraph.resetAStarCosts();
  gridGraph.resetPrevNodeDir();
}

void FlexDRWorker::routeNet_postAstarUpdate(vector<FlexMazeIdx> &path, vector<FlexMazeIdx> &connComps,
                                            set<drPin*, frBlockObjectComp> &unConnPins,
                                            map<FlexMazeIdx, set<drPin*, frBlockObjectComp> > &mazeIdx2unConnPins,
                                            bool isFirstConn) {
  // first point is dst
  set<FlexMazeIdx> localConnComps;
  if (!path.empty()) {
    auto mi = path[0];
    vector<drPin*> tmpPins;
    for (auto pin: mazeIdx2unConnPins[mi]) {
      //unConnPins.erase(pin);
      tmpPins.push_back(pin);
    }
    for (auto pin: tmpPins) {
      unConnPins.erase(pin);
      for (auto &ap: pin->getAccessPatterns()) {
        FlexMazeIdx mi;
        ap->getMazeIdx(mi);
        auto it = mazeIdx2unConnPins.find(mi);
        if (it == mazeIdx2unConnPins.end()) {
          continue;
        }
        auto it2 = it->second.find(pin);
        if (it2 == it->second.end()) {
          continue;
        }
        it->second.erase(it2);
        if (it->second.empty()) {
          mazeIdx2unConnPins.erase(it);
          gridGraph.resetDst(mi);
        }
        if (ALLOW_PIN_AS_FEEDTHROUGH) {
          localConnComps.insert(mi);
          gridGraph.setSrc(mi);
        }
      }
    }
  } else {
    cout <<"Error: routeNet_postAstarUpdate path is empty" <<endl;
  }
  // must be before comment line ABC so that the used actual src is set in gridgraph
  if (isFirstConn && (!ALLOW_PIN_AS_FEEDTHROUGH)) {
    for (auto &mi: connComps) {
      gridGraph.resetSrc(mi);
    }
    connComps.clear();
    if ((int)path.size() == 1) {
      connComps.push_back(path[0]);
      gridGraph.setSrc(path[0]);
    }
  }
  // line ABC
  // must have >0 length
  for (int i = 0; i < (int)path.size() - 1; ++i) {
    auto start = path[i];
    auto end = path[i + 1];
    auto startX = start.x(), startY = start.y(), startZ = start.z();
    auto endX = end.x(), endY = end.y(), endZ = end.z();
    // horizontal wire
    if (startX != endX && startY == endY && startZ == endZ) {
      for (auto currX = std::min(startX, endX); currX <= std::max(startX, endX); ++currX) {
        localConnComps.insert(FlexMazeIdx(currX, startY, startZ));
        gridGraph.setSrc(currX, startY, startZ);
        //gridGraph.resetDst(currX, startY, startZ);
      }
    // vertical wire
    } else if (startX == endX && startY != endY && startZ == endZ) {
      for (auto currY = std::min(startY, endY); currY <= std::max(startY, endY); ++currY) {
        localConnComps.insert(FlexMazeIdx(startX, currY, startZ));
        gridGraph.setSrc(startX, currY, startZ);
        //gridGraph.resetDst(startX, currY, startZ);
      }
    // via
    } else if (startX == endX && startY == endY && startZ != endZ) {
      for (auto currZ = std::min(startZ, endZ); currZ <= std::max(startZ, endZ); ++currZ) {
        localConnComps.insert(FlexMazeIdx(startX, startY, currZ));
        gridGraph.setSrc(startX, startY, currZ);
        //gridGraph.resetDst(startX, startY, currZ);
      }
    // zero length
    } else if (startX == endX && startY == endY && startZ == endZ) {
      //root.addPinGrid(startX, startY, startZ);
      std::cout << "Warning: zero-length path in updateFlexPin\n";
    } else {
      std::cout << "Error: non-colinear path in updateFlexPin\n";
    }
  }
  for (auto &mi: localConnComps) {
    if (isFirstConn && !ALLOW_PIN_AS_FEEDTHROUGH) {
      connComps.push_back(mi);
    } else {
      if (!(mi == *(path.cbegin()))) {
        connComps.push_back(mi);
      }
    }
  }
}

void FlexDRWorker::routeNet_postAstarWritePath(drNet* net, vector<FlexMazeIdx> &points,
                                               const set<FlexMazeIdx> &apMazeIdx/*,
                                               const map<FlexMazeIdx, frViaDef*> &apSVia*/) {
  //bool enableOutput = true;
  bool enableOutput = false;
  if (points.empty()) {
    if (enableOutput) {
      std::cout << "Warning: path is empty in writeMazePath\n";
    }
    return;
  }
  if (TEST && points.size()) {
    cout <<"path";
    for (auto &mIdx: points) {
      cout <<" (" <<mIdx.x() <<", " <<mIdx.y() <<", " <<mIdx.z() <<")";
    }
    cout <<endl;
  }
  auto &workerRegionQuery = getWorkerRegionQuery();
  for (int i = 0; i < (int)points.size() - 1; ++i) {
    FlexMazeIdx start, end;
    if (points[i + 1] < points[i]) {
      start = points[i + 1];
      end = points[i];
    } else {
      start = points[i];
      end = points[i + 1];
    }
    auto startX = start.x(), startY = start.y(), startZ = start.z();
    auto endX = end.x(), endY = end.y(), endZ = end.z();
    // horizontal wire
    if (startX != endX && startY == endY && startZ == endZ) {
      frPoint startLoc, endLoc;
      frLayerNum currLayerNum = gridGraph.getLayerNum(startZ);
      gridGraph.getPoint(startLoc, startX, startY);
      gridGraph.getPoint(endLoc, endX, endY);
      auto currPathSeg = make_unique<drPathSeg>();
      currPathSeg->setPoints(startLoc, endLoc);
      currPathSeg->setLayerNum(currLayerNum);
      currPathSeg->addToNet(net);
      auto currStyle = getTech()->getLayer(currLayerNum)->getDefaultSegStyle();
      if (apMazeIdx.find(start) != apMazeIdx.end()) {
        currStyle.setBeginStyle(frcTruncateEndStyle, 0);
      }
      if (apMazeIdx.find(end) != apMazeIdx.end()) {
        currStyle.setEndStyle(frcTruncateEndStyle, 0);
      }
      currPathSeg->setStyle(currStyle);
      currPathSeg->setMazeIdx(start, end);
      unique_ptr<drConnFig> tmp(std::move(currPathSeg));
      workerRegionQuery.add(tmp.get());
      net->addRoute(tmp);
      // if (/*startLoc.x() == 1834400 && */startLoc.y() == 2095500 && currLayerNum == 6 && net->getFrNet()->getName() == string("net74729")) {
      //   if (currStyle.getBeginStyle() == frEndStyle(frcTruncateEndStyle)) {
      //     cout << "@@@ DEBUG: begin point has 0 ext at x = " << startLoc.x() / 2000.0 << "\n";
      //   } else {
      //     cout << "@@@ DEBUG: begin point has non-0 ext at x = " << startLoc.x() / 2000.0 << "\n";
      //   }
      //   auto routeBox = getRouteBox();
      //   double dbu = getDesign()->getTopBlock()->getDBUPerUU();
      //   std::cout <<"routeBox (" <<routeBox.left() / dbu <<", " <<routeBox.bottom() / dbu <<") ("
      //                            <<routeBox.right()/ dbu <<", " <<routeBox.top()    / dbu <<")" <<std::endl;
      // }
      // if (/*endLoc.x() == 1834400 && */endLoc.y() == 2095500 && currLayerNum == 6 && net->getFrNet()->getName() == string("net74729")) {
      //   if (currStyle.getEndStyle() == frEndStyle(frcTruncateEndStyle)) {
      //     cout << "@@@ DEBUG: end point has 0 ext at x = " << endLoc.x() / 2000.0 << "\n";
      //   } else {
      //     cout << "@@@ DEBUG: end point has non-0 ext at x = " << endLoc.x() / 2000.0 << "\n";
      //   }
      //   auto routeBox = getRouteBox();
      //   double dbu = getDesign()->getTopBlock()->getDBUPerUU();
      //   std::cout <<"routeBox (" <<routeBox.left() / dbu <<", " <<routeBox.bottom() / dbu <<") ("
      //                            <<routeBox.right()/ dbu <<", " <<routeBox.top()    / dbu <<")" <<std::endl;
      // }
      // quick drc cnt
      bool prevHasCost = false;
      for (int i = startX; i < endX; i++) {
        if (gridGraph.hasDRCCost(i, startY, startZ, frDirEnum::E)) {
          if (!prevHasCost) {
            net->addMarker();
            prevHasCost = true;
          }
          if (TEST) {
            cout <<" pass marker @(" <<i <<", " <<startY <<", " <<startZ <<") E" <<endl;
          }
        } else {
          prevHasCost = false;
        }
      }
      if (enableOutput) {
        cout <<" write horz pathseg ("
             <<startLoc.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<", "
             <<startLoc.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<") ("
             <<endLoc.x()   * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<", "
             <<endLoc.y()   * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<") "
             <<getTech()->getLayer(currLayerNum)->getName() <<endl;
      }
    // vertical wire
    } else if (startX == endX && startY != endY && startZ == endZ) {
      frPoint startLoc, endLoc;
      frLayerNum currLayerNum = gridGraph.getLayerNum(startZ);
      gridGraph.getPoint(startLoc, startX, startY);
      gridGraph.getPoint(endLoc, endX, endY);
      auto currPathSeg = make_unique<drPathSeg>();
      currPathSeg->setPoints(startLoc, endLoc);
      currPathSeg->setLayerNum(currLayerNum);
      currPathSeg->addToNet(net);
      auto currStyle = getTech()->getLayer(currLayerNum)->getDefaultSegStyle();
      if (apMazeIdx.find(start) != apMazeIdx.end()) {
        currStyle.setBeginStyle(frcTruncateEndStyle, 0);
      }
      if (apMazeIdx.find(end) != apMazeIdx.end()) {
        currStyle.setEndStyle(frcTruncateEndStyle, 0);
      }
      currPathSeg->setStyle(currStyle);
      currPathSeg->setMazeIdx(start, end);
      unique_ptr<drConnFig> tmp(std::move(currPathSeg));
      workerRegionQuery.add(tmp.get());
      net->addRoute(tmp);
      // if (startLoc.x() == 127300 && currLayerNum == 2 && net->getFrNet()->getName() == string("pci_devsel_oe_o")) {
      //   if (currStyle.getBeginStyle() == frEndStyle(frcTruncateEndStyle)) {
      //     cout << "@@@ DEBUG: begin point has 0 ext at y = " << startLoc.y() / 1000.0 << "(mazeIdx (x, y) = (" << startX << "," << startY << ")\n";
      //   } else {
      //     cout << "@@@ DEBUG: begin point has non-0 ext at y = " << startLoc.y() / 1000.0 << "(mazeIdx (x, y) = (" << startX << "," << startY << ")\n";
      //   }
      //   auto routeBox = getRouteBox();
      //   double dbu = getDesign()->getTopBlock()->getDBUPerUU();
      //   std::cout <<"routeBox (" <<routeBox.left() / dbu <<", " <<routeBox.bottom() / dbu <<") ("
      //                            <<routeBox.right()/ dbu <<", " <<routeBox.top()    / dbu <<")" <<std::endl;
      // }
      // if (endLoc.x() == 127300 && currLayerNum == 2 && net->getFrNet()->getName() == string("pci_devsel_oe_o")) {
      //   if (currStyle.getEndStyle() == frEndStyle(frcTruncateEndStyle)) {
      //     cout << "@@@ DEBUG: end point has 0 ext at y = " << endLoc.y() / 1000.0 << "(mazeIdx (x, y) = (" << endX << "," << endY << ")\n";
      //   } else {
      //     cout << "@@@ DEBUG: end point has non-0 ext at x = " << endLoc.y() / 1000.0 << "(mazeIdx (x, y) = (" << endX << "," << endY << ")\n";
      //   }
      //   auto routeBox = getRouteBox();
      //   double dbu = getDesign()->getTopBlock()->getDBUPerUU();
      //   std::cout <<"routeBox (" <<routeBox.left() / dbu <<", " <<routeBox.bottom() / dbu <<") ("
      //                            <<routeBox.right()/ dbu <<", " <<routeBox.top()    / dbu <<")" <<std::endl;
      // }
      // quick drc cnt
      bool prevHasCost = false;
      for (int i = startY; i < endY; i++) {
        if (gridGraph.hasDRCCost(startX, i, startZ, frDirEnum::E)) {
          if (!prevHasCost) {
            net->addMarker();
            prevHasCost = true;
          }
          if (TEST) {
            cout <<" pass marker @(" <<startX <<", " <<i <<", " <<startZ <<") N" <<endl;
          }
        } else {
          prevHasCost = false;
        }
      }
      if (enableOutput) {
        cout <<" write vert pathseg ("
             <<startLoc.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<", "
             <<startLoc.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<") ("
             <<endLoc.x()   * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<", "
             <<endLoc.y()   * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<") "
             <<getTech()->getLayer(currLayerNum)->getName() <<endl;
      }
    // via
    } else if (startX == endX && startY == endY && startZ != endZ) {
      for (auto currZ = startZ; currZ < endZ; ++currZ) {
        frPoint loc;
        frLayerNum startLayerNum = gridGraph.getLayerNum(currZ);
        //frLayerNum endLayerNum = gridGraph.getLayerNum(currZ + 1);
        gridGraph.getPoint(loc, startX, startY);
        FlexMazeIdx mi(startX, startY, currZ);
        auto cutLayerDefaultVia = getTech()->getLayer(startLayerNum + 1)->getDefaultViaDef();
        if (gridGraph.isSVia(startX, startY, currZ)) {
          cutLayerDefaultVia = apSVia.find(mi)->second->getAccessViaDef();
        }
        auto currVia = make_unique<drVia>(cutLayerDefaultVia);
        currVia->setOrigin(loc);
        currVia->setMazeIdx(FlexMazeIdx(startX, startY, currZ), FlexMazeIdx(startX, startY, currZ+1));
        unique_ptr<drConnFig> tmp(std::move(currVia));
        workerRegionQuery.add(tmp.get());
        net->addRoute(tmp);
        if (gridGraph.hasDRCCost(startX, startY, currZ, frDirEnum::U)) {
          net->addMarker();
          if (TEST) {
            cout <<" pass marker @(" <<startX <<", " <<startY <<", " <<currZ <<") U" <<endl;
          }
        }
        if (enableOutput) {
          cout <<" write via ("
               <<loc.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<", "
               <<loc.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() <<") "
               <<cutLayerDefaultVia->getName() <<endl;
        }
      }
    // zero length
    } else if (startX == endX && startY == endY && startZ == endZ) {
      std::cout << "Warning: zero-length path in updateFlexPin\n";
    } else {
      std::cout << "Error: non-colinear path in updateFlexPin\n";
    }
  }
}

void FlexDRWorker::routeNet_postRouteAddPathCost(drNet* net) {
  int cnt = 0;
  for (auto &connFig: net->getRouteConnFigs()) {
    addPathCost(connFig.get());
    cnt++;
  }
  //cout <<"updated " <<cnt <<" connfig costs" <<endl;
}

void FlexDRWorker::routeNet_prepAreaMap(drNet* net, map<FlexMazeIdx, frCoord> &areaMap) {
  FlexMazeIdx mIdx;
  for (auto &pin: net->getPins()) {
    for (auto &ap: pin->getAccessPatterns()) {
      ap->getMazeIdx(mIdx);
      auto it = areaMap.find(mIdx);
      if (it != areaMap.end()) {
        it->second = max(it->second, ap->getBeginArea());
      } else {
        areaMap[mIdx] = ap->getBeginArea();
      }
    }
  }
}

bool FlexDRWorker::routeNet(drNet* net) {
  if (net->getPins().size() <= 1) {
    return true;
  }
  if (TEST) {
    cout <<"route " <<net->getFrNet()->getName() <<endl;
  }

  set<drPin*, frBlockObjectComp> unconnectedPins;
  map<FlexMazeIdx, set<drPin*, frBlockObjectComp> > pinsAtDestination;
  set<FlexMazeIdx> accessPoints;
  set<FlexMazeIdx> terminalAccessPoints;
  routeNet_prep(net, unconnectedPins, pinsAtDestination, accessPoints, terminalAccessPoints);

  map<FlexMazeIdx, frCoord> pinArea;
  if (ENABLE_BOUNDARY_MAR_FIX) {
    routeNet_prepAreaMap(net, pinArea);
  }

  FlexMazeIdx lowerBound, upperBound;
  frPoint center;
  vector<FlexMazeIdx> connectedPoints;
  routeNet_setSrc(unconnectedPins, pinsAtDestination, connectedPoints, lowerBound, upperBound, center);

  vector<FlexMazeIdx> path;
  bool firstConnection = true;
  while (!unconnectedPins.empty()) {
    mazePinInit();
    auto nextPin = routeNet_getNextDst(lowerBound, upperBound, pinsAtDestination);
    path.clear();
    if (!gridGraph.search(connectedPoints, nextPin, path, lowerBound, upperBound, center)) {
      return false;
    }
    routeNet_postAstarUpdate(path, connectedPoints, unconnectedPins, pinsAtDestination, firstConnection);
    routeNet_postAstarWritePath(net, path, terminalAccessPoints);
    routeNet_postAstarPatchMinAreaVio(net, path, pinArea);
    firstConnection = false;
  }
  routeNet_postRouteAddPathCost(net);
  return true;
}
