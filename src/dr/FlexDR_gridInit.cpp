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
#include <algorithm>

using namespace std;
using namespace fr;

void FlexDRWorker::initTrackCoords_route(drNet* net,
                                         map<frCoord, map<frLayerNum, frTrackPattern*> > &xMap,
                                         map<frCoord, map<frLayerNum, frTrackPattern*> > &yMap) {
  //auto rbox = getRouteBox();
  //auto ebox = getExtBox();
  // add for routes
  vector<drConnFig*> allObjs;
  for (auto &uConnFig: net->getExtConnFigs()) {
    allObjs.push_back(uConnFig.get());
  }
  for (auto &uConnFig: net->getRouteConnFigs()) {
    allObjs.push_back(uConnFig.get());
  }
  //for (auto &uConnFig: net->getExtConnFigs()) {
  for (auto &uConnFig: allObjs) {
    if (uConnFig->typeId() == drcPathSeg) {
      auto obj = static_cast<drPathSeg*>(uConnFig);
      frPoint bp, ep;
      obj->getPoints(bp, ep);
      auto lNum = obj->getLayerNum();
      // vertical
      if (bp.x() == ep.x()) {
        // non pref dir
        if (getTech()->getLayer(lNum)->getDir() == frcHorzPrefRoutingDir) {
          if (lNum + 2 <= getTech()->getTopLayerNum()) {
            xMap[bp.x()][lNum + 2] = nullptr; // default add track to upper layer
          } else if (lNum - 2 >= getTech()->getBottomLayerNum()) {
            xMap[bp.x()][lNum - 2] = nullptr;
          } else {
            cout <<"Error: initTrackCoords cannot add non-pref track" <<endl;
          }
          // add bp, ep
          //if (!isInitDR()) {
            yMap[bp.y()][lNum] = nullptr;
            yMap[ep.y()][lNum] = nullptr;
          //}
        // pref dir
        } else {
          xMap[bp.x()][lNum] = nullptr;
          // add bp, ep
          //if (!isInitDR()) {
            if (lNum + 2 <= getTech()->getTopLayerNum()) {
              yMap[bp.y()][lNum + 2] = nullptr; // default add track to upper layer
              yMap[ep.y()][lNum + 2] = nullptr; // default add track to upper layer
            } else if (lNum - 2 >= getTech()->getBottomLayerNum()) {
              yMap[bp.y()][lNum - 2] = nullptr;
              yMap[ep.y()][lNum - 2] = nullptr;
            } else {
              cout <<"Error: initTrackCoords cannot add non-pref track" <<endl;
            }
          //}
        }
      // horizontal
      } else {
        // non pref dir
        if (getTech()->getLayer(lNum)->getDir() == frcVertPrefRoutingDir) {
          if (lNum + 2 <= getTech()->getTopLayerNum()) {
            yMap[bp.y()][lNum + 2] = nullptr;
          } else if (lNum - 2 >= getTech()->getBottomLayerNum()) {
            yMap[bp.y()][lNum - 2] = nullptr;
          } else {
            cout <<"Error: initTrackCoords cannot add non-pref track" <<endl;
          }
          // add bp, ep
          //if (!isInitDR()) {
            xMap[bp.x()][lNum] = nullptr;
            xMap[ep.x()][lNum] = nullptr;
          //}
        } else {
          yMap[bp.y()][lNum] = nullptr;
          // add bp, ep
          //if (!isInitDR()) {
            if (lNum + 2 <= getTech()->getTopLayerNum()) {
              xMap[bp.x()][lNum + 2] = nullptr; // default add track to upper layer
              xMap[ep.x()][lNum + 2] = nullptr; // default add track to upper layer
            } else if (lNum - 2 >= getTech()->getBottomLayerNum()) {
              xMap[bp.x()][lNum - 2] = nullptr;
              xMap[ep.x()][lNum - 2] = nullptr;
            } else {
              cout <<"Error: initTrackCoords cannot add non-pref track" <<endl;
            }
          //}
        }
      }
    } else if (uConnFig->typeId() == drcVia) {
      auto obj = static_cast<drVia*>(uConnFig);
      frPoint pt;
      obj->getOrigin(pt);
      // add pref dir track to layer1
      auto layer1Num = obj->getViaDef()->getLayer1Num();
      if (getTech()->getLayer(layer1Num)->getDir() == frcHorzPrefRoutingDir) {
        yMap[pt.y()][layer1Num] = nullptr;
      } else {
        xMap[pt.x()][layer1Num] = nullptr;
      }
      // add pref dir track to layer2
      auto layer2Num = obj->getViaDef()->getLayer2Num();
      if (getTech()->getLayer(layer2Num)->getDir() == frcHorzPrefRoutingDir) {
        yMap[pt.y()][layer2Num] = nullptr;
      } else {
        xMap[pt.x()][layer2Num] = nullptr;
      }
    } else if (uConnFig->typeId() == drcPatchWire) {

    } else {
      cout <<"Error: initTrackCoords unsupported type" <<endl;
    }
  }
}

void FlexDRWorker::initTrackCoords_pin(drNet* net,
                                       map<frCoord, map<frLayerNum, frTrackPattern*> > &xMap,
                                       map<frCoord, map<frLayerNum, frTrackPattern*> > &yMap) {
  //auto rbox = getRouteBox();
  //auto ebox = getExtBox();
  // add for aps
  for (auto &pin: net->getPins()) {
    for (auto &ap: pin->getAccessPatterns()) {
      frPoint pt;
      ap->getPoint(pt);
      // ap must be within rbox
      //if (!ebox.contains(pt)) {
      //  continue;
      //}
      auto lNum = ap->getBeginLayerNum();
      frLayerNum lNum2 = 0;
      if (lNum + 2 <= getTech()->getTopLayerNum()) {
        lNum2 = lNum + 2;
      } else if (lNum - 2 >= getTech()->getBottomLayerNum()) {
        lNum2 = lNum - 2;
      } else {
        cout <<"Error: initTrackCoords cannot add non-pref track" <<endl;
      }
      //if (net->getFrNet() && net->getFrNet()->getName() == string("sa13_1_")) {
      //  if (pin->getFrTerm() && pin->getFrTerm()->typeId() == frcInstTerm) {
      //    frInstTerm* instTerm = (frInstTerm*)pin->getFrTerm();
      //    // if (instTerm->getInst()->getRefBlock()->getName() == "DFFSQ_X1N_A10P5PP84TR_C14_mod" && instTerm->getTerm()->getName() == "Q") {
      //    //   cout << "  initTrackCoords ap (" << pt.x() / 2000.0 << ", " << pt.y() / 2000.0 << ")\n";
      //    //   cout << "    lNum = " << lNum << ", lNum2 = " << lNum2 << endl;
      //    // }
      //  }
      //}
      if (getTech()->getLayer(lNum)->getDir() == frcHorzPrefRoutingDir) {
        yMap[pt.y()][lNum] = nullptr;
      } else {
        xMap[pt.x()][lNum] = nullptr;
      }
      if (getTech()->getLayer(lNum2)->getDir() == frcHorzPrefRoutingDir) {
        yMap[pt.y()][lNum2] = nullptr;
      } else {
        xMap[pt.x()][lNum2] = nullptr;
      }
    }
  }
}

void FlexDRWorker::initTrackCoords(map<frCoord, map<frLayerNum, frTrackPattern*> > &xMap,
                                   map<frCoord, map<frLayerNum, frTrackPattern*> > &yMap) {
  // add boundary points
  // lNum = -10 to indicate routeBox and extBox frCoord
  auto rbox = getRouteBox();
  auto ebox = getExtBox();
  yMap[rbox.bottom()][-10] = nullptr;
  yMap[rbox.top()][-10] = nullptr;
  yMap[ebox.bottom()][-10] = nullptr;
  yMap[ebox.top()][-10] = nullptr;
  xMap[rbox.left()][-10] = nullptr;
  xMap[rbox.right()][-10] = nullptr;
  xMap[ebox.left()][-10] = nullptr;
  xMap[ebox.right()][-10] = nullptr;
  // add all track coords
  for (auto &net: nets) {
    initTrackCoords_route(net.get(), xMap, yMap);
    initTrackCoords_pin(net.get(), xMap, yMap);
  }
}

void FlexDRWorker::initGridGraph() {
  buildGridGraph(FlexGridGraph::AStarStorage::allocate);
}

void FlexDRWorker::buildGridGraph(FlexGridGraph::AStarStorage storage) {
  // get all track coords based on existing objs and aps
  map<frCoord, map<frLayerNum, frTrackPattern*> > xMap;
  map<frCoord, map<frLayerNum, frTrackPattern*> > yMap;
  initTrackCoords(xMap, yMap);
  gridGraph.setCost(workerDRCCost, workerMarkerCost);
  gridGraph.initialize(getRouteBox(), getExtBox(), xMap, yMap, isInitDR(), isFollowGuide(), storage);
  //gridGraph.print();
}

void FlexDRWorker::initMazeIdx_connFig(drConnFig *connFig) {
  if (connFig->typeId() == drcPathSeg) {
    auto obj = static_cast<drPathSeg*>(connFig);
    frPoint bp, ep;
    obj->getPoints(bp, ep);
    bp.set(max(bp.x(), getExtBox().left()),  max(bp.y(), getExtBox().bottom()));
    ep.set(min(ep.x(), getExtBox().right()), min(ep.y(), getExtBox().top()));
    auto lNum = obj->getLayerNum();
    if (gridGraph.hasMazeIdx(bp, lNum) && gridGraph.hasMazeIdx(ep, lNum)) {
      FlexMazeIdx bi, ei;
      gridGraph.getMazeIdx(bi, bp, lNum);
      gridGraph.getMazeIdx(ei, ep, lNum);
      obj->setMazeIdx(bi, ei);
      //cout <<"has idx pathseg" <<endl;
    } else {
      cout <<"Error: initMazeIdx_connFig pathseg no idx ("
           << bp.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU()  <<", "
           << bp.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU()  <<") ("
           << ep.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU()  <<", "
           << ep.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU()  <<") "
           << getTech()->getLayer(lNum)->getName()
           <<endl;
    }
  } else if (connFig->typeId() == drcVia) {
    auto obj = static_cast<drVia*>(connFig);
    frPoint bp;
    obj->getOrigin(bp);
    auto layer1Num = obj->getViaDef()->getLayer1Num();
    auto layer2Num = obj->getViaDef()->getLayer2Num();
    if (gridGraph.hasMazeIdx(bp, layer1Num) && gridGraph.hasMazeIdx(bp, layer2Num)) {
      FlexMazeIdx bi, ei;
      gridGraph.getMazeIdx(bi, bp, layer1Num);
      gridGraph.getMazeIdx(ei, bp, layer2Num);
      obj->setMazeIdx(bi, ei);
      //cout <<"has idx via" <<endl;
    } else {
      cout <<"Error: initMazeIdx_connFig via no idx ("
           << bp.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU()  <<", "
           << bp.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU()  <<") "
           << getTech()->getLayer(layer1Num + 1)->getName()
           <<endl;
    }
  } else if (connFig->typeId() == drcPatchWire) {

  } else {
    cout <<"Error: initMazeIdx_connFig unsupported type" <<endl;
  }
}

void FlexDRWorker::initMazeIdx_ap(drAccessPattern *ap) {
  frPoint bp;
  ap->getPoint(bp);
  auto lNum = ap->getBeginLayerNum();
  if (gridGraph.hasMazeIdx(bp, lNum)) {
    FlexMazeIdx bi;
    gridGraph.getMazeIdx(bi, bp, lNum);
    ap->setMazeIdx(bi);
    // set curr layer on track status
    if (getDesign()->getTech()->getLayer(lNum)->getDir() == frcHorzPrefRoutingDir) {
      if (gridGraph.hasGridCost(bi.x(), bi.y(), bi.z(), frDirEnum::W) ||
          gridGraph.hasGridCost(bi.x(), bi.y(), bi.z(), frDirEnum::E)) {
        ap->setOnTrack(false, true);
      }
    } else {
      if (gridGraph.hasGridCost(bi.x(), bi.y(), bi.z(), frDirEnum::S) ||
          gridGraph.hasGridCost(bi.x(), bi.y(), bi.z(), frDirEnum::N)) {
        ap->setOnTrack(false, false);
      }
    }
    //cout <<"has idx via" <<endl;
  } else {
    cout <<"Error: initMazeIdx_ap no idx ("
         << bp.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU()  <<", "
         << bp.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU()  <<") "
         << getTech()->getLayer(lNum)->getName()
         <<endl;
  }

  if (gridGraph.hasMazeIdx(bp, lNum + 2)) {
    FlexMazeIdx bi;
    gridGraph.getMazeIdx(bi, bp, lNum + 2);
    // set curr layer on track status
    if (getDesign()->getTech()->getLayer(lNum + 2)->getDir() == frcHorzPrefRoutingDir) {
      if (gridGraph.hasGridCost(bi.x(), bi.y(), bi.z(), frDirEnum::W) ||
          gridGraph.hasGridCost(bi.x(), bi.y(), bi.z(), frDirEnum::E)) {
        ap->setOnTrack(false, true);
      }
    } else {
      if (gridGraph.hasGridCost(bi.x(), bi.y(), bi.z(), frDirEnum::S) ||
          gridGraph.hasGridCost(bi.x(), bi.y(), bi.z(), frDirEnum::N)) {
        ap->setOnTrack(false, false);
      }
    }
    //cout <<"has idx via" <<endl;
  } else {
    ;
  }
}

void FlexDRWorker::initMazeIdx() {
  for (auto &net: nets) {
    for (auto &connFig: net->getExtConnFigs()) {
      initMazeIdx_connFig(connFig.get());
    }
    for (auto &connFig: net->getRouteConnFigs()) {
      initMazeIdx_connFig(connFig.get());
    }
    for (auto &pin: net->getPins()) {
      for (auto &ap: pin->getAccessPatterns()) {
        initMazeIdx_ap(ap.get());
      }
    }
  }
}

void FlexDRWorker::initMazeCost_ap_planarGrid_helper(const FlexMazeIdx &mi, const frDirEnum &dir, frCoord bloatLen, bool isAddPathCost) {
  frCoord prevLen = 0;
  frCoord currLen = 0;
  frMIdx x = mi.x();
  frMIdx y = mi.y();
  frMIdx z = mi.z();
  while(1) {
    if (currLen > bloatLen) {
      break;
    }
    if (isAddPathCost) {
      gridGraph.setGridCost(x, y, z, dir);
      gridGraph.setGridCost(x, y, z, frDirEnum::D);
      gridGraph.setGridCost(x, y, z, frDirEnum::U);
    } else {
      gridGraph.resetGridCost(x, y, z, dir);
      gridGraph.resetGridCost(x, y, z, frDirEnum::D);
      gridGraph.resetGridCost(x, y, z, frDirEnum::U);
    }
    switch(dir) {
      case frDirEnum::W:
        --x;
        currLen += gridGraph.getEdgeLength(x, y, z, frDirEnum::W);
        break;
      case frDirEnum::E:
        ++x;
        currLen += gridGraph.getEdgeLength(x, y, z, frDirEnum::E);
        break;
      case frDirEnum::S:
        --y;
        currLen += gridGraph.getEdgeLength(x, y, z, frDirEnum::S);
        break;
      case frDirEnum::N:
        ++y;
        currLen += gridGraph.getEdgeLength(x, y, z, frDirEnum::N);
        break;
      default:
        ;
    }
    if (prevLen == currLen) {
      break;
    } else {
      prevLen = currLen;
    }
  }
}

void FlexDRWorker::initMazeCost_ap_planar_helper(const FlexMazeIdx &mi, const frDirEnum &dir, frCoord bloatLen, bool isAddPathCost) {
  frCoord prevLen = 0;
  frCoord currLen = 0;
  frMIdx x = mi.x();
  frMIdx y = mi.y();
  frMIdx z = mi.z();
  while(1) {
    if (currLen > bloatLen) {
      break;
    }
    if (isAddPathCost) {
      // gridGraph.setShapePlanar(x, y, z);
      gridGraph.addShapeCostPlanar(x, y, z);
    } else {
      // gridGraph.resetShapePlanar(x, y, z);
      gridGraph.subShapeCostPlanar(x, y, z);
    }
    switch(dir) {
      case frDirEnum::W:
        --x;
        currLen += gridGraph.getEdgeLength(x, y, z, frDirEnum::W);
        break;
      case frDirEnum::E:
        ++x;
        currLen += gridGraph.getEdgeLength(x, y, z, frDirEnum::E);
        break;
      case frDirEnum::S:
        --y;
        currLen += gridGraph.getEdgeLength(x, y, z, frDirEnum::S);
        break;
      case frDirEnum::N:
        ++y;
        currLen += gridGraph.getEdgeLength(x, y, z, frDirEnum::N);
        break;
      default:
        ;
    }
    if (prevLen == currLen) {
      break;
    } else {
      prevLen = currLen;
    }
  }
}

void FlexDRWorker::initMazeCost_ap_helper(drNet* net, bool isAddPathCost) {
  FlexMazeIdx mi;
  frLayerNum lNum;
  frCoord defaultWidth;
  //int planarBloatNumWidth = 3;
  // int planarGridBloatNumWidth = 5;
  int planarGridBloatNumWidth = 10;
  for (auto &pin: net->getPins()) {
    bool isStdCellPin = true;
    auto term = pin->getFrTerm();
    if (term) {
      // macro cell or stdcell
      if (term->typeId() == frcInstTerm) {
        if (static_cast<frInstTerm*>(term)->getInst()->getRefBlock()->getMacroClass() == MacroClassEnum::BLOCK ||
            static_cast<frInstTerm*>(term)->getInst()->getRefBlock()->getMacroClass() == MacroClassEnum::PAD ||
            static_cast<frInstTerm*>(term)->getInst()->getRefBlock()->getMacroClass() == MacroClassEnum::PAD_POWER ||
            static_cast<frInstTerm*>(term)->getInst()->getRefBlock()->getMacroClass() == MacroClassEnum::RING) {
          isStdCellPin = false;
          //cout <<"curr dPin is macro pin" <<endl;
        } else {
          //cout <<"curr dPin is stdcell pin" <<endl;
        }
      // IO
      } else if (term->typeId() == frcTerm) {
        isStdCellPin = false;
        //cout <<"curr dPin is io pin" <<endl;
      }
    } else {
      continue;
    }

    bool hasUpperOnTrackAP = false;
    if (isStdCellPin) {
      for (auto &ap: pin->getAccessPatterns()) {
        lNum = ap->getBeginLayerNum();
        if (ap->hasValidAccess(frDirEnum::U)) {
          if (getDesign()->getTech()->getLayer(lNum+2)->getDir() == frcHorzPrefRoutingDir && ap->isOnTrack(true)) {
            hasUpperOnTrackAP = true;
            break;
          }
          if (getDesign()->getTech()->getLayer(lNum+2)->getDir() == frcVertPrefRoutingDir && ap->isOnTrack(false)) {
            hasUpperOnTrackAP = true;
            break;
          }
        }
      }
    }

    for (auto &ap: pin->getAccessPatterns()) {
      ap->getMazeIdx(mi);
      lNum = ap->getBeginLayerNum();
      defaultWidth = getDesign()->getTech()->getLayer(lNum)->getWidth();
      if (ap->hasValidAccess(frDirEnum::U)) {
        lNum = ap->getBeginLayerNum();
        if (lNum + 2 <= getDesign()->getTech()->getTopLayerNum()) {
          auto upperDefaultWidth = getDesign()->getTech()->getLayer(lNum+2)->getWidth();
          if (getDesign()->getTech()->getLayer(lNum+2)->getDir() == frcHorzPrefRoutingDir && !ap->isOnTrack(true)) {
            if (!hasUpperOnTrackAP) {
              auto upperMi = FlexMazeIdx(mi.x(), mi.y(), mi.z()+1);
              initMazeCost_ap_planarGrid_helper(upperMi, frDirEnum::W, planarGridBloatNumWidth * upperDefaultWidth, isAddPathCost);
              initMazeCost_ap_planarGrid_helper(upperMi, frDirEnum::E, planarGridBloatNumWidth * upperDefaultWidth, isAddPathCost);
            }
          }
          if (getDesign()->getTech()->getLayer(lNum+2)->getDir() == frcVertPrefRoutingDir && !ap->isOnTrack(false)) {
            if (!hasUpperOnTrackAP) {
              auto upperMi = FlexMazeIdx(mi.x(), mi.y(), mi.z()+1);
              initMazeCost_ap_planarGrid_helper(upperMi, frDirEnum::N, planarGridBloatNumWidth * upperDefaultWidth, isAddPathCost);
              initMazeCost_ap_planarGrid_helper(upperMi, frDirEnum::S, planarGridBloatNumWidth * upperDefaultWidth, isAddPathCost);
            }
          }
        }

        if (isAddPathCost) {
          // gridGraph.setShapeVia(mi.x(), mi.y(), mi.z());
          // gridGraph.addShapeCostVia(mi.x(), mi.y(), mi.z());
          gridGraph.resetOverrideShapeCostVia(mi.x(), mi.y(), mi.z());
        } else {
          // gridGraph.resetShapeVia(mi.x(), mi.y(), mi.z());
          // gridGraph.subShapeCostVia(mi.x(), mi.y(), mi.z());
          gridGraph.setOverrideShapeCostVia(mi.x(), mi.y(), mi.z());
        }
      }

      if (ap->hasValidAccess(frDirEnum::W)) {
        //initMazeCost_ap_planar_helper(mi, frDirEnum::W, planarBloatNumWidth * defaultWidth, isAddPathCost);
        // if (!ap->isOnTrack(true) && !isStdCellPin) {
        if (!isStdCellPin) {
          initMazeCost_ap_planarGrid_helper(mi, frDirEnum::W, planarGridBloatNumWidth * defaultWidth, isAddPathCost);
        }
      }
      if (ap->hasValidAccess(frDirEnum::E)) {
        //initMazeCost_ap_planar_helper(mi, frDirEnum::E, planarBloatNumWidth * defaultWidth, isAddPathCost);
        // if (!ap->isOnTrack(true) && !isStdCellPin) {
        if (!isStdCellPin) {
          initMazeCost_ap_planarGrid_helper(mi, frDirEnum::E, planarGridBloatNumWidth * defaultWidth, isAddPathCost);
        }
      }
      if (ap->hasValidAccess(frDirEnum::S)) {
        //initMazeCost_ap_planar_helper(mi, frDirEnum::S, planarBloatNumWidth * defaultWidth, isAddPathCost);
        // if (!ap->isOnTrack(false) && !isStdCellPin) {
        if (!isStdCellPin) {
          initMazeCost_ap_planarGrid_helper(mi, frDirEnum::S, planarGridBloatNumWidth * defaultWidth, isAddPathCost);
        }
      }
      if (ap->hasValidAccess(frDirEnum::N)) {
        //initMazeCost_ap_planar_helper(mi, frDirEnum::N, planarBloatNumWidth * defaultWidth, isAddPathCost);
        // if (!ap->isOnTrack(false) && !isStdCellPin) {
        if (!isStdCellPin) {
          initMazeCost_ap_planarGrid_helper(mi, frDirEnum::N, planarGridBloatNumWidth * defaultWidth, isAddPathCost);
        }
      }
    }
  }
}

void FlexDRWorker::initMazeCost_ap() {
  bool enableOutput = false;
  //bool enableOutput = true;
  int cnt = 0;
  FlexMazeIdx mi;
  for (auto &net: nets) {
    for (auto &pin: net->getPins()) {
      for (auto &ap: pin->getAccessPatterns()) {
        ap->getMazeIdx(mi);
        if (!ap->hasValidAccess(frDirEnum::E)) {
          gridGraph.setBlocked(mi.x(), mi.y(), mi.z(), frDirEnum::E);
        } else {
          gridGraph.resetBlocked(mi.x(), mi.y(), mi.z(), frDirEnum::E);
        }

        if (!ap->hasValidAccess(frDirEnum::W)) {
          gridGraph.setBlocked(mi.x(), mi.y(), mi.z(), frDirEnum::W);
        } else {
          gridGraph.resetBlocked(mi.x(), mi.y(), mi.z(), frDirEnum::W);
        }

        if (!ap->hasValidAccess(frDirEnum::N)) {
          gridGraph.setBlocked(mi.x(), mi.y(), mi.z(), frDirEnum::N);
        } else {
          gridGraph.resetBlocked(mi.x(), mi.y(), mi.z(), frDirEnum::N);
        }

        if (!ap->hasValidAccess(frDirEnum::S)) {
          gridGraph.setBlocked(mi.x(), mi.y(), mi.z(), frDirEnum::S);
        } else {
          gridGraph.resetBlocked(mi.x(), mi.y(), mi.z(), frDirEnum::S);
        }

        if (!ap->hasValidAccess(frDirEnum::U)) {
          gridGraph.setBlocked(mi.x(), mi.y(), mi.z(), frDirEnum::U);
        } else {
          gridGraph.resetBlocked(mi.x(), mi.y(), mi.z(), frDirEnum::U);
        }

        if (!ap->hasValidAccess(frDirEnum::D)) {
          gridGraph.setBlocked(mi.x(), mi.y(), mi.z(), frDirEnum::D);
        } else {
          gridGraph.resetBlocked(mi.x(), mi.y(), mi.z(), frDirEnum::D);
        }

        //if (ap->hasValidAccess(frDirEnum::E) ||
        //    ap->hasValidAccess(frDirEnum::S) ||
        //    ap->hasValidAccess(frDirEnum::W) ||
        //    ap->hasValidAccess(frDirEnum::N)) {
        //  gridGraph.resetShapePlanar(mi.x(), mi.y(), mi.z());
        //}
        // currently hasValidAccess down is somehow true......
        //if (ap->hasValidAccess(frDirEnum::D)) {
        //  gridGraph.resetShapeVia(mi.x(), mi.y(), mi.z() - 1);
        //}

        // set when routing this net
        //if (ap->hasValidAccess(frDirEnum::U)) {
        //  gridGraph.resetShapeVia(mi.x(), mi.y(), mi.z());
        //  //gridGraph.resetShapePlanar(mi.x(), mi.y(), mi.z());
        //}

        if (ap->hasAccessViaDef(frDirEnum::U)) {
          gridGraph.setSVia(mi.x(), mi.y(), mi.z());
          apSVia[mi] = ap.get();
          if (ap->getAccessViaDef() !=
              getDesign()->getTech()->getLayer(ap->getBeginLayerNum() + 1)->getDefaultViaDef()) {
            cnt++;
          }
        }
      }
    }
  }
  if (enableOutput) {
    cout <<"@@Test: " <<cnt <<" svia detected" <<endl;
  }
}
