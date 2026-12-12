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

void FlexDRWorker::initMazeCost_marker_fixMode_0(const frMarker &marker) {
  bool enableOutput = false;
  auto &workerRegionQuery = getWorkerRegionQuery();
  vector<rq_rptr_value_t<drConnFig> > results;
  frBox mBox, bloatBox;
  FlexMazeIdx mIdx1, mIdx2;
  int xDim, yDim, zDim;
  gridGraph.getDim(xDim, yDim, zDim);

  results.clear();
  marker.getBBox(mBox);
  if (!getDrcBox().overlaps(mBox)) {
    return;
  }
  auto lNum   = marker.getLayerNum();
  frCoord bloatDist;
  if (getDesign()->getTech()->getLayer(lNum)->getType() == frLayerTypeEnum::CUT) {
    bloatDist = getDesign()->getTech()->getLayer(lNum - 1)->getWidth() * workerMarkerBloatWidth;
  } else {
    bloatDist = getDesign()->getTech()->getLayer(lNum)->getWidth() * workerMarkerBloatWidth;
  }
  mBox.bloat(bloatDist, bloatBox);
  if (enableOutput) {
    double dbu = getDesign()->getTopBlock()->getDBUPerUU();
    cout <<"marker @(" <<mBox.left()  / dbu <<", " <<mBox.bottom() / dbu <<") ("
                       <<mBox.right() / dbu <<", " <<mBox.top()    / dbu <<") "
         <<getDesign()->getTech()->getLayer(lNum)->getName() <<" " <<bloatDist
         <<endl;
  }
  //bool markerHasDir = marker.hasDir();
  //bool isHSpc = marker.isH();
  workerRegionQuery.query(bloatBox, lNum, results);
  frBox objBox;
  for (auto &[boostB, connFig]: results) {
    objBox.set(boostB.min_corner().x(), boostB.min_corner().y(), boostB.max_corner().x(), boostB.max_corner().y());
    // for pathseg-related marker, bloat marker by half width and add marker cost planar
    if (connFig->typeId() == drcPathSeg) {
      //cout <<"@@pathseg" <<endl;
      //if (markerHasDir && isHSpc && objBox.top() != mBox.bottom() && objBox.bottom() != mBox.top()) {
      //  continue;
      //}
      //if (markerHasDir && !isHSpc && objBox.right() != mBox.left() && objBox.left() != mBox.right()) {
      //  continue;
      //}
      // update marker dist
      auto dx = max(max(objBox.left(),   mBox.left())   - min(objBox.right(), mBox.right()), 0);
      auto dy = max(max(objBox.bottom(), mBox.bottom()) - min(objBox.top(),   mBox.top()),   0);
      connFig->getNet()->updateMarkerDist(dx * dx + dy * dy);

      connFig->getNet()->setRipup();
      if (enableOutput) {
        cout <<"ripup pathseg from " <<connFig->getNet()->getFrNet()->getName() <<endl;
      }
      // new
      gridGraph.getIdxBox(mIdx1, mIdx2, bloatBox);
      auto obj = static_cast<drPathSeg*>(connFig);
      FlexMazeIdx psMIdx1, psMIdx2;
      obj->getMazeIdx(psMIdx1, psMIdx2);
      bool isH = (psMIdx1.y() == psMIdx2.y());
      if (isH) {
        for (int i = max(0, max(psMIdx1.x(), mIdx1.x() - 1));
             i <= min(xDim - 1, (psMIdx2.x(), mIdx2.x() + 1)); i++) {
          gridGraph.addMarkerCostPlanar(i, psMIdx1.y(), psMIdx1.z());
          if (enableOutput) {
            cout <<"add marker cost planar @(" <<i <<", " <<psMIdx1.y() <<", " <<psMIdx1.z() <<")" <<endl;
          }
          planarHistoryMarkers.insert(FlexMazeIdx(i, psMIdx1.y(), psMIdx1.z()));
        }
      } else {
        for (int i = max(0, max(psMIdx1.y(), mIdx1.y() - 1));
             i <= min(yDim - 1, min(psMIdx2.y(), mIdx2.y() + 1)); i++) {
          gridGraph.addMarkerCostPlanar(psMIdx1.x(), i, psMIdx1.z());
          if (enableOutput) {
            cout <<"add marker cost planar @(" <<psMIdx1.x() <<", " <<i <<", " <<psMIdx1.z() <<")" <<endl;
          }
          planarHistoryMarkers.insert(FlexMazeIdx(psMIdx1.x(), i, psMIdx1.z()));
        }
      }

    // for via-related marker, add marker cost via
    } else if (connFig->typeId() == drcVia) {
      //cout <<"@@via" <<endl;
      //if (markerHasDir && isHSpc && objBox.top() != mBox.bottom() && objBox.bottom() != mBox.top()) {
      //  continue;
      //}
      //if (markerHasDir && !isHSpc && objBox.right() != mBox.left() && objBox.left() != mBox.right()) {
      //  continue;
      //}
      if (getDesign()->getTech()->getLayer(lNum)->getType() == frLayerTypeEnum::ROUTING &&
          marker.getConstraint()->typeId() == frConstraintTypeEnum::frcShortConstraint) {
        continue;
      }
      // update marker dist
      auto dx = max(max(objBox.left(),   mBox.left())   - min(objBox.right(), mBox.right()), 0);
      auto dy = max(max(objBox.bottom(), mBox.bottom()) - min(objBox.top(),   mBox.top()),   0);
      connFig->getNet()->updateMarkerDist(dx * dx + dy * dy);

      auto obj = static_cast<drVia*>(connFig);
      obj->getMazeIdx(mIdx1, mIdx2);
      connFig->getNet()->setRipup();
      gridGraph.addMarkerCostVia(mIdx1.x(), mIdx1.y(), mIdx1.z());
      if (enableOutput) {
        cout <<"ripup via from " <<connFig->getNet()->getFrNet()->getName() <<endl;
      }
      if (enableOutput) {
        cout <<"add marker cost via @(" <<mIdx1.x() <<", " <<mIdx1.y() <<", " <<mIdx1.z() <<")" <<endl;
      }
      viaHistoryMarkers.insert(mIdx1);
    } else if (connFig->typeId() == drcPatchWire) {
      // TODO: could add marker // for now we think the other part in the violation would not be patchWire
      auto obj = static_cast<drPatchWire*>(connFig);
      // update marker dist
      auto dx = max(max(objBox.left(),   mBox.left())   - min(objBox.right(), mBox.right()), 0);
      auto dy = max(max(objBox.bottom(), mBox.bottom()) - min(objBox.top(),   mBox.top()),   0);
      connFig->getNet()->updateMarkerDist(dx * dx + dy * dy);

      frPoint bp;
      obj->getOrigin(bp);
      if (getExtBox().contains(bp)) {
        gridGraph.getMazeIdx(mIdx1, bp, lNum);
        connFig->getNet()->setRipup();
        gridGraph.addMarkerCostPlanar(mIdx1.x(), mIdx1.y(), mIdx1.z());
        planarHistoryMarkers.insert(FlexMazeIdx(mIdx1.x(), mIdx1.y(), mIdx1.z()));
        if (enableOutput) {
          cout <<"ripup pwire from " <<connFig->getNet()->getFrNet()->getName() <<endl;
        }
        if (enableOutput) {
          cout <<"add marker cost pwire @(" <<mIdx1.x() <<", " <<mIdx1.y() <<", " <<mIdx1.z() <<")" <<endl;
        }
      }
    } else {
      cout <<"Error: unsupported dr type" <<endl;
    }
  }
}

void FlexDRWorker::initMazeCost_marker_fixMode_1(const frMarker &marker, bool keepViaNet) {
  //bool enableOutput = false;
  bool enableOutput = true;

  auto &workerRegionQuery = getWorkerRegionQuery();
  vector<rq_rptr_value_t<drConnFig> > results;
  frBox mBox, bloatBox;
  FlexMazeIdx mIdx1, mIdx2;
  int xDim, yDim, zDim;
  gridGraph.getDim(xDim, yDim, zDim);

  marker.getBBox(mBox);
  auto lNum   = marker.getLayerNum();
  //if (enableOutput) {
  //  double dbu = getDesign()->getTopBlock()->getDBUPerUU();
  //  cout <<"marker @(" <<mBox.left()  / dbu <<", " <<mBox.bottom() / dbu <<") ("
  //                     <<mBox.right() / dbu <<", " <<mBox.top()    / dbu <<") "
  //       <<getDesign()->getTech()->getLayer(lNum)->getName()
  //       <<endl;
  //}
  // skip if marker outside of routebox, ignore drcbox here because we would like to push wire
  if (!getRouteBox().overlaps(mBox)) {
    //if (enableOutput) {
    //  cout <<"  out of route box" <<endl;
    //}
    return;
  }
  // skip if marker not metal layer
  if (!(getDesign()->getTech()->getLayer(lNum)->getType() == frLayerTypeEnum::ROUTING)) {
    //if (enableOutput) {
    //  cout <<"  not routing layer" <<endl;
    //}
    return;
  }
  // skip if marker is unknown type
  if (!(marker.getConstraint()->typeId() == frConstraintTypeEnum::frcShortConstraint   ||
        marker.getConstraint()->typeId() == frConstraintTypeEnum::frcSpacingConstraint ||
        marker.getConstraint()->typeId() == frConstraintTypeEnum::frcSpacingEndOfLineConstraint ||
        marker.getConstraint()->typeId() == frConstraintTypeEnum::frcSpacingTablePrlConstraint ||
        marker.getConstraint()->typeId() == frConstraintTypeEnum::frcSpacingTableTwConstraint)) {
    //if (enableOutput) {
    //  cout <<"  unknown type" <<endl;
    //}
    return;
  }
  // skip if not fat via
  bool hasFatVia = false;
  results.clear();
  workerRegionQuery.query(mBox, lNum, results);
  frBox objBox;
  bool bloatXp = false; // bloat to x+ dir
  bool bloatXn = false; // bloat to x- dir
  bool bloatYp = false; // bloat to y+ dir
  bool bloatYn = false; // bloat to y- dir
  int  numVias = 0;
  frCoord defaultWidth = getDesign()->getTech()->getLayer(lNum)->getWidth();
  frCoord viaWidth = 0;
  bool isLayerH = (getDesign()->getTech()->getLayer(lNum)->getDir() == frcHorzPrefRoutingDir);
  drNet* viaNet = nullptr;
  for (auto &[boostB, connFig]: results) {
    if (connFig->typeId() == drcVia) {
      //cout <<"@@via" <<endl;
      objBox.set(boostB.min_corner().x(), boostB.min_corner().y(), boostB.max_corner().x(), boostB.max_corner().y());
      viaNet = connFig->getNet();
      if (marker.hasDir()) { // spacing violation
        if (marker.isH() && isLayerH) {
          if (objBox.top()    == mBox.bottom()) {
            bloatYp = true;
          }
          if (objBox.bottom() == mBox.top()) {
            bloatYn = true;
          }
          if (objBox.top() - objBox.bottom() > defaultWidth) {
            hasFatVia = true;
            viaWidth = objBox.top() - objBox.bottom();
          }
        } else if ((!marker.isH()) && (!isLayerH)) {
          if (objBox.right()  == mBox.left()) {
            bloatXp = true;
          }
          if (objBox.left()   == mBox.right()) {
            bloatXn = true;
          }
          if (objBox.right() - objBox.left() > defaultWidth) {
            hasFatVia = true;
            viaWidth = objBox.right() - objBox.left();
          }
        }
      } else { // short violation
        bloatXp = true;
        bloatXn = true;
        bloatYp = true;
        bloatYn = true;
        if (isLayerH) {
          if (objBox.top() - objBox.bottom() > defaultWidth) {
            hasFatVia = true;
            viaWidth = objBox.top() - objBox.bottom();
          }
        } else {
          if (objBox.right() - objBox.left() > defaultWidth) {
            hasFatVia = true;
            viaWidth = objBox.right() - objBox.left();
          }
        }
      }
      numVias++;
    }
  }
  // skip if no via or more than one via
  if (numVias != 1) {
    //if (enableOutput) {
    //  cout <<"  #vias=" <<numVias <<endl;
    //}
    return;
  }
  // skip if no fat via
  if (!hasFatVia) {
    //if (enableOutput) {
    //  cout <<"  not fat via or spacing dir not perp to pref dir" <<endl;
    //}
    return;
  }

  // calc bloat box
  frCoord bloatDist;
  //bloatDist = getDesign()->getTech()->getLayer(lNum)->getWidth() * workerMarkerBloatWidth;
  bloatDist = getDesign()->getTech()->getLayer(lNum)->getWidth() * viaWidth;
  mBox.bloat(bloatDist, bloatBox);
  bloatBox.set(bloatXn ? bloatBox.left()   : mBox.left(),
               bloatYn ? bloatBox.bottom() : mBox.bottom(),
               bloatXp ? bloatBox.right()  : mBox.right(),
               bloatYp ? bloatBox.top()    : mBox.top());

  if (enableOutput) {
    double dbu = getDesign()->getTopBlock()->getDBUPerUU();
    cout <<"marker @(" <<mBox.left()  / dbu <<", " <<mBox.bottom() / dbu <<") ("
                       <<mBox.right() / dbu <<", " <<mBox.top()    / dbu <<") "
         <<getDesign()->getTech()->getLayer(lNum)->getName()
         <<endl;
  }

  // get all objs
  results.clear();
  workerRegionQuery.query(bloatBox, lNum, results);
  for (auto &[boostB, connFig]: results) {
    objBox.set(boostB.min_corner().x(), boostB.min_corner().y(), boostB.max_corner().x(), boostB.max_corner().y());
    // do not add marker cost for ps, rely on DRCCOST
    if (connFig->typeId() == drcPathSeg) {
      //cout <<"@@pathseg" <<endl;
      auto currNet = connFig->getNet();
      // update marker dist
      auto dx = max(max(objBox.left(),   mBox.left())   - min(objBox.right(), mBox.right()), 0);
      auto dy = max(max(objBox.bottom(), mBox.bottom()) - min(objBox.top(),   mBox.top()),   0);
      connFig->getNet()->updateMarkerDist(dx * dx + dy * dy);
      if (viaNet != currNet) {
        currNet->setRipup();
        if (enableOutput) {
          double dbu = getDesign()->getTopBlock()->getDBUPerUU();
          cout <<"ripup pathseg from " <<connFig->getNet()->getFrNet()->getName()
               <<", dist=" <<sqrt(dx * dx + dy * dy) / dbu <<endl;
        }
      }
    // add marker cost via
    } else if (connFig->typeId() == drcVia) {
      //cout <<"@@via" <<endl;
      // update marker dist
      //auto dx = max(max(objBox.left(),   mBox.left())   - min(objBox.right(), mBox.right()), 0);
      //auto dy = max(max(objBox.bottom(), mBox.bottom()) - min(objBox.top(),   mBox.top()),   0);
      //connFig->getNet()->updateMarkerDist(dx * dx + dy * dy);

      if (!keepViaNet) {
        //if (viaNet == currNet) {
          connFig->getNet()->updateMarkerDist(-1);
        //}
        auto obj = static_cast<drVia*>(connFig);
        obj->getMazeIdx(mIdx1, mIdx2);
        connFig->getNet()->setRipup();
        //gridGraph.addMarkerCostVia(mIdx1.x(), mIdx1.y(), mIdx1.z());
        if (enableOutput) {
          cout <<"ripup via from " <<connFig->getNet()->getFrNet()->getName() <<endl;
        }
        //if (enableOutput) {
        //  cout <<"add marker cost via @(" <<mIdx1.x() <<", " <<mIdx1.y() <<", " <<mIdx1.z() <<")" <<endl;
        //}
        //viaHistoryMarkers.insert(mIdx1);
      }
    } else if (connFig->typeId() == drcPatchWire) {
      // TODO: could add marker // for now we think the other part in the violation would not be patchWire
    } else {
      cout <<"Error: unsupported dr type" <<endl;
    }
  }
}

void FlexDRWorker::initMazeCost_marker_route_queue_addHistoryCost(const frMarker &marker) {
  bool enableOutput = false;
  //bool enableOutput = true;
  // bool isSameNetCut = false;
  // int sameNetViaCnt = 0;

  auto &workerRegionQuery = getWorkerRegionQuery();
  vector<rq_rptr_value_t<drConnFig> > results;
  frBox mBox, bloatBox;
  FlexMazeIdx mIdx1, mIdx2;
  set<drNet*> vioNets; // for self-violation, only add cost for one side (experiment with self cut spacing)

  marker.getBBox(mBox);
  auto lNum   = marker.getLayerNum();

  workerRegionQuery.query(mBox, lNum, results);
  frPoint bp, ep;
  frBox objBox;
  frCoord width;
  frSegStyle segStyle;
  FlexMazeIdx objMIdx1, objMIdx2;

  // if (marker.getSrcs().size() == 1) {
  //   auto fNet = *(marker.getSrcs().begin());
  //   for (auto &[boostB, connFig]: results) {
  //     if (connFig->typeId() == drcVia) {
  //       auto obj = static_cast<drVia*>(connFig);
  //       if (obj->getNet()->getFrNet() == fNet) {
  //         sameNetViaCnt++;
  //       }
  //     }
  //   }
  //   if (sameNetViaCnt >= 2) {
  //     isSameNetCut = true;
  //   }
  // }

  // if (isSameNetCut) {
  //   cout << "here\n"
  // }

  for (auto &[boostB, connFig]: results) {
    objBox.set(boostB.min_corner().x(), boostB.min_corner().y(), boostB.max_corner().x(), boostB.max_corner().y());
    if (connFig->typeId() == drcPathSeg) {
      auto obj = static_cast<drPathSeg*>(connFig);
      // skip if unfixable obj
      obj->getPoints(bp, ep);
      if (!(getRouteBox().contains(bp) && getRouteBox().contains(ep))) {
        continue;
      }
      // if (isSameNetCut) {
      //   continue;
      // }
      // skip if curr is irrelavant spacing violation
      //if (marker.hasDir() && marker.isH() && objBox.top() != mBox.bottom() && objBox.bottom() != mBox.top()) {
      //  continue;
      //} else if (marker.hasDir() && !marker.isH() && objBox.right() != mBox.left() && objBox.left() != mBox.right()) {
      //  continue;
      //}
      // add history cost
      // get points to mark up, markup up to "width" grid points to the left and right of pathseg
      obj->getStyle(segStyle);
      width = segStyle.getWidth();
      mBox.bloat(width, bloatBox);
      gridGraph.getIdxBox(mIdx1, mIdx2, bloatBox);

      obj->getMazeIdx(objMIdx1, objMIdx2);
      bool isH = (objMIdx1.y() == objMIdx2.y());
      // temporarily bloat marker at most 4X width to find neighboring grid point
      // block at least two width grid points to ensure no matter where the startpoint is
      for (int i = 0; i < 5; i++) {
        if (i == 4) {
          cout <<"Warning: marker bloat 4x width but could not find two grids to add marker cost" <<endl;
          cout << "  marker -- src: ";
          for (auto src: marker.getSrcs()) {
            if (src) {
              switch (src->typeId()) {
                case frcNet:
                  cout << (static_cast<frNet*>(src))->getName() << " ";
                  break;
                case frcInstTerm: {
                  frInstTerm* instTerm = (static_cast<frInstTerm*>(src));
                  cout <<instTerm->getInst()->getName() <<"/" <<instTerm->getTerm()->getName() << " ";
                  break;
                }
                case frcTerm: {
                  frTerm* term = (static_cast<frTerm*>(src));
                  cout <<"PIN/" << term->getName() << " ";
                  break;
                }
                case frcInstBlockage: {
                  frInstBlockage* instBlockage = (static_cast<frInstBlockage*>(src));
                  cout <<instBlockage->getInst()->getName() <<"/OBS" << " ";
                  break;
                }
                case frcBlockage: {
                  cout << "PIN/OBS" << " ";
                  break;
                }
                default:
                  ;
              }
            }
            cout << "\n";
            // get violation bbox
            frBox bbox;
            marker.getBBox(bbox);
            double dbu = design->getTech()->getDBUPerUU();
            cout << "    bbox = ( " << bbox.left() / dbu << ", " << bbox.bottom() / dbu << " ) - ( "
                   << bbox.right() / dbu << ", " << bbox.top() / dbu << " ) on Layer ";
            if (getTech()->getLayer(marker.getLayerNum())->getType() == frLayerTypeEnum::CUT &&
                marker.getLayerNum() - 1 >= getTech()->getBottomLayerNum()) {
              cout << getTech()->getLayer(marker.getLayerNum() - 1)->getName() << "\n";
            } else {
              cout << getTech()->getLayer(marker.getLayerNum())->getName() << "\n";
            }
          }
        }
        if (isH && max(objMIdx1.x(), mIdx1.x()) >= min(objMIdx2.x(), mIdx2.x())) {
          bloatBox.bloat(width, bloatBox);
          //cout <<"i=" <<i <<" " <<width <<", " <<bloatBox <<endl;
        } else if ((!isH) && max(objMIdx1.y(), mIdx1.y()) >= min(objMIdx2.y(), mIdx2.y())) {
          bloatBox.bloat(width, bloatBox);
          //cout <<bloatBox <<endl;
        } else {
          break;
        }
        gridGraph.getIdxBox(mIdx1, mIdx2, bloatBox);
      }
      if (isH) {
        for (int i = max(objMIdx1.x(), mIdx1.x()); i <= min(objMIdx2.x(), mIdx2.x()); i++) {
          gridGraph.addMarkerCostPlanar(i, objMIdx1.y(), objMIdx1.z());
          if (enableOutput) {
            cout <<"add marker cost planar @(" <<i <<", " <<objMIdx1.y() <<", " <<objMIdx1.z() <<")" <<endl;
          }
          planarHistoryMarkers.insert(FlexMazeIdx(i, objMIdx1.y(),objMIdx1.z()));
        }
      } else {
        for (int i = max(objMIdx1.y(), mIdx1.y()); i <= min(objMIdx2.y(), mIdx2.y()); i++) {
          gridGraph.addMarkerCostPlanar(objMIdx1.x(), i, objMIdx1.z());
          if (enableOutput) {
            cout <<"add marker cost planar @(" <<objMIdx1.x() <<", " <<i <<", " <<objMIdx1.z() <<")" <<endl;
          }
          planarHistoryMarkers.insert(FlexMazeIdx(objMIdx1.x(), i, objMIdx1.z()));
        }
      }
    } else if (connFig->typeId() == drcVia) {
      auto obj = static_cast<drVia*>(connFig);
      obj->getOrigin(bp);
      // skip if unfixable obj
      if (!getRouteBox().contains(bp)) {
        continue;
      }
      // skip if curr is irrelavant spacing violation
      //if (marker.hasDir() && marker.isH() && objBox.top() != mBox.bottom() && objBox.bottom() != mBox.top()) {
      //  continue;
      //} else if (marker.hasDir() && !marker.isH() && objBox.right() != mBox.left() && objBox.left() != mBox.right()) {
      //  continue;
      //}
      if (vioNets.find(obj->getNet()) == vioNets.end()) {
        // add history cost
        obj->getMazeIdx(objMIdx1, objMIdx2);
        if (viaHistoryMarkers.find(objMIdx1) == viaHistoryMarkers.end()) {
          gridGraph.addMarkerCostVia(objMIdx1.x(), objMIdx1.y(), objMIdx1.z());
          if (enableOutput) {
            cout <<"add marker cost via @(" <<objMIdx1.x() <<", " <<objMIdx1.y() <<", " <<objMIdx1.z() <<")" <<endl;
          }
          viaHistoryMarkers.insert(objMIdx1);

          vioNets.insert(obj->getNet());
        }
      }
    } else if (connFig->typeId() == drcPatchWire) {
      auto obj = static_cast<drPatchWire*>(connFig);
      obj->getOrigin(bp);
      // skip if unfixable obj
      if (!getRouteBox().contains(bp)) {
        continue;
      }
      // add history cost
      // gridGraph.getMazeIdx(objMIdx1, bp, lNum);
      frBox patchBBox;
      obj->getBBox(patchBBox);
      frPoint patchLL = patchBBox.lowerLeft();
      frPoint patchUR = patchBBox.upperRight();
      FlexMazeIdx startIdx, endIdx;
      gridGraph.getMazeIdx(startIdx, patchLL, lNum);
      gridGraph.getMazeIdx(endIdx, patchUR, lNum);
      for (auto xIdx = startIdx.x(); xIdx <= endIdx.x(); xIdx++) {
        for (auto yIdx = startIdx.y(); yIdx <= endIdx.y(); yIdx++) {
          gridGraph.addMarkerCostPlanar(xIdx, yIdx, startIdx.z());
          gridGraph.addMarkerCost(xIdx, yIdx, startIdx.z(), frDirEnum::U); // always block upper via in case stack via
          gridGraph.addMarkerCost(xIdx, yIdx, startIdx.z(), frDirEnum::D); // always block upper via in case stack via
          FlexMazeIdx objMIdx(xIdx, yIdx, startIdx.z());
          planarHistoryMarkers.insert(objMIdx);
        }
      }
    }
  }
}

bool FlexDRWorker::initMazeCost_marker_fixMode_3_addHistoryCost1(const frMarker &marker) {
  // bool enableOutput = false;
  // bool enableOutput = true;

  frBox mBox, bloatBox;
  FlexMazeIdx mIdx1, mIdx2;

  marker.getBBox(mBox);
  auto lNum   = marker.getLayerNum();
  auto topLNum = getDesign()->getTech()->getTopLayerNum();
  frCoord width;
  frMIdx zIdx;
  if (getDesign()->getTech()->getLayer(lNum)->getType() == frLayerTypeEnum::CUT) {
    width = getDesign()->getTech()->getLayer(lNum - 1)->getWidth();
    zIdx = gridGraph.getMazeZIdx(lNum - 1);
  } else {
    width = getDesign()->getTech()->getLayer(lNum)->getWidth();
    zIdx = gridGraph.getMazeZIdx(lNum);
  }
  mBox.bloat(width * workerMarkerBloatWidth, bloatBox);
  gridGraph.getIdxBox(mIdx1, mIdx2, bloatBox);

  frMIdx minZIdx = max(0, int(zIdx - workerMarkerBloatDepth / 2));
  frMIdx maxZIdx;
  if (getDesign()->getTech()->getLayer(topLNum)->getType() == frLayerTypeEnum::CUT) {
    maxZIdx = gridGraph.getMazeZIdx(topLNum- 1);
  } else {
    maxZIdx = gridGraph.getMazeZIdx(topLNum);
  }
  maxZIdx = min(int(maxZIdx), int(zIdx + workerMarkerBloatDepth / 2));

  for (int k = minZIdx; k <= maxZIdx; k++) {
    for (int i = mIdx1.x(); i <= mIdx2.x(); i++) {
      for (int j = mIdx1.y(); j <= mIdx2.y(); j++) {
        gridGraph.addMarkerCostPlanar(i, j, k);
        gridGraph.addMarkerCost(i, j, k, frDirEnum::U); // always block upper via in case stack via
      }
    }
  }
  return true;
}

// return fixable
bool FlexDRWorker::initMazeCost_marker_fixMode_3_addHistoryCost(const frMarker &marker) {
  bool enableOutput = false;
  //bool enableOutput = true;

  auto &workerRegionQuery = getWorkerRegionQuery();
  vector<rq_rptr_value_t<drConnFig> > results;
  frBox mBox, bloatBox;
  FlexMazeIdx mIdx1, mIdx2;

  marker.getBBox(mBox);
  auto lNum   = marker.getLayerNum();

  workerRegionQuery.query(mBox, lNum, results);
  frPoint bp, ep;
  frBox objBox;
  frCoord width;
  frSegStyle segStyle;
  FlexMazeIdx objMIdx1, objMIdx2;
  bool fixable = false;
  for (auto &[boostB, connFig]: results) {
    objBox.set(boostB.min_corner().x(), boostB.min_corner().y(), boostB.max_corner().x(), boostB.max_corner().y());
    if (connFig->typeId() == drcPathSeg) {
      auto obj = static_cast<drPathSeg*>(connFig);
      // skip if unfixable obj
      obj->getPoints(bp, ep);
      if (!(getRouteBox().contains(bp) && getRouteBox().contains(ep))) {
        continue;
      }
      fixable = true;
      // skip if curr is irrelavant spacing violation
      //if (marker.hasDir() && marker.isH() && objBox.top() != mBox.bottom() && objBox.bottom() != mBox.top()) {
      //  continue;
      //} else if (marker.hasDir() && !marker.isH() && objBox.right() != mBox.left() && objBox.left() != mBox.right()) {
      //  continue;
      //}
      // add history cost
      // get points to mark up, markup up to "width" grid points to the left and right of pathseg
      obj->getStyle(segStyle);
      width = segStyle.getWidth();
      mBox.bloat(width, bloatBox);
      gridGraph.getIdxBox(mIdx1, mIdx2, bloatBox);

      obj->getMazeIdx(objMIdx1, objMIdx2);
      bool isH = (objMIdx1.y() == objMIdx2.y());
      // temporarily bloat marker at most 4X width to find neighboring grid point
      // block at least two width grid points to ensure no matter where the startpoint is
      for (int i = 0; i < 5; i++) {
        if (i == 4) {
          cout <<"Warning: marker bloat 4x width but could not find two grids to add marker cost" <<endl;
          cout << "  marker -- src: ";
          for (auto src: marker.getSrcs()) {
            if (src) {
              switch (src->typeId()) {
                case frcNet:
                  cout << (static_cast<frNet*>(src))->getName() << " ";
                  break;
                case frcInstTerm: {
                  frInstTerm* instTerm = (static_cast<frInstTerm*>(src));
                  cout <<instTerm->getInst()->getName() <<"/" <<instTerm->getTerm()->getName() << " ";
                  break;
                }
                case frcTerm: {
                  frTerm* term = (static_cast<frTerm*>(src));
                  cout <<"PIN/" << term->getName() << " ";
                  break;
                }
                case frcInstBlockage: {
                  frInstBlockage* instBlockage = (static_cast<frInstBlockage*>(src));
                  cout <<instBlockage->getInst()->getName() <<"/OBS" << " ";
                  break;
                }
                case frcBlockage: {
                  cout << "PIN/OBS" << " ";
                  break;
                }
                default:
                  ;
              }
            }
            cout << "\n";
            // get violation bbox
            frBox bbox;
            marker.getBBox(bbox);
            double dbu = design->getTech()->getDBUPerUU();
            cout << "    bbox = ( " << bbox.left() / dbu << ", " << bbox.bottom() / dbu << " ) - ( "
                   << bbox.right() / dbu << ", " << bbox.top() / dbu << " ) on Layer ";
            if (getTech()->getLayer(marker.getLayerNum())->getType() == frLayerTypeEnum::CUT &&
                marker.getLayerNum() - 1 >= getTech()->getBottomLayerNum()) {
              cout << getTech()->getLayer(marker.getLayerNum() - 1)->getName() << "\n";
            } else {
              cout << getTech()->getLayer(marker.getLayerNum())->getName() << "\n";
            }
          }
        }
        if (isH && max(objMIdx1.x(), mIdx1.x()) >= min(objMIdx2.x(), mIdx2.x())) {
          bloatBox.bloat(width, bloatBox);
          //cout <<"i=" <<i <<" " <<width <<", " <<bloatBox <<endl;
        } else if ((!isH) && max(objMIdx1.y(), mIdx1.y()) >= min(objMIdx2.y(), mIdx2.y())) {
          bloatBox.bloat(width, bloatBox);
          //cout <<bloatBox <<endl;
        } else {
          break;
        }
        gridGraph.getIdxBox(mIdx1, mIdx2, bloatBox);
      }
      if (isH) {
        for (int i = max(objMIdx1.x(), mIdx1.x()); i <= min(objMIdx2.x(), mIdx2.x()); i++) {
          gridGraph.addMarkerCostPlanar(i, objMIdx1.y(), objMIdx1.z());
          if (enableOutput) {
            cout <<"add marker cost planar @(" <<i <<", " <<objMIdx1.y() <<", " <<objMIdx1.z() <<")" <<endl;
          }
          planarHistoryMarkers.insert(FlexMazeIdx(i, objMIdx1.y(),objMIdx1.z()));
        }
      } else {
        for (int i = max(objMIdx1.y(), mIdx1.y()); i <= min(objMIdx2.y(), mIdx2.y()); i++) {
          gridGraph.addMarkerCostPlanar(objMIdx1.x(), i, objMIdx1.z());
          if (enableOutput) {
            cout <<"add marker cost planar @(" <<objMIdx1.x() <<", " <<i <<", " <<objMIdx1.z() <<")" <<endl;
          }
          planarHistoryMarkers.insert(FlexMazeIdx(objMIdx1.x(), i, objMIdx1.z()));
        }
      }
    } else if (connFig->typeId() == drcVia) {
      auto obj = static_cast<drVia*>(connFig);
      obj->getOrigin(bp);
      // skip if unfixable obj
      if (!getRouteBox().contains(bp)) {
        continue;
      }
      fixable = true;
      // skip if curr is irrelavant spacing violation
      //if (marker.hasDir() && marker.isH() && objBox.top() != mBox.bottom() && objBox.bottom() != mBox.top()) {
      //  continue;
      //} else if (marker.hasDir() && !marker.isH() && objBox.right() != mBox.left() && objBox.left() != mBox.right()) {
      //  continue;
      //}
      // add history cost
      obj->getMazeIdx(objMIdx1, objMIdx2);
      gridGraph.addMarkerCostVia(objMIdx1.x(), objMIdx1.y(), objMIdx1.z());
      if (enableOutput) {
        cout <<"add marker cost via @(" <<objMIdx1.x() <<", " <<objMIdx1.y() <<", " <<objMIdx1.z() <<")" <<endl;
      }
      viaHistoryMarkers.insert(objMIdx1);
    } else if (connFig->typeId() == drcPatchWire) {
      auto obj = static_cast<drPatchWire*>(connFig);
      obj->getOrigin(bp);
      // skip if unfixable obj
      if (!getRouteBox().contains(bp)) {
        continue;
      }
      fixable = true;
      // skip if curr is irrelavant spacing violation
      //if (marker.hasDir() && marker.isH() && objBox.top() != mBox.bottom() && objBox.bottom() != mBox.top()) {
      //  continue;
      //} else if (marker.hasDir() && !marker.isH() && objBox.right() != mBox.left() && objBox.left() != mBox.right()) {
      //  continue;
      //}
      // add history cost
      gridGraph.getMazeIdx(objMIdx1, bp, lNum);
      //frBox offsetBox;
      //obj->getOffsetBox(offsetBox);
      //gridGraph.get
      gridGraph.addMarkerCostPlanar(objMIdx1.x(), objMIdx1.y(), objMIdx1.z());
      gridGraph.addMarkerCost(objMIdx1.x(), objMIdx1.y(), objMIdx1.z(), frDirEnum::U); // always block upper via in case stack via
      gridGraph.addMarkerCost(objMIdx1.x(), objMIdx1.y(), objMIdx1.z(), frDirEnum::D); // always block upper via in case stack via
      if (enableOutput) {
        cout <<"add marker cost patchwire @(" <<objMIdx1.x() <<", " <<objMIdx1.y() <<", " <<objMIdx1.z() <<")" <<endl;
      }
      planarHistoryMarkers.insert(objMIdx1);
    }
  }
  return fixable;
}

void FlexDRWorker::initMazeCost_marker_fixMode_3_ripupNets(const frMarker &marker) {
  bool enableOutput = false;

  auto &workerRegionQuery = getWorkerRegionQuery();
  vector<rq_rptr_value_t<drConnFig> > results;
  frBox mBox, bloatBox;
  FlexMazeIdx mIdx1, mIdx2;
  frPoint bp, ep;

  marker.getBBox(mBox);
  auto lNum   = marker.getLayerNum();

  // ripup all nets within bloatbox
  frCoord bloatDist = 0;
  // if (getDesign()->getTech()->getLayer(lNum)->getType() == frLayerTypeEnum::CUT) {
  //   if (getDesign()->getTech()->getTopLayerNum() >= lNum + 1 &&
  //       getDesign()->getTech()->getLayer(lNum + 1)->getType() == frLayerTypeEnum::ROUTING) {
  //     bloatDist = getDesign()->getTech()->getLayer(lNum + 1)->getWidth() * workerMarkerBloatWidth;
  //   } else if (getDesign()->getTech()->getBottomLayerNum() <= lNum - 1 &&
  //              getDesign()->getTech()->getLayer(lNum - 1)->getType() == frLayerTypeEnum::ROUTING) {
  //     bloatDist = getDesign()->getTech()->getLayer(lNum - 1)->getWidth() * workerMarkerBloatWidth;
  //   }
  // } else if (getDesign()->getTech()->getLayer(lNum)->getType() == frLayerTypeEnum::ROUTING) {
  //   bloatDist = getDesign()->getTech()->getLayer(lNum)->getWidth() * workerMarkerBloatWidth;
  // }
  mBox.bloat(bloatDist, bloatBox);
  if (enableOutput) {
    double dbu = getDesign()->getTopBlock()->getDBUPerUU();
    cout <<"marker @(" <<mBox.left()  / dbu <<", " <<mBox.bottom() / dbu <<") ("
                       <<mBox.right() / dbu <<", " <<mBox.top()    / dbu <<") "
         <<getDesign()->getTech()->getLayer(lNum)->getName() <<" " <<bloatDist
         <<endl;
  }

  // auto lNumMin = max(getDesign()->getTech()->getBottomLayerNum(), lNum - (int)workerMarkerBloatDepth);
  // auto lNumMax = min(getDesign()->getTech()->getTopLayerNum(),    lNum + (int)workerMarkerBloatDepth);
  // for (auto currLNum = lNumMin; currLNum <= lNumMax; currLNum++) {
  auto currLNum = lNum;
    results.clear();
    workerRegionQuery.query(bloatBox, currLNum, results);
    frBox objBox;
    for (auto &[boostB, connFig]: results) {
      objBox.set(boostB.min_corner().x(), boostB.min_corner().y(), boostB.max_corner().x(), boostB.max_corner().y());
      bool isEnter = false;
      if (getFixMode() == 3) {
        isEnter = true;
      //} else {
      //  if (!marker.hasDir()) { // non spc viol
      //    isEnter = true;
      //  } else {
      //    if (getFixMode() == 4 && (objBox.top() == mBox.bottom() || objBox.right() == mBox.left())) {
      //      isEnter = true;
      //    } else if (getFixMode() == 5 && (objBox.bottom() == mBox.top() || objBox.left() == mBox.right())) {
      //      isEnter = true;
      //    }
      //  }
      }
      if (!isEnter) {
        continue;
      }
      // for pathseg-related marker, bloat marker by half width and add marker cost planar
      if (connFig->typeId() == drcPathSeg) {
        //cout <<"@@pathseg" <<endl;
        auto obj = static_cast<drPathSeg*>(connFig);
        obj->getPoints(bp, ep);
        //bool isPsH = (bp.y() == ep.y());
        //bool isLayerH = (getDesign()->getTech()->getLayer(currLNum)->getDir() == frPrefRoutingDirEnum::frcHorzPrefRoutingDir);
        //if ((!marker.hasDir()) &&
        //    ((getFixMode() == 4 && (isPsH != isLayerH)) ||
        //     (getFixMode() == 5 && (isPsH == isLayerH)))) {
        //  continue;
        //}
        // update marker dist
        auto dx = max(max(objBox.left(),   mBox.left())   - min(objBox.right(), mBox.right()), 0);
        auto dy = max(max(objBox.bottom(), mBox.bottom()) - min(objBox.top(),   mBox.top()),   0);
        auto dz = abs(bloatDist * (lNum - currLNum));
        connFig->getNet()->updateMarkerDist(dx * dx + dy * dy + dz * dz);
        connFig->getNet()->setRipup();
        if (enableOutput) {
          cout <<"ripup pathseg from " <<connFig->getNet()->getFrNet()->getName() <<endl;
        }
      // for via-related marker, add marker cost via
      } else if (connFig->typeId() == drcVia) {
        //cout <<"@@via" <<endl;
        //if ((!marker.hasDir()) && getFixMode() == 4) {
        //  continue;
        //}
        //if (getDesign()->getTech()->getLayer(lNum)->getType() == frLayerTypeEnum::ROUTING &&
        //    marker.getConstraint()->typeId() == frConstraintTypeEnum::frcShortConstraint) {
        //  continue;
        //}
        // update marker dist
        auto dx = max(max(objBox.left(),   mBox.left())   - min(objBox.right(), mBox.right()), 0);
        auto dy = max(max(objBox.bottom(), mBox.bottom()) - min(objBox.top(),   mBox.top()),   0);
        auto dz = abs(bloatDist * (lNum - currLNum));
        connFig->getNet()->updateMarkerDist(dx * dx + dy * dy + dz * dz);

        //auto obj = static_cast<drVia*>(connFig);
        //obj->getMazeIdx(mIdx1, mIdx2);
        connFig->getNet()->setRipup();
        if (enableOutput) {
          cout <<"ripup via from " <<connFig->getNet()->getFrNet()->getName() <<endl;
        }
      } else if (connFig->typeId() == drcPatchWire) {
        // TODO: could add marker // for now we think the other part in the violation would not be patchWire
        //if ((!marker.hasDir()) && getFixMode() == 5) {
        //  continue;
        //}
        // update marker dist
        auto dx = max(max(objBox.left(),   mBox.left())   - min(objBox.right(), mBox.right()), 0);
        auto dy = max(max(objBox.bottom(), mBox.bottom()) - min(objBox.top(),   mBox.top()),   0);
        auto dz = abs(bloatDist * (lNum - currLNum));
        connFig->getNet()->updateMarkerDist(dx * dx + dy * dy + dz * dz);

        //auto obj = static_cast<drPatchWire*>(connFig);
        //obj->getMazeIdx(mIdx1, mIdx2);
        connFig->getNet()->setRipup();
        if (enableOutput) {
          cout <<"ripup pwire from " <<connFig->getNet()->getFrNet()->getName() <<endl;
        }
      } else {
        cout <<"Error: unsupported dr type" <<endl;
      }
    }
  // }
}

// TODO: modify behavior for bloat width != 0
void FlexDRWorker::initMazeCost_marker_route_queue(const frMarker &marker) {
  if (workerMarkerBloatWidth) {
    initMazeCost_marker_route_queue_addHistoryCost(marker);
  } else {
    initMazeCost_marker_route_queue_addHistoryCost(marker);
  }
}

void FlexDRWorker::initMazeCost_marker_fixMode_3(const frMarker &marker) {
  bool fixable = false;
  if (workerMarkerBloatWidth) {
    fixable = initMazeCost_marker_fixMode_3_addHistoryCost1(marker);
  } else {
    fixable = initMazeCost_marker_fixMode_3_addHistoryCost(marker);
  }
  // skip non-fixable markers
  if (!fixable) {
    return;
  }
  initMazeCost_marker_fixMode_3_ripupNets(marker);
}

void FlexDRWorker::initMazeCost_marker() {
  //bool enableOutput = true;
  //bool enableOutput = false;
  // decay all existing mi
  // old
  for (auto it = planarHistoryMarkers.begin(); it != planarHistoryMarkers.end();) {
    auto currIt = it;
    auto &mi = *currIt;
    ++it;
    if (gridGraph.decayMarkerCostPlanar(mi.x(), mi.y(), mi.z(), MARKERDECAY)) {
      planarHistoryMarkers.erase(currIt);
    }
  }
  for (auto it = viaHistoryMarkers.begin(); it != viaHistoryMarkers.end();) {
    auto currIt = it;
    auto &mi = *currIt;
    ++it;
    if (gridGraph.decayMarkerCostVia(mi.x(), mi.y(), mi.z(), MARKERDECAY)) {
      viaHistoryMarkers.erase(currIt);
    }
  }
  // new
  //for (int i = 0; i < 3; i++) {
  //  frDirEnum dir = frDirEnum::UNKNOWN;
  //  switch(i) {
  //    case 0: dir = frDirEnum::E; break;
  //    case 1: dir = frDirEnum::N; break;
  //    case 2: dir = frDirEnum::U; break;
  //    default: ;
  //  }
  //  for (auto it = historyMarkers[i].begin(); it != historyMarkers[i].end();) {
  //    auto currIt = it;
  //    auto &mi = *currIt;
  //    ++it;
  //    if (gridGraph.decayMarkerCost(mi.x(), mi.y(), mi.z(), dir, MARKERDECAY)) {
  //      historyMarkers[i].erase(currIt);
  //    }
  //  }
  //}
  // add new marker mi
  for (auto &marker: markers) {
    switch(getFixMode()) {
      case 0:
        initMazeCost_marker_fixMode_0(marker);
        //initMazeCost_marker_fixMode_3(marker, false);
        break;
      case 1:
        initMazeCost_marker_fixMode_1(marker, true);
        break;
      case 2:
        initMazeCost_marker_fixMode_1(marker, false);
        break;
      case 3:
      case 4:
      case 5:
        //initMazeCost_marker_fixMode_3(marker, true);
        initMazeCost_marker_fixMode_3(marker);
        break;
      default:
        ;
    }
  }
}
