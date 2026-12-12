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

namespace {

boost::multiprecision::int128_t pinBoxArea(drNet* net) {
  frBox box;
  net->getPinBox(box);
  using boost::multiprecision::int128_t;
  const auto width = int128_t(box.right()) - box.left();
  const auto height = int128_t(box.top()) - box.bottom();
  return width * height;
}

bool byPinDensity(drNet* a, drNet* b) {
  if (a->getNumPinsIn() != b->getNumPinsIn()) {
    return a->getNumPinsIn() < b->getNumPinsIn();
  }
  const auto areaA = pinBoxArea(a);
  const auto areaB = pinBoxArea(b);
  return areaA == areaB ? a->getId() < b->getId() : areaA < areaB;
}

bool byMarkerDistance(drNet* a, drNet* b) {
  if (a->getMarkerDist() == b->getMarkerDist()) {
    return a->getId() < b->getId();
  }
  return a->getMarkerDist() < b->getMarkerDist();
}

bool byMarkerDistanceThenDensity(drNet* a, drNet* b) {
  if (a->getMarkerDist() == b->getMarkerDist()) {
    return byPinDensity(a, b);
  }
  return a->getMarkerDist() < b->getMarkerDist();
}

} // namespace

bool FlexDRWorker::mazeIterInit_sortRerouteNets(int mazeIter, vector<drNet*>& rerouteNets) {
  if (mazeIter == 0) {
    switch (getFixMode()) {
      case 0:
      case 9:
        sort(rerouteNets.begin(), rerouteNets.end(), byPinDensity);
        break;
      case 1:
      case 2:
        sort(rerouteNets.begin(), rerouteNets.end(), byMarkerDistance);
        break;
      case 3:
      case 4:
      case 5:
        sort(rerouteNets.begin(), rerouteNets.end(), byMarkerDistanceThenDensity);
        break;
    }
    const auto& settings = getDR()->getConfig().settings;
    if (settings.seed != -1 && rerouteNets.size() >= 2) {
      uniform_int_distribution<int> distribution(0, rerouteNets.size() - 1);
      default_random_engine generator(settings.seed);
      const int numSwap = static_cast<int>(rerouteNets.size() * settings.orderK);
      for (int i = 0; i < numSwap; i++) {
        int idx = distribution(generator);
        swap(rerouteNets[idx], rerouteNets[(idx + 1) % rerouteNets.size()]);
      }
    }

  } else if (getFixMode() == 0) {
    next_permutation(rerouteNets.begin(), rerouteNets.end(), byPinDensity);
  }
  return true;
}

bool FlexDRWorker::mazeIterInit_searchRepair(int mazeIter, vector<drNet*> &rerouteNets) {
  auto &workerRegionQuery = getWorkerRegionQuery();
  int cnt = 0;
  if (mazeIter == 0) {
    if (getRipupMode() == 0) {
      for (auto &net: nets) {
        if (net->isRipup()) {
          rerouteNets.push_back(net.get());
        }
      }
    } else if (getRipupMode() == 1) {
      for (auto &net: nets) {
        rerouteNets.push_back(net.get());
      }
    } else if (getRipupMode() == 2) {
      for (auto &net: nets) {
        rerouteNets.push_back(net.get());
      }
    }
  } else {
    if (getFixMode() == 1 || getFixMode() == 2 || getFixMode() == 3 || getFixMode() == 4 || getFixMode() == 5) {
      rerouteNets.clear();
      for (auto &net: nets) {
        if (net->isRipup()) {
          rerouteNets.push_back(net.get());
        }
      }
    }
  }
  // change the drNet magical sorting bit here
  // to do
  //sort(rerouteNets.begin(), rerouteNets.end(),
  //     [](drNet* const &a, drNet* const &b) {return *a < *b;});
  auto sol = mazeIterInit_sortRerouteNets(mazeIter, rerouteNets);
  if (sol) {
    for (auto &net: rerouteNets) {
      net->setModified(true);
      if (net->getFrNet()) {
        net->getFrNet()->setModified(true);
      }
      net->setNumMarkers(0);
      for (auto &uConnFig: net->getRouteConnFigs()) {
        subPathCost(uConnFig.get());
        workerRegionQuery.remove(uConnFig.get()); // worker region query
        cnt++;
      }
      // add via access cost when net is not routed
      if (RESERVE_VIA_ACCESS) {
        initMazeCost_via_helper(net, true);
      }
      net->clear();
    }
  }
  //cout <<"sr sub " <<cnt <<" connfig costs" <<endl;
  return sol;
}

void FlexDRWorker::mazeIterInit_drcCost() {
  switch(getFixMode()) {
    case 0:
      break;
    case 1:
    case 2:
      workerDRCCost *= 2;
      break;
    default:
      ;
  }
}

void FlexDRWorker::mazeIterInit_resetRipup() {
  if (getFixMode() == 1 || getFixMode() == 2 || getFixMode() == 3 || getFixMode() == 4 || getFixMode() == 5) {
    for (auto &net: nets) {
      net->resetRipup();
      net->resetMarkerDist();
    }
  }
}

bool FlexDRWorker::mazeIterInit(int mazeIter, vector<drNet*> &rerouteNets) {
  mazeIterInit_resetRipup(); // reset net ripup
  initMazeCost_marker(); // add marker cost, set net ripup
  mazeIterInit_drcCost();
  return mazeIterInit_searchRepair(mazeIter, rerouteNets); //add to rerouteNets
}

void FlexDRWorker::route_2_init_getNets_sort(vector<drNet*>& rerouteNets) {
  if (getRipupMode() == 1) {
    sort(rerouteNets.begin(), rerouteNets.end(), byPinDensity);
  } else {
    sort(rerouteNets.begin(), rerouteNets.end(), byMarkerDistance);
  }
}

void FlexDRWorker::route_2_init_getNets(vector<drNet*> &tmpNets) {
  initMazeCost_marker();
  for (auto &net: nets) {
    if (getRipupMode() == 1 || net->isRipup()) {
      tmpNets.push_back(net.get());
    }
  }
  route_2_init_getNets_sort(tmpNets);
}

void FlexDRWorker::route_2_ripupNet(drNet* net) {
  auto &workerRegionQuery = getWorkerRegionQuery();
  for (auto &uConnFig: net->getRouteConnFigs()) {
    subPathCost(uConnFig.get()); // sub quick drc cost
    workerRegionQuery.remove(uConnFig.get()); // sub worker region query
  }
  // add via access cost when net is not routed
  if (RESERVE_VIA_ACCESS) {
    initMazeCost_via_helper(net, true);
  }
  net->clear(); // delete connfigs
}

void FlexDRWorker::route_2_pushNet(deque<drNet*> &rerouteNets, drNet* net, bool ripUp, bool isPushFront) {
  if (net->isInQueue() || net->getNumReroutes() >= getMazeEndIter()) {
    return;
  }
  if (isPushFront) {
    rerouteNets.push_front(net);
  } else {
    rerouteNets.push_back(net);
  }
  if (ripUp) {
    route_2_ripupNet(net);
  }
  net->setInQueue();
}

drNet* FlexDRWorker::route_2_popNet(deque<drNet*> &rerouteNets) {
  auto net = rerouteNets.front();
  rerouteNets.pop_front();
  if (net->isRouted()) {
    route_2_ripupNet(net);
  }
  net->resetInQueue();
  if (net->getNumReroutes() < getMazeEndIter()) {
    net->addNumReroutes();
    net->setRouted();
  } else {
    net = nullptr;
  }
  return net;
}

void FlexDRWorker::route_2_init(deque<drNet*> &rerouteNets) {
  vector<drNet*> tmpNets;
  route_2_init_getNets(tmpNets);
  for (auto &net: tmpNets) {
    route_2_pushNet(rerouteNets, net, true);
  }
}

void FlexDRWorker::mazeNetInit(drNet* net) {
  gridGraph.resetStatus();
  // sub term / instterm cost when net is about to route
  initMazeCost_terms(net->getFrNetTerms(), false, true);
  // sub via access cost when net is about to route
  // route_queue does not need to reserve
  if (getFixMode() < 9 && RESERVE_VIA_ACCESS) {
    initMazeCost_via_helper(net, false);
  }
  if (isFollowGuide()) {
    initMazeCost_guide_helper(net, true);
  }
  // add minimum cut cost from objs in ext ring when the net is about to route
  initMazeCost_minCut_helper(net, true);
  initMazeCost_ap_helper(net, false);
  initMazeCost_boundary_helper(net, false);
}

void FlexDRWorker::mazeNetEnd(drNet* net) {
  // add term / instterm cost back when net is about to end
  initMazeCost_terms(net->getFrNetTerms(), true, true);
  if (isFollowGuide()) {
    initMazeCost_guide_helper(net, false);
  }
  // sub minimum cut cost from vias in ext ring when the net is about to end
  initMazeCost_minCut_helper(net, false);
  initMazeCost_ap_helper(net, true);
  initMazeCost_boundary_helper(net, true);
}

void FlexDRWorker::route_drc() {
  //DRCWorker drcWorker(getDesign(), fixedObjs);
  //drcWorker.addDRNets(nets);
  using namespace std::chrono;
  //high_resolution_clock::time_point t0 = high_resolution_clock::now();
  //drcWorker.init();
  //high_resolution_clock::time_point t1 = high_resolution_clock::now();
  //drcWorker.setup();
  //high_resolution_clock::time_point t2 = high_resolution_clock::now();
  //// drcWorker.main();
  //drcWorker.check();
  ////setMarkers(drcWorker.getViolations());
  //high_resolution_clock::time_point t3 = high_resolution_clock::now();
  ////drcWorker.report();
  //
  //duration<double> time_span0 = duration_cast<duration<double>>(t1 - t0);

  //duration<double> time_span1 = duration_cast<duration<double>>(t2 - t1);

  //duration<double> time_span2 = duration_cast<duration<double>>(t3 - t2);
  //if (getDR()->getConfig().settings.verbose > 1) {
  //  stringstream ss;
  //  ss   <<"DRC  (INIT/SETUP/MAIN) " <<time_span0.count() <<" "
  //                                  <<time_span1.count() <<" "
  //                                  <<time_span2.count() <<" "
  //                                  <<endl;
  //  //ss <<"#viol = " <<markers.size() <<endl;
  //  ss <<"#viol(DRC) = " <<drcWorker.getViolations().size() <<endl;
  //  cout <<ss.str() <<flush;
  //}

  // new gcWorker
  FlexGCWorker gcWorker(getDesign(), this);
  gcWorker.setExtBox(getExtBox());
  gcWorker.setDrcBox(getDrcBox());
  gcWorker.setEnableSurgicalFix(true);
  high_resolution_clock::time_point t0x = high_resolution_clock::now();
  gcWorker.init();
  high_resolution_clock::time_point t1x = high_resolution_clock::now();
  gcWorker.main();
  high_resolution_clock::time_point t2x = high_resolution_clock::now();

  // write back GC patches
  for (auto &pwire: gcWorker.getPWires()) {
    auto net = pwire->getNet();
    if (!net) {
      cout << "Error: pwire with no net\n";
      exit(1);
    }
    auto tmpPWire = make_unique<drPatchWire>();
    tmpPWire->setLayerNum(pwire->getLayerNum());
    frPoint origin;
    pwire->getOrigin(origin);
    tmpPWire->setOrigin(origin);
    frBox box;
    pwire->getOffsetBox(box);
    tmpPWire->setOffsetBox(box);
    tmpPWire->addToNet(net);

    unique_ptr<drConnFig> tmp(std::move(tmpPWire));
    auto &workerRegionQuery = getWorkerRegionQuery();
    workerRegionQuery.add(tmp.get());
    net->addRoute(tmp);
  }

  // drcWorker.main();
  gcWorker.end();
  setMarkers(gcWorker.getMarkers());
  high_resolution_clock::time_point t3x = high_resolution_clock::now();
  //drcWorker.report();

  duration<double> time_span0x = duration_cast<duration<double>>(t1x - t0x);

  duration<double> time_span1x = duration_cast<duration<double>>(t2x - t1x);

  duration<double> time_span2x = duration_cast<duration<double>>(t3x - t2x);
  if (getDR()->getConfig().settings.verbose > 1) {
    stringstream ss;
    ss   <<"GC  (INIT/MAIN/END) "   <<time_span0x.count() <<" "
                                    <<time_span1x.count() <<" "
                                    <<time_span2x.count() <<" "
                                    <<endl;
    ss <<"#viol = " <<markers.size() <<endl;
    cout <<ss.str() <<flush;
  }
}

void FlexDRWorker::route_postRouteViaSwap() {
  auto &workerRegionQuery = getWorkerRegionQuery();
  set<FlexMazeIdx> modifiedViaIdx;
  frBox box;
  vector<drConnFig*> results;
  frPoint bp;
  FlexMazeIdx bi, ei;
  bool flag = false;
  for (auto &marker: getMarkers()) {
    results.clear();
    marker.getBBox(box);
    auto lNum = marker.getLayerNum();
    workerRegionQuery.query(box, lNum, results);
    for (auto &connFig: results) {
      if (connFig->typeId() == drcVia) {
        auto obj = static_cast<drVia*>(connFig);
        obj->getMazeIdx(bi, ei);
        obj->getOrigin(bp);
        bool condition1 = isInitDR() ? (bp.x() < getRouteBox().right()) : (bp.x() <= getRouteBox().right());
        bool condition2 = isInitDR() ? (bp.y() < getRouteBox().top())   : (bp.y() <= getRouteBox().top());
        // only swap vias when the net is marked modified
        if (bp.x() >= getRouteBox().left() && bp.y() >= getRouteBox().bottom() && condition1 && condition2 &&
            obj->getNet()->isModified()) {
          auto it = apSVia.find(bi);
          if (modifiedViaIdx.find(bi) == modifiedViaIdx.end() && it != apSVia.end()) {
            auto ap = it->second;
            if (ap->nextAccessViaDef()) {
              auto newViaDef = ap->getAccessViaDef();
              workerRegionQuery.remove(obj);
              obj->setViaDef(newViaDef);
              workerRegionQuery.add(obj);
              modifiedViaIdx.insert(bi);
              flag = true;
            }
          }
        }
      }
    }
  }
  if (flag) {
    route_drc();
  }
}

void FlexDRWorker::route_postRouteViaSwap_PA() {
  auto &workerRegionQuery = getWorkerRegionQuery();
  frBox box;
  vector<drConnFig*> results;
  frPoint bp;
  FlexMazeIdx bi, ei;

  vector<pair<drVia*, drAccessPattern*> > vioAPs;

  for (auto &marker: gcWorker->getMarkers()) {
    // bool hasAPVia = false;
    bool hasOBS = false;
    auto con = marker->getConstraint();
    // only handle EOL
    if (con->typeId() != frConstraintTypeEnum::frcSpacingEndOfLineConstraint) {
      continue;
    }
    // check OBS
    for (auto src: marker->getSrcs()) {
      if (src) {
        if (src->typeId() == frcInstBlockage || src->typeId() == frcBlockage) {
          hasOBS = true;
          break;
        }
      }
    }
    if (!hasOBS) {
      continue;
    }
    // check APVia
    results.clear();
    marker->getBBox(box);
    auto lNum = marker->getLayerNum();
    workerRegionQuery.query(box, lNum, results);
    for (auto &connFig: results) {
      if (connFig->typeId() == drcVia) {
        auto obj = static_cast<drVia*>(connFig);
        obj->getMazeIdx(bi, ei);
        obj->getOrigin(bp);
        bool condition1 = isInitDR() ? (bp.x() < getRouteBox().right()) : (bp.x() <= getRouteBox().right());
        bool condition2 = isInitDR() ? (bp.y() < getRouteBox().top())   : (bp.y() <= getRouteBox().top());
        // only swap vias when the net is marked modified
        if (bp.x() >= getRouteBox().left() && bp.y() >= getRouteBox().bottom() && condition1 && condition2 &&
            obj->getNet()->isModified()) {
          auto it = apSVia.find(bi);
          if (it != apSVia.end()) {
            auto ap = it->second;
            vioAPs.push_back(make_pair(obj, ap));
            break;
          }
        }
      }
    }
  }

  // iterate violation ap and try
  for (auto &[via, ap]: vioAPs) {
    // cout << "@@@ here\n";
    int bestNumVios = INT_MAX;
    auto origAccessViaDef = ap->getAccessViaDef();
    auto bestAccessViaDef = ap->getAccessViaDef();
    auto cutLayerNum = bestAccessViaDef->getCutLayerNum();
    gcWorker->setTargetNet(via->getNet()->getFrNet());
    gcWorker->setEnableSurgicalFix(false);
    gcWorker->main();
    bestNumVios = gcWorker->getMarkers().size();

    via->getOrigin(bp);
    // cout << "@@@ attemping via at (" << bp.x() / 2000.0 << ", " << bp.y() / 2000.0 << ")\n";
    // for (int i = 0; i < ap->getNumAccessViaDef(); i++) {
    //   if (ap->nextAccessViaDef()) {
    //     auto newViaDef = ap->getAccessViaDef();
    //     workerRegionQuery.remove(via);
    //     via->setViaDef(newViaDef);
    //     workerRegionQuery.add(via);
    //     gcWorker->updateDRNet(via->getNet());
    //     gcWorker->main();
    //     if ((int)gcWorker->getMarkers().size() < bestNumVios) {
    //       bestNumVios = gcWorker->getMarkers().size();
    //       bestAccessViaDef = newViaDef;
    //     }
    //     // cout << "@@@   trying " << newViaDef->getName() << "\n";
    //   }
    // }

    for (auto newViaDef: getDesign()->getTech()->getLayer(cutLayerNum)->getViaDefs()) {
      if (newViaDef->getNumCut() != 1) {
        continue;
      }
      if (newViaDef == origAccessViaDef){
        continue;
      }
      workerRegionQuery.remove(via);
      via->setViaDef(newViaDef);
      workerRegionQuery.add(via);
      gcWorker->updateDRNet(via->getNet());
      gcWorker->main();
      if ((int)gcWorker->getMarkers().size() < bestNumVios) {
        bestNumVios = gcWorker->getMarkers().size();
        bestAccessViaDef = newViaDef;
      }
    }

    // set to best one
    workerRegionQuery.remove(via);
    via->setViaDef(bestAccessViaDef);
    workerRegionQuery.add(via);
    gcWorker->updateDRNet(via->getNet());

    // if (origAccessViaDef != bestAccessViaDef) {
    //   cout << "@@@ route_postRouteViaSwap_PA find better via for PA\n";
    // }
  }
}

bool FlexDRWorker::route_2_x2_addHistoryCost(const frMarker &marker) {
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
      ;
    }
  }
  return fixable;
}

void FlexDRWorker::route_2_x2_ripupNets(const frMarker &marker, drNet* net) {
  bool enableOutput = false;

  auto &workerRegionQuery = getWorkerRegionQuery();
  vector<rq_rptr_value_t<drConnFig> > results;
  frBox mBox, bloatBox;
  FlexMazeIdx mIdx1, mIdx2;

  marker.getBBox(mBox);
  auto lNum   = marker.getLayerNum();

  // ripup all nets within bloatbox
  frCoord bloatDist = 0;
  if (getDesign()->getTech()->getLayer(lNum)->getType() == frLayerTypeEnum::CUT) {
    if (getDesign()->getTech()->getTopLayerNum() >= lNum + 1 &&
        getDesign()->getTech()->getLayer(lNum + 1)->getType() == frLayerTypeEnum::ROUTING) {
      bloatDist = getDesign()->getTech()->getLayer(lNum + 1)->getWidth() * workerMarkerBloatWidth;
    } else if (getDesign()->getTech()->getBottomLayerNum() <= lNum - 1 &&
               getDesign()->getTech()->getLayer(lNum - 1)->getType() == frLayerTypeEnum::ROUTING) {
      bloatDist = getDesign()->getTech()->getLayer(lNum - 1)->getWidth() * workerMarkerBloatWidth;
    }
  } else if (getDesign()->getTech()->getLayer(lNum)->getType() == frLayerTypeEnum::ROUTING) {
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

  workerRegionQuery.query(bloatBox, lNum, results);
  frBox objBox;
  for (auto &[boostB, connFig]: results) {
    objBox.set(boostB.min_corner().x(), boostB.min_corner().y(), boostB.max_corner().x(), boostB.max_corner().y());
    // for pathseg-related marker, bloat marker by half width and add marker cost planar
    if (connFig->typeId() == drcPathSeg) {
      //cout <<"@@pathseg" <<endl;
      // update marker dist
      auto dx = max(max(objBox.left(),   mBox.left())   - min(objBox.right(), mBox.right()), 0);
      auto dy = max(max(objBox.bottom(), mBox.bottom()) - min(objBox.top(),   mBox.top()),   0);
      connFig->getNet()->updateMarkerDist(dx * dx + dy * dy);

      if (connFig->getNet() != net) {
        connFig->getNet()->setRipup();
        if (enableOutput) {
          cout <<"ripup pathseg from " <<connFig->getNet()->getFrNet()->getName() <<endl;
        }
      }
    // for via-related marker, add marker cost via
    } else if (connFig->typeId() == drcVia) {
      //cout <<"@@via" <<endl;
      // update marker dist
      auto dx = max(max(objBox.left(),   mBox.left())   - min(objBox.right(), mBox.right()), 0);
      auto dy = max(max(objBox.bottom(), mBox.bottom()) - min(objBox.top(),   mBox.top()),   0);
      connFig->getNet()->updateMarkerDist(dx * dx + dy * dy);

      auto obj = static_cast<drVia*>(connFig);
      obj->getMazeIdx(mIdx1, mIdx2);
      if (connFig->getNet() != net) {
        connFig->getNet()->setRipup();
        if (enableOutput) {
          cout <<"ripup via from " <<connFig->getNet()->getFrNet()->getName() <<endl;
        }
      }
    } else if (connFig->typeId() == drcPatchWire) {
      // TODO: could add marker // for now we think the other part in the violation would not be patchWire
    } else {
      cout <<"Error: unsupporterd dr type" <<endl;
    }
  }
}

void FlexDRWorker::route_queue() {
  bool enableOutput = false;
  deque<RerouteEntry> rerouteQueue;

  if (skipRouting) {
    return;
  }

  FlexGCWorker gcWorker(getDesign(), this);
  gcWorker.setExtBox(getExtBox());
  gcWorker.setDrcBox(getDrcBox());
  gcWorker.init();
  gcWorker.setEnableSurgicalFix(true);
  // Queue operations borrow this checker only for the duration of this call.
  struct RestoreGCWorker {
    FlexDRWorker& worker;
    FlexGCWorker* previous;
    ~RestoreGCWorker() { worker.setGCWorker(previous); }
  } restore{*this, getGCWorker()};
  setGCWorker(&gcWorker);

  route_queue_resetRipup();
  route_queue_addMarkerCost();
  route_queue_init_queue(rerouteQueue);

  if (enableOutput) {
    cout << "init. #nets in rerouteQueue = " << rerouteQueue.size() << "\n";
  }

  route_queue_main(rerouteQueue);

  // Run the geometry checker across the whole worker before saving routes.
  gcWorker.resetTargetNet();
  gcWorker.setEnableSurgicalFix(true);
  gcWorker.main();

  // write back GC patches
  for (auto &pwire: gcWorker.getPWires()) {
    auto net = pwire->getNet();
    if (!net) {
      cout << "Error: pwire with no net\n";
      exit(1);
    }
    auto tmpPWire = make_unique<drPatchWire>();
    tmpPWire->setLayerNum(pwire->getLayerNum());
    frPoint origin;
    pwire->getOrigin(origin);
    tmpPWire->setOrigin(origin);
    frBox box;
    pwire->getOffsetBox(box);
    tmpPWire->setOffsetBox(box);
    tmpPWire->addToNet(net);

    unique_ptr<drConnFig> tmp(std::move(tmpPWire));
    auto &workerRegionQuery = getWorkerRegionQuery();
    workerRegionQuery.add(tmp.get());
    net->addRoute(tmp);
  }

  // post route via swap (currently only for PA-related violation)
  if (getDRIter() >= 20) {
    route_postRouteViaSwap_PA();
  }

  gcWorker.resetTargetNet();
  gcWorker.setEnableSurgicalFix(false);
  gcWorker.main();

  gcWorker.end();

  setMarkers(gcWorker.getMarkers());

  for (auto &net: nets) {
    net->setBestRouteConnFigs();
  }
  setBestMarkers();
}

void FlexDRWorker::route_queue_main(deque<RerouteEntry> &rerouteQueue) {
  auto &workerRegionQuery = getWorkerRegionQuery();
  while (!rerouteQueue.empty()) {
    const auto [obj, action, numReroute] = rerouteQueue.front();
    rerouteQueue.pop_front();
    bool didRoute = false;
    bool didCheck = false;

    if (obj->typeId() == drcNet && action == QueueAction::route) {
      auto net = static_cast<drNet*>(obj);
      if (numReroute != net->getNumReroutes()) {
        continue;
      }
      net->setModified(true);
      if (net->getFrNet()) {
        net->getFrNet()->setModified(true);
      }
      net->setNumMarkers(0);
      for (auto &uConnFig: net->getRouteConnFigs()) {
        subPathCost(uConnFig.get());
        workerRegionQuery.remove(uConnFig.get());
      }
      // Rip-up modes 1 and 2 reserve via access until the first reroute.
      if (RESERVE_VIA_ACCESS && net->getNumReroutes() == 0 && (getRipupMode() == 1 || getRipupMode() == 2)) {
        initMazeCost_via_helper(net, false);
      }
      net->clear();

      mazeNetInit(net);
      bool isRouted = routeNet(net);
      if (isRouted == false) {
        frBox routeBox = getRouteBox();
        // TODO: output maze area
        cout << "Fatal error: Maze Route cannot find path (" << net->getFrNet()->getName() << ") in "
             << "(" << routeBox.left() / 2000.0 << ", " << routeBox.bottom() / 2000.0
             << ") - (" << routeBox.right() / 2000.0 << ", " << routeBox.top() / 2000.0
             << "). Connectivity Changed.\n";
        if (getDR()->getConfig().mazeOutputFile.empty()) {
          if (getDR()->getConfig().settings.verbose > 0) {
            cout <<"Waring: no output maze log specified, skipped writing maze log" <<endl;
          }
        } else {
          gridGraph.print(getDR()->getConfig().mazeOutputFile);
        }
        exit(1);
      }
      mazeNetEnd(net);
      net->addNumReroutes();
      didRoute = true;

      if (gcWorker->setTargetNet(net->getFrNet())) {
        gcWorker->updateDRNet(net);
        gcWorker->setEnableSurgicalFix(true);
        gcWorker->main();

        // write back GC patches
        for (auto &pwire: gcWorker->getPWires()) {
          auto net = pwire->getNet();
          auto tmpPWire = make_unique<drPatchWire>();
          tmpPWire->setLayerNum(pwire->getLayerNum());
          frPoint origin;
          pwire->getOrigin(origin);
          tmpPWire->setOrigin(origin);
          frBox box;
          pwire->getOffsetBox(box);
          tmpPWire->setOffsetBox(box);
          tmpPWire->addToNet(net);

          unique_ptr<drConnFig> tmp(std::move(tmpPWire));
          auto &workerRegionQuery = getWorkerRegionQuery();
          workerRegionQuery.add(tmp.get());
          net->addRoute(tmp);
        }

        didCheck = true;
      } else {
        cout << "Error: fail to setTargetNet\n";
      }
    } else {
      gcWorker->setEnableSurgicalFix(false);
      if (obj->typeId() == frcNet) {
        auto net = static_cast<frNet*>(obj);
        if (gcWorker->setTargetNet(net)) {
          gcWorker->main();
          didCheck = true;
        }
      } else {
        if (gcWorker->setTargetNet(obj)) {
          gcWorker->main();
          didCheck = true;
        }
      }
    }

    if (didCheck) {
      route_queue_update_queue(gcWorker->getMarkers(), rerouteQueue);
    }
    if (didRoute) {
      route_queue_markerCostDecay();
    }
    if (didCheck) {
      route_queue_addMarkerCost(gcWorker->getMarkers());
    }
  }
}

void FlexDRWorker::route() {
  //bool enableOutput = true;
  bool enableOutput = false;
  if (enableOutput) {
    cout << "start Maze route #nets = " <<nets.size() <<endl;
  }
  if (!DRCTEST && isEnableDRC() && getRipupMode() == 0 && getInitNumMarkers() == 0) {
    return;
  }
  if (DRCTEST) {
    //DRCWorker drcWorker(getDesign(), fixedObjs);
    //drcWorker.addDRNets(nets);
    using namespace std::chrono;
    //high_resolution_clock::time_point t0 = high_resolution_clock::now();
    //drcWorker.init();
    //high_resolution_clock::time_point t1 = high_resolution_clock::now();
    //drcWorker.setup();
    //high_resolution_clock::time_point t2 = high_resolution_clock::now();
    //// drcWorker.main();
    //drcWorker.check();
    //high_resolution_clock::time_point t3 = high_resolution_clock::now();
    //drcWorker.report();
    //
    //duration<double> time_span0 = duration_cast<duration<double>>(t1 - t0);

    //duration<double> time_span1 = duration_cast<duration<double>>(t2 - t1);

    //duration<double> time_span2 = duration_cast<duration<double>>(t3 - t2);
    //stringstream ss;
    //ss   <<"time (INIT/SETUP/MAIN) " <<time_span0.count() <<" "
    //                                 <<time_span1.count() <<" "
    //                                 <<time_span2.count() <<" "
    //                                 <<endl;
    //cout <<ss.str() <<flush;
    FlexGCWorker gcWorker(getDesign(), this);
    gcWorker.setExtBox(getExtBox());
    gcWorker.setDrcBox(getDrcBox());
    high_resolution_clock::time_point t0x = high_resolution_clock::now();
    gcWorker.init();
    high_resolution_clock::time_point t1x = high_resolution_clock::now();
    gcWorker.main();
    high_resolution_clock::time_point t2x = high_resolution_clock::now();
    // drcWorker.main();
    gcWorker.end();
    setMarkers(gcWorker.getMarkers());
    high_resolution_clock::time_point t3x = high_resolution_clock::now();
    //drcWorker.report();

    duration<double> time_span0x = duration_cast<duration<double>>(t1x - t0x);

    duration<double> time_span1x = duration_cast<duration<double>>(t2x - t1x);

    duration<double> time_span2x = duration_cast<duration<double>>(t3x - t2x);
    if (getDR()->getConfig().settings.verbose > 1) {
      stringstream ss;
      ss   <<"GC  (INIT/MAIN/END) "   <<time_span0x.count() <<" "
                                      <<time_span1x.count() <<" "
                                      <<time_span2x.count() <<" "
                                      <<endl;
      ss <<"#viol = " <<markers.size() <<endl;
      cout <<ss.str() <<flush;
    }

  } else {
    // FlexGCWorker gcWorker(getDesign(), this);
    // gcWorker.setExtBox(getExtBox());
    // gcWorker.setDrcBox(getDrcBox());
    // gcWorker.init();
    // gcWorker.main();

    // setMarkers(gcWorker.getMarkers());

    vector<drNet*> rerouteNets;
    for (int i = 0; i < mazeEndIter; ++i) {
      if (!mazeIterInit(i, rerouteNets)) {
        return;
      }
      //minAreaVios.clear();
      //if (i == 0) {
      //  workerDRCCost    = DRCCOST;
      //  workerMarkerCost = MARKERCOST;
      //} else {
      //  workerDRCCost *= 2;
      //  workerMarkerCost *= 2;
      //}
      for (auto net: rerouteNets) {
        //for (auto &pin: net->getPins()) {
        //  for (auto &ap: )
        mazeNetInit(net);
        bool isRouted = routeNet(net);
        if (isRouted == false) {
          // TODO: output maze area
          cout << "Fatal error: Maze Route cannot find path (" << net->getFrNet()->getName() << ") in "
             << "(" << routeBox.left() / 2000.0 << ", " << routeBox.bottom() / 2000.0
             << ") - (" << routeBox.right() / 2000.0 << ", " << routeBox.top() / 2000.0
             << "). Connectivity Changed.\n";
          cout << "#local pin = " << net->getPins().size() << endl;
          for (auto &pin: net->getPins()) {
            if (pin->hasFrTerm()) {
              if (pin->getFrTerm()->typeId() == frcInstTerm) {
                auto instTerm = static_cast<frInstTerm*>(pin->getFrTerm());
                cout << "  instTerm " << instTerm->getInst()->getName() << "/" << instTerm->getTerm()->getName() << "\n";
              } else {
                cout << "  term\n";
              }
            } else {
              cout << "  boundary pin\n";
            }
          }
          if (getDR()->getConfig().mazeOutputFile.empty()) {
            if (getDR()->getConfig().settings.verbose > 0) {
              cout <<"Waring: no output maze log specified, skipped writing maze log" <<endl;
            }
          } else {
            gridGraph.print(getDR()->getConfig().mazeOutputFile);
          }
          exit(1);
        }
        mazeNetEnd(net);
      }
      // drc worker here
      if (!rerouteNets.empty() && isEnableDRC()) {
        route_drc();
        //route_postRouteViaSwap(); // blindly swap via cause more violations in tsmc65lp_aes
      }

      // quick drc
      int violNum = getNumQuickMarkers();
      if (getDR()->getConfig().settings.verbose > 1) {
        cout <<"#quick viol = " <<getNumQuickMarkers() <<endl;
      }

      // save to best drc
      // if (i == 0 || (isEnableDRC() && getMarkers().size() < getBestMarkers().size())) {
      if (i == 0 || (isEnableDRC() && (getMarkers().size() < getBestMarkers().size() || workerMarkerBloatWidth > 0))) {
      //if (true) {
        for (auto &net: nets) {
          net->setBestRouteConnFigs();
        }
        //double dbu = getDesign()->getTopBlock()->getDBUPerUU();
        //if (getRouteBox().left()    == 63     * dbu &&
        //    getRouteBox().right()   == 84     * dbu &&
        //    getRouteBox().bottom()  == 139.65 * dbu &&
        //    getRouteBox().top()     == 159.6  * dbu) {
        //  for (auto &net: nets) {
        //    if (net->getFrNet()->getName() == string("net144") || net->getFrNet()->getName() == string("net221")) {
        //      cout <<net->getFrNet()->getName() <<": " <<endl;
        //      cout <<"routeConnFigs" <<endl;
        //      for (auto &uConnFig: net->getRouteConnFigs()) {
        //        if (uConnFig->typeId() == drcPathSeg) {
        //          auto obj = static_cast<drPathSeg*>(uConnFig.get());
        //          frPoint bp, ep;
        //          obj->getPoints(bp, ep);
        //          cout <<"  ps ("
        //               <<bp.x() / dbu <<", " <<bp.y() / dbu <<") ("
        //               <<ep.x() / dbu <<", " <<ep.y() / dbu <<") "
        //               <<getDesign()->getTech()->getLayer(obj->getLayerNum())->getName()
        //               <<endl;

        //        } else if (uConnFig->typeId() == drcVia) {
        //          auto obj = static_cast<drVia*>(uConnFig.get());
        //          frPoint pt;
        //          obj->getOrigin(pt);
        //          cout <<"  via ("
        //               <<pt.x() / dbu <<", " <<pt.y() / dbu <<") "
        //               <<obj->getViaDef()->getName()
        //               <<endl;
        //        } else if (uConnFig->typeId() == drcPatchWire) {
        //          auto obj = static_cast<drPatchWire*>(uConnFig.get());
        //          frPoint pt;
        //          obj->getOrigin(pt);
        //          frBox offsetBox;
        //          obj->getOffsetBox(offsetBox);
        //          cout <<"  pWire (" <<pt.x() / dbu <<", " <<pt.y() / dbu <<") RECT ("
        //               <<offsetBox.left()   / dbu <<" "
        //               <<offsetBox.bottom() / dbu <<" "
        //               <<offsetBox.right()  / dbu <<" "
        //               <<offsetBox.top()    / dbu <<") "
        //               <<getDesign()->getTech()->getLayer(obj->getLayerNum())->getName()
        //               <<endl;
        //        }
        //      }
        //      cout <<"extConnFigs" <<endl;
        //      for (auto &uConnFig: net->getExtConnFigs()) {
        //        if (uConnFig->typeId() == drcPathSeg) {
        //          auto obj = static_cast<drPathSeg*>(uConnFig.get());
        //          frPoint bp, ep;
        //          obj->getPoints(bp, ep);
        //          cout <<"  ps ("
        //               <<bp.x() / dbu <<", " <<bp.y() / dbu <<") ("
        //               <<ep.x() / dbu <<", " <<ep.y() / dbu <<") "
        //               <<getDesign()->getTech()->getLayer(obj->getLayerNum())->getName()
        //               <<endl;

        //        } else if (uConnFig->typeId() == drcVia) {
        //          auto obj = static_cast<drVia*>(uConnFig.get());
        //          frPoint pt;
        //          obj->getOrigin(pt);
        //          cout <<"  via ("
        //               <<pt.x() / dbu <<", " <<pt.y() / dbu <<") "
        //               <<obj->getViaDef()->getName()
        //               <<endl;
        //        } else if (uConnFig->typeId() == drcPatchWire) {
        //          auto obj = static_cast<drPatchWire*>(uConnFig.get());
        //          frPoint pt;
        //          obj->getOrigin(pt);
        //          frBox offsetBox;
        //          obj->getOffsetBox(offsetBox);
        //          cout <<"  pWire (" <<pt.x() / dbu <<", " <<pt.y() / dbu <<") RECT ("
        //               <<offsetBox.left()   / dbu <<" "
        //               <<offsetBox.bottom() / dbu <<" "
        //               <<offsetBox.right()  / dbu <<" "
        //               <<offsetBox.top()    / dbu <<") "
        //               <<getDesign()->getTech()->getLayer(obj->getLayerNum())->getName()
        //               <<endl;
        //        }
        //      }
        //    }
        //  }
        //}
        setBestMarkers();
        if (getDR()->getConfig().settings.verbose > 1 && i > 0) {
          cout <<"best iter = " <<i <<endl;
        }
      }

      if (isEnableDRC() && getMarkers().empty()) {
        break;
      } else if (!isEnableDRC() && violNum == 0) {
        break;
      }
    }
  }
}
