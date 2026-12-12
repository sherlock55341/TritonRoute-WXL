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

void FlexDRWorker::initNetObjs_pathSeg(frPathSeg* pathSeg,
                                       set<frNet*, frBlockObjectComp> &nets,
                                       map<frNet*, vector<unique_ptr<drConnFig> >, frBlockObjectComp> &netRouteObjs,
                                       map<frNet*, vector<unique_ptr<drConnFig> >, frBlockObjectComp> &netExtObjs) {
  const auto box = getRouteBox();
  auto net = pathSeg->getNet();
  nets.insert(net);

  frPoint begin, end;
  pathSeg->getPoints(begin, end);
  const bool vertical = begin.x() == end.x();
  if (!vertical && begin.y() != end.y()) {
    cout << "wtf" << endl;
    return;
  }

  const frCoord track = vertical ? begin.x() : begin.y();
  const frCoord firstTrack = vertical ? box.left() : box.bottom();
  const frCoord lastTrack = vertical ? box.right() : box.top();
  // Initial routing assigns the high-edge track to the neighboring worker.
  if (track < firstTrack || track > lastTrack || (isInitDR() && track == lastTrack)) {
    auto piece = make_unique<drPathSeg>(*pathSeg);
    netExtObjs[net].push_back(std::move(piece));
    return;
  }

  const frCoord start = vertical ? begin.y() : begin.x();
  const frCoord stop = vertical ? end.y() : end.x();
  const frCoord low = vertical ? box.bottom() : box.left();
  const frCoord high = vertical ? box.top() : box.right();
  auto pointOnTrack = [&](frCoord position) {
    return vertical ? frPoint(track, position) : frPoint(position, track);
  };
  auto addPiece = [&](frCoord from, frCoord to, auto &objects) {
    auto piece = make_unique<drPathSeg>(*pathSeg);
    piece->setPoints(pointOnTrack(from), pointOnTrack(to));
    if (from != start || to != stop) {
      frSegStyle style;
      pathSeg->getStyle(style);
      const auto extension = getTech()->getLayer(pathSeg->getLayerNum())->getWidth() / 2;
      if (from != start) {
        style.setBeginStyle(frEndStyle(frcExtendEndStyle), extension);
      }
      if (to != stop) {
        style.setEndStyle(frEndStyle(frcExtendEndStyle), extension);
      }
      piece->setStyle(style);
    }
    objects[net].push_back(std::move(piece));
  };

  // An outside piece that touches a cut belongs to the worker route as well.
  // Append in wire order so downstream net construction sees the same segments.
  if (start < low) {
    addPiece(start, min(stop, low), stop < low ? netExtObjs : netRouteObjs);
  }
  if (start < high && stop > low) {
    addPiece(max(start, low), min(stop, high), netRouteObjs);
  }
  if (stop > high) {
    addPiece(max(start, high), stop, start > high ? netExtObjs : netRouteObjs);
  }
}

void FlexDRWorker::initNetObjs_via(frVia* via,
                                          set<frNet*, frBlockObjectComp> &nets,
                                          map<frNet*, vector<unique_ptr<drConnFig> >, frBlockObjectComp> &netRouteObjs,
                                          map<frNet*, vector<unique_ptr<drConnFig> >, frBlockObjectComp> &netExtObjs) {
  //bool enableOutput = true;
  bool enableOutput = false;
  auto gridBBox = getRouteBox();
  auto net = via->getNet();
  nets.insert(net);
  frPoint viaPoint;
  via->getOrigin(viaPoint);
  bool condition1 = isInitDR() ?
                    (viaPoint.x() <  gridBBox.right() && viaPoint.y() <  gridBBox.top()) :
                    (viaPoint.x() <= gridBBox.right() && viaPoint.y() <= gridBBox.top());
  if (viaPoint.x() >= gridBBox.left() && viaPoint.y() >= gridBBox.bottom() && condition1) {
    auto uVia = make_unique<drVia>(*via);
    unique_ptr<drConnFig> uDRObj(std::move(uVia));
    netRouteObjs[net].push_back(std::move(uDRObj));
    if (enableOutput) {
      cout <<"find via route" <<endl;
    }
  } else {
    auto uVia = make_unique<drVia>(*via);
    unique_ptr<drConnFig> uDRObj(std::move(uVia));
    netExtObjs[net].push_back(std::move(uDRObj));
    if (enableOutput) {
      cout <<"find via ext" <<endl;
    }
  }
}

void FlexDRWorker::initNetObjs_patchWire(frPatchWire* pwire,
                                         set<frNet*, frBlockObjectComp> &nets,
                                         map<frNet*, vector<unique_ptr<drConnFig> >, frBlockObjectComp> &netRouteObjs,
                                         map<frNet*, vector<unique_ptr<drConnFig> >, frBlockObjectComp> &netExtObjs) {
  //bool enableOutput = true;
  bool enableOutput = false;
  auto gridBBox = getRouteBox();
  auto net = pwire->getNet();
  nets.insert(net);
  frPoint origin;
  pwire->getOrigin(origin);
  bool condition1 = isInitDR() ?
                    (origin.x() <  gridBBox.right() && origin.y() <  gridBBox.top()) :
                    (origin.x() <= gridBBox.right() && origin.y() <= gridBBox.top());
  if (origin.x() >= gridBBox.left() && origin.y() >= gridBBox.bottom() && condition1) {
    auto uPWire = make_unique<drPatchWire>(*pwire);
    unique_ptr<drConnFig> uDRObj(std::move(uPWire));
    netRouteObjs[net].push_back(std::move(uDRObj));
    if (enableOutput) {
      cout <<"find patch wire route" <<endl;
    }
  } else {
    auto uPWire = make_unique<drPatchWire>(*pwire);
    unique_ptr<drConnFig> uDRObj(std::move(uPWire));
    netExtObjs[net].push_back(std::move(uDRObj));
    if (enableOutput) {
      cout <<"find patch wire ext" <<endl;
    }
  }
}

void FlexDRWorker::initNetObjs(set<frNet*, frBlockObjectComp> &nets,
                               map<frNet*, vector<unique_ptr<drConnFig> >, frBlockObjectComp> &netRouteObjs,
                               map<frNet*, vector<unique_ptr<drConnFig> >, frBlockObjectComp> &netExtObjs,
                               map<frNet*, vector<frRect>, frBlockObjectComp> &netOrigGuides) {
  bool enableOutput = false;
  //bool enableOutput = true;
  vector<frBlockObject*> result;
  getRegionQuery()->queryDRObj(getExtBox(), result);
  int cnt1 = 0;
  int cnt2 = 0;
  for (auto rptr: result) {
    if (rptr->typeId() == frcPathSeg) {
      auto cptr = static_cast<frPathSeg*>(rptr);
      if (cptr->hasNet()) {
        initNetObjs_pathSeg(cptr, nets, netRouteObjs, netExtObjs);
        cnt1++;
      } else {
        cout <<"Error: initNetObjs hasNet() empty" <<endl;
      }
    } else if (rptr->typeId() == frcVia) {
      auto cptr = static_cast<frVia*>(rptr);
      if (cptr->hasNet()) {
        initNetObjs_via(cptr, nets, netRouteObjs, netExtObjs);
        cnt2++;
      } else {
        cout <<"Error: initNetObjs hasNet() empty" <<endl;
      }
    } else if (rptr->typeId() == frcPatchWire) {
      auto cptr = static_cast<frPatchWire*>(rptr);
      if (cptr->hasNet()) {
        initNetObjs_patchWire(cptr, nets, netRouteObjs, netExtObjs);
        cnt1++;
      } else {
        cout <<"Error: initNetObjs hasNet() empty" <<endl;
      }
    } else {
      cout << rptr->typeId() << "\n";
      cout <<"Error: initCopyDRObjs unsupported type" <<endl;
    }
  }
  if (isInitDR()) {
    vector<frGuide*> guides;
    getRegionQuery()->queryGuide(getRouteBox(), guides);
    for (auto &guide: guides) {
      if (guide->hasNet()) {
        auto net = guide->getNet();
        if (nets.find(net) == nets.end()) {
          nets.insert(net);
          netRouteObjs[net].clear();
          netExtObjs[net].clear();
        }
      }
    }
  }

  if (isFollowGuide()) {
    vector<rq_rptr_value_t<frNet> > origGuides;
    frRect rect;
    frBox  box;
    for (auto lNum = getDesign()->getTech()->getBottomLayerNum();
         lNum <= getDesign()->getTech()->getTopLayerNum(); lNum++) {
      origGuides.clear();
      getRegionQuery()->queryOrigGuide(getRouteBox(), lNum, origGuides);
      for (auto &[boostb, net]: origGuides) {
        if (nets.find(net) == nets.end()) {
          continue;
        }
        box.set(boostb.min_corner().x(), boostb.min_corner().y(),
                boostb.max_corner().x(), boostb.max_corner().y());
        //if (getExtBox().overlaps(box, false)) {
        //  continue;
        //}
        rect.setBBox(box);
        rect.setLayerNum(lNum);
        netOrigGuides[net].push_back(rect);
        if (enableOutput) {
          double dbu = getDesign()->getTopBlock()->getDBUPerUU();
          cout <<"found net/guide=" <<net->getName() <<" ("
               <<box.left()  / dbu <<", " <<box.bottom() / dbu <<") ("
               <<box.right() / dbu <<", " <<box.top()    / dbu <<") "
               <<getDesign()->getTech()->getLayer(lNum)->getName() <<endl;
        }
      }
    }
  }

  if (enableOutput) {
    cout <<"cnt1/2 = " <<cnt1 <<"/" <<cnt2 <<endl;
    cout <<"nets size = " <<nets.size() <<endl;
  }
}

namespace {

// Keep a boundary stub with its assigned subnet as external geometry when
// either endpoint lies outside the worker route box.
void moveFigureToSubnet(unique_ptr<drConnFig>& figure, const frBox& routeBox,
                        vector<unique_ptr<drConnFig>>& routeFigures,
                        vector<unique_ptr<drConnFig>>& externalFigures) {
  switch (figure->typeId()) {
    case drcPathSeg: {
      frPoint begin, end;
      static_cast<const drPathSeg&>(*figure).getPoints(begin, end);
      if (!routeBox.contains(begin) || !routeBox.contains(end)) {
        externalFigures.push_back(std::move(figure));
        return;
      }
      break;
    }
    case drcVia:
    case drcPatchWire:
      break;
    default:
      return;
  }
  routeFigures.push_back(std::move(figure));
}

} // namespace

void FlexDRWorker::initNets_initDR(set<frNet*, frBlockObjectComp> &nets,
                                   map<frNet*, vector<unique_ptr<drConnFig> >, frBlockObjectComp> &netRouteObjs,
                                   map<frNet*, vector<unique_ptr<drConnFig> >, frBlockObjectComp> &netExtObjs,
                                   map<frNet*, vector<frRect>, frBlockObjectComp> &netOrigGuides) {
  map<frNet*, set<frBlockObject*, frBlockObjectComp>, frBlockObjectComp > netTerms;
  vector<frBlockObject*> result;
  getRegionQuery()->queryGRPin(getRouteBox(), result);
  for (auto obj: result) {
    if (obj->typeId() == frcInstTerm) {
      auto net = static_cast<frInstTerm*>(obj)->getNet();
      nets.insert(net);
      netTerms[net].insert(obj);
    } else if (obj->typeId() == frcTerm) {
      auto net = static_cast<frTerm*>(obj)->getNet();
      nets.insert(net);
      netTerms[net].insert(obj);
    } else {
      cout <<"Error: initNetTerms unsupported obj" <<endl;
    }
  }
  vector<unique_ptr<drConnFig> > vRouteObjs;
  vector<unique_ptr<drConnFig> > vExtObjs;
  for (auto net: nets) {
    vRouteObjs.clear();
    vExtObjs.clear();
    vExtObjs = std::move(netExtObjs[net]);
    for (auto& figure : netRouteObjs[net]) {
      moveFigureToSubnet(figure, getRouteBox(), vRouteObjs, vExtObjs);
    }
    vector<frBlockObject*> tmpTerms;
    tmpTerms.assign(netTerms[net].begin(), netTerms[net].end());
    initNet(net, vRouteObjs, vExtObjs, netOrigGuides[net], tmpTerms);
  }
}

// copied to FlexDR::checkConnectivity_pin2epMap_helper
void FlexDRWorker::initNets_searchRepair_pin2epMap_helper(frNet *net, const frPoint &bp, frLayerNum lNum,
                                                          map<frBlockObject*,
                                                              set<pair<frPoint, frLayerNum> >,
                                                              frBlockObjectComp > &pin2epMap) {
  bool enableOutput = false;
  //bool enableOutput = true;
  auto regionQuery = getRegionQuery();
  vector<rq_rptr_value_t<frBlockObject> > result;
  //result.clear();
  regionQuery->query(frBox(bp, bp), lNum, result);
  for (auto &[bx, rqObj]: result) {
    if (rqObj->typeId() == frcInstTerm) {
      auto instTerm = static_cast<frInstTerm*>(rqObj);
      if (instTerm->getNet() == net) {
        if (enableOutput) {
          cout <<"found instTerm" <<endl;
        }
        pin2epMap[rqObj].insert(make_pair(bp, lNum));
        // if (instTerm->getInst()->getName() == string("_435747_") && instTerm->getTerm()->getName() == string("B")) {
        //   cout << "  @@@ debug @@@ (" <<bp.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << "(" << bp.x() << ")" << ", "
        //               <<bp.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << "(" << bp.y() << ") " <<") lNum = " << lNum << "\n";
        // }
      } else {
        if (enableOutput) {
          cout <<"found other instTerm" <<endl;
        }
      }
    } else if (rqObj->typeId() == frcTerm) {
      auto term = static_cast<frTerm*>(rqObj);
      if (term->getNet() == net) {
        if (enableOutput) {
          cout <<"found term" <<endl;
        }
        pin2epMap[rqObj].insert(make_pair(bp, lNum));
      } else {
        if (enableOutput) {
          cout <<"found other term" <<endl;
        }
      }
    }
  }
}

void FlexDRWorker::initNets_searchRepair_pin2epMap(frNet* net,
                                                   vector<unique_ptr<drConnFig> > &netRouteObjs,
                                                   /*vector<unique_ptr<drConnFig> > &netExtObjs,*/
                                                   /*vector<frBlockObject> &netPins,*/
                                                   map<frBlockObject*,
                                                       set<pair<frPoint, frLayerNum> >,
                                                       frBlockObjectComp> &pin2epMap/*,
                                                   map<pair<frPoint, frLayerNum>, set<int> > &nodeMap*/) {
  bool enableOutput = false;
  frPoint bp, ep;
  //auto regionQuery = getRegionQuery();
  //vector<rq_rptr_value_t<frBlockObject> > result;
  // should not count extObjs in union find
  for (auto &uPtr: netRouteObjs) {
    auto connFig = uPtr.get();
    if (connFig->typeId() == drcPathSeg) {
      auto obj = static_cast<drPathSeg*>(connFig);
      obj->getPoints(bp, ep);
      auto lNum = obj->getLayerNum();
      if (enableOutput) {
       cout <<"(bp, ep) (" <<bp.x() / 2000.0 <<" ," <<bp.y() / 2000.0 <<") ("
                           <<ep.x() / 2000.0 <<" ," <<ep.y() / 2000.0 <<") "
            <<getTech()->getLayer(lNum)->getName() <<endl;
      }
      frSegStyle style;
      obj->getStyle(style);
      if (style.getBeginStyle() == frEndStyle(frcTruncateEndStyle) && getRouteBox().contains(bp)) {
        if (enableOutput) {
          cout <<"query bp" <<endl;
        }
        // if (bp.x() == 1658879 && bp.y() == 2370048) {
        //   cout << "bp @ (1658879, 2370048)\n";
        //   cout << "  ep @ (" << ep.x() << ", " << ep.y() << ")\n";
        //   cout << "lNum = " << lNum << endl;
        // }
        initNets_searchRepair_pin2epMap_helper(net, bp, lNum, pin2epMap);
      }
      if (style.getEndStyle() == frEndStyle(frcTruncateEndStyle) && getRouteBox().contains(ep)) {
        if (enableOutput) {
          cout <<"query ep" <<endl;
        }
        // if (ep.x() == 1658879 && ep.y() == 2370048) {
        //   cout << "ep @ (1658879, 2370048)\n";
        //   cout << "  bp @ (" << bp.x() << ", " << bp.y() << ")\n";
        //   cout << "lNum = " << lNum << endl;
        // }
        initNets_searchRepair_pin2epMap_helper(net, ep, lNum, pin2epMap);
      }
    } else if (connFig->typeId() == drcVia) {
      auto obj = static_cast<drVia*>(connFig);
      obj->getOrigin(bp);
      auto l1Num = obj->getViaDef()->getLayer1Num();
      auto l2Num = obj->getViaDef()->getLayer2Num();
      if (enableOutput) {
        cout <<"bp (" <<bp.x() / 2000.0 <<" ," <<bp.y() / 2000.0 <<") "
             <<getTech()->getLayer(l1Num)->getName() <<endl;
      }
      if (getRouteBox().contains(bp)) {
        // if (bp.x() == 1511039 && bp.y() == 3519744) {
        //   cout << "bp @ (1511039, 3519740)\n";
        //   cout << "  via\n";
        // }
        if (enableOutput) {
          cout <<"query bp l1" <<endl;
        }
        initNets_searchRepair_pin2epMap_helper(net, bp, l1Num, pin2epMap);
        if (enableOutput) {
          cout <<"query bp l2" <<endl;
        }
        initNets_searchRepair_pin2epMap_helper(net, bp, l2Num, pin2epMap);
      }
    } else if (connFig->typeId() == drcPatchWire) {
    } else {
      cout <<"Error: initNets_searchRepair_pin2epMap unsupported type" <<endl;
    }
  }
  //cout <<net->getName() <<" " <<pin2epMap.size() <<endl;
}

void FlexDRWorker::initNets_searchRepair_nodeMap_routeObjEnd(frNet* net, vector<unique_ptr<drConnFig> > &netRouteObjs,
                                                   map<pair<frPoint, frLayerNum>, set<int> > &nodeMap) {
  bool enableOutput = false;
  frPoint bp, ep;
  for (int i = 0; i < (int)netRouteObjs.size(); i++) {
    auto connFig = netRouteObjs[i].get();
    if (connFig->typeId() == drcPathSeg) {
      auto obj = static_cast<drPathSeg*>(connFig);
      obj->getPoints(bp, ep);
      auto lNum = obj->getLayerNum();
      nodeMap[make_pair(bp, lNum)].insert(i);
      nodeMap[make_pair(ep, lNum)].insert(i);
      if (enableOutput) {
        cout <<"node idx = " <<i <<", (" <<bp.x() / 2000.0 <<", " <<bp.y() / 2000.0 <<") ("
                                         <<ep.x() / 2000.0 <<", " <<ep.y() / 2000.0 <<") "
             <<getTech()->getLayer(lNum)->getName() <<endl;
      }
    } else if (connFig->typeId() == drcVia) {
      auto obj = static_cast<drVia*>(connFig);
      obj->getOrigin(bp);
      auto l1Num = obj->getViaDef()->getLayer1Num();
      auto l2Num = obj->getViaDef()->getLayer2Num();
      nodeMap[make_pair(bp, l1Num)].insert(i);
      nodeMap[make_pair(bp, l2Num)].insert(i);
      if (enableOutput) {
        cout <<"node idx = " <<i <<", (" <<bp.x() / 2000.0 <<", " <<bp.y() / 2000.0 <<") "
             <<getTech()->getLayer(l1Num)->getName() <<" --> " <<getTech()->getLayer(l2Num)->getName() <<endl;
      }
    } else if (connFig->typeId() == drcPatchWire) {
      auto obj = static_cast<drPatchWire*>(connFig);
      obj->getOrigin(bp);
      auto lNum = obj->getLayerNum();
      nodeMap[make_pair(bp, lNum)].insert(i);
      if (enableOutput) {
        cout <<"node idx = " <<i <<", (" <<bp.x() / 2000.0 <<", " <<bp.y() / 2000.0 <<") "
             <<getTech()->getLayer(lNum)->getName() << endl;
      }
    } else {
      cout <<"Error: initNets_searchRepair_nodeMap unsupported type" <<endl;
    }
  }
}

void FlexDRWorker::initNets_searchRepair_nodeMap_routeObjSplit_helper(const frPoint &crossPt,
                   frCoord trackCoord, frCoord splitCoord, frLayerNum lNum,
                   vector<map<frCoord, map<frCoord, pair<frCoord, int> > > > &mergeHelper,
                   map<pair<frPoint, frLayerNum>, set<int> > &nodeMap) {
  auto it1 = mergeHelper[lNum].find(trackCoord);
  if (it1 != mergeHelper[lNum].end()) {
    auto &mp = it1->second; // map<ep, pair<bp, objIdx> >
    auto it2 = mp.lower_bound(splitCoord);
    if (it2 != mp.end()) {
      auto &endP = it2->first;
      auto &[beginP, objIdx] = it2->second;
      if (endP > splitCoord && beginP < splitCoord) {
        nodeMap[make_pair(crossPt, lNum)].insert(objIdx);
      }
    }
  }
}

void FlexDRWorker::initNets_searchRepair_nodeMap_routeObjSplit(frNet* net, vector<unique_ptr<drConnFig> > &netRouteObjs,
                                                               map<pair<frPoint, frLayerNum>, set<int> > &nodeMap) {
  frPoint bp, ep;
  // vector<map<track, map<ep, pair<bp, objIdx> > > > interval_map
  vector<map<frCoord, map<frCoord, pair<frCoord, int> > > > horzMergeHelper(getTech()->getLayers().size());
  vector<map<frCoord, map<frCoord, pair<frCoord, int> > > > vertMergeHelper(getTech()->getLayers().size());
  for (int i = 0; i < (int)netRouteObjs.size(); i++) {
    auto connFig = netRouteObjs[i].get();
    if (connFig->typeId() == drcPathSeg) {
      auto obj = static_cast<drPathSeg*>(connFig);
      obj->getPoints(bp, ep);
      auto lNum = obj->getLayerNum();
      // vert seg
      if (bp.x() == ep.x()) {
        vertMergeHelper[lNum][bp.x()][ep.y()] = make_pair(bp.y(), i);
      // horz seg
      } else {
        horzMergeHelper[lNum][bp.y()][ep.x()] = make_pair(bp.x(), i);
      }
    }
  }
  for (int i = 0; i < (int)netRouteObjs.size(); i++) {
    auto connFig = netRouteObjs[i].get();
    // ep on pathseg
    if (connFig->typeId() == drcPathSeg) {
      auto obj = static_cast<drPathSeg*>(connFig);
      obj->getPoints(bp, ep);
      auto lNum = obj->getLayerNum();
      // vert seg, find horz crossing seg
      if (bp.x() == ep.x()) {
        //find whether there is horz track at bp
        auto crossPt    = bp;
        auto trackCoord = bp.y();
        auto splitCoord = bp.x();
        initNets_searchRepair_nodeMap_routeObjSplit_helper(crossPt, trackCoord, splitCoord, lNum, horzMergeHelper, nodeMap);
        //find whether there is horz track at ep
        crossPt    = ep;
        trackCoord = ep.y();
        splitCoord = ep.x();
        initNets_searchRepair_nodeMap_routeObjSplit_helper(crossPt, trackCoord, splitCoord, lNum, horzMergeHelper, nodeMap);
      // horz seg
      } else {
        //find whether there is vert track at bp
        auto crossPt    = bp;
        auto trackCoord = bp.x();
        auto splitCoord = bp.y();
        initNets_searchRepair_nodeMap_routeObjSplit_helper(crossPt, trackCoord, splitCoord, lNum, vertMergeHelper, nodeMap);
        //find whether there is vert track at ep
        crossPt    = ep;
        trackCoord = ep.x();
        splitCoord = ep.y();
        initNets_searchRepair_nodeMap_routeObjSplit_helper(crossPt, trackCoord, splitCoord, lNum, vertMergeHelper, nodeMap);
      }
    } else if (connFig->typeId() == drcVia) {
      auto obj = static_cast<drVia*>(connFig);
      obj->getOrigin(bp);
      auto lNum = obj->getViaDef()->getLayer1Num();
      //find whether there is horz track at bp on layer1
      auto crossPt    = bp;
      auto trackCoord = bp.y();
      auto splitCoord = bp.x();
      initNets_searchRepair_nodeMap_routeObjSplit_helper(crossPt, trackCoord, splitCoord, lNum, horzMergeHelper, nodeMap);
      //find whether there is vert track at bp on layer1
      crossPt    = bp;
      trackCoord = bp.x();
      splitCoord = bp.y();
      initNets_searchRepair_nodeMap_routeObjSplit_helper(crossPt, trackCoord, splitCoord, lNum, vertMergeHelper, nodeMap);

      lNum = obj->getViaDef()->getLayer2Num();
      //find whether there is horz track at bp on layer2
      crossPt    = bp;
      trackCoord = bp.y();
      splitCoord = bp.x();
      initNets_searchRepair_nodeMap_routeObjSplit_helper(crossPt, trackCoord, splitCoord, lNum, horzMergeHelper, nodeMap);
      //find whether there is vert track at bp on layer2
      crossPt    = bp;
      trackCoord = bp.x();
      splitCoord = bp.y();
      initNets_searchRepair_nodeMap_routeObjSplit_helper(crossPt, trackCoord, splitCoord, lNum, vertMergeHelper, nodeMap);
    }
  }
}

void FlexDRWorker::initNets_searchRepair_nodeMap_pin(frNet* net,
                                                     vector<unique_ptr<drConnFig> > &netRouteObjs,
                                                     vector<frBlockObject*> &netPins,
                                                     map<frBlockObject*,
                                                         set<pair<frPoint, frLayerNum> >,
                                                         frBlockObjectComp > &pin2epMap,
                                                     map<pair<frPoint, frLayerNum>, set<int> > &nodeMap) {
  bool enableOutput = false;
  int currCnt = (int)netRouteObjs.size();
  for (auto &[obj, locS]: pin2epMap) {
    netPins.push_back(obj);
    for (auto &pr: locS) {
      nodeMap[pr].insert(currCnt);
      if (enableOutput) {
        cout <<"pin idx = " <<currCnt <<", (" <<pr.first.x() <<", " <<pr.first.y() <<") "
             <<getTech()->getLayer(pr.second)->getName() <<endl;
      }
    }
    ++currCnt;
  }
}

void FlexDRWorker::initNets_searchRepair_nodeMap(frNet* net,
                                                 vector<unique_ptr<drConnFig> > &netRouteObjs,
                                                 vector<frBlockObject*> &netPins,
                                                 map<frBlockObject*,
                                                     set<pair<frPoint, frLayerNum> >,
                                                     frBlockObjectComp> &pin2epMap,
                                                 map<pair<frPoint, frLayerNum>, set<int> > &nodeMap) {
  initNets_searchRepair_nodeMap_routeObjEnd(net, netRouteObjs, nodeMap);
  initNets_searchRepair_nodeMap_routeObjSplit(net, netRouteObjs, nodeMap);
  initNets_searchRepair_nodeMap_pin(net, netRouteObjs, netPins, pin2epMap, nodeMap);
}

void FlexDRWorker::initNets_searchRepair_connComp(frNet* net,
                                                  map<pair<frPoint, frLayerNum>, set<int> > &nodeMap,
                                                  vector<int> &compIdx) {
  bool enableOutput = false;
  int nCnt = (int)compIdx.size(); // total node cnt

  vector<vector<int> > adjVec(nCnt, vector<int>());
  vector<bool> adjVisited(nCnt, false);
  for (auto &[pr, idxS]: nodeMap) {
    //auto &[pt, lNum] = pr;
    for (auto it1 = idxS.begin(); it1 != idxS.end(); it1++) {
      auto it2 = it1;
      it2++;
      auto idx1 = *it1;
      for (; it2 != idxS.end(); it2++) {
        auto idx2 = *it2;
        if (enableOutput) {
          cout <<"edge = " <<idx1 <<"/" <<idx2 <<endl <<flush;
        }
        adjVec[idx1].push_back(idx2);
        adjVec[idx2].push_back(idx1);
      }
    }
  }

  struct wf {
    int nodeIdx;
    int cost;
    bool operator<(const wf &b) const {
      if (cost == b.cost) {
        return nodeIdx > b.nodeIdx;
      } else {
        return cost > b.cost;
      }
    }
  };

  int currNetIdx = 0;
  auto it = find(adjVisited.begin(), adjVisited.end(), false);
  while (it != adjVisited.end()) {
    if (enableOutput) {
      cout <<"union";
    }
    priority_queue<wf> pq;
    int srcIdx = distance(adjVisited.begin(), it);
    pq.push({srcIdx, 0});
    while (!pq.empty()) {
      auto wfront = pq.top();
      auto currIdx = wfront.nodeIdx;
      pq.pop();
      if (adjVisited[currIdx]) {
        continue;
      }
      adjVisited[currIdx] = true;
      if (enableOutput) {
        cout <<" " <<currIdx;
      }
      compIdx[currIdx] = currNetIdx;
      for (auto nbrIdx: adjVec[currIdx]) {
        if (!adjVisited[nbrIdx]) {
          pq.push({nbrIdx, wfront.cost + 1});
        }
      }
    }
    if (enableOutput) {
      cout <<endl;
    }
    it = find(adjVisited.begin(), adjVisited.end(), false);
    ++currNetIdx;
  }
  //if (currNetIdx > 1) {
  //  cout <<"@@debug " <<net->getName() <<" union find get " <<currNetIdx <<" subnets" <<endl;
  //}
}

void FlexDRWorker::initNets_searchRepair(set<frNet*, frBlockObjectComp> &nets,
                                         map<frNet*, vector<unique_ptr<drConnFig> >, frBlockObjectComp> &netRouteObjs,
                                         map<frNet*, vector<unique_ptr<drConnFig> >, frBlockObjectComp> &netExtObjs,
                                         map<frNet*, vector<frRect>, frBlockObjectComp> &netOrigGuides) {
  for (auto net: nets) {
    auto& figures = netRouteObjs[net];
    map<frBlockObject*, set<pair<frPoint, frLayerNum> >, frBlockObjectComp> pin2epMap;
    initNets_searchRepair_pin2epMap(net, figures, pin2epMap);

    vector<frBlockObject*> netPins;
    map<pair<frPoint, frLayerNum>, set<int> > nodeMap;
    initNets_searchRepair_nodeMap(net, figures, netPins, pin2epMap, nodeMap);

    // The connectivity graph numbers figures first, then pins.
    vector<int> compIdx(netPins.size() + figures.size(), 0);
    initNets_searchRepair_connComp(net, nodeMap, compIdx);

    vector<vector<unique_ptr<drConnFig> > > vRouteObjs;
    vector<vector<unique_ptr<drConnFig> > > vExtObjs;
    vector<vector<frBlockObject*> >         vPins;

    auto it = max_element(compIdx.begin(), compIdx.end());
    int numSubNets = (it == compIdx.end()) ? 1 : ((*it) + 1);
    // put all pure ext objs to the first subnet
    vExtObjs.resize(numSubNets);
    vExtObjs[0] = std::move(netExtObjs[net]);

    vRouteObjs.resize(numSubNets);
    vPins.resize(numSubNets);

    for (size_t i = 0; i < figures.size(); ++i) {
      const int subnet = compIdx[i];
      moveFigureToSubnet(figures[i], getRouteBox(), vRouteObjs[subnet], vExtObjs[subnet]);
    }
    for (size_t i = 0; i < netPins.size(); ++i) {
      const int subnet = compIdx[figures.size() + i];
      vPins[subnet].push_back(netPins[i]);
    }

    for (int i = 0; i < numSubNets; i++) {
      initNet(net, vRouteObjs[i], vExtObjs[i], netOrigGuides[net], vPins[i]);
    }

  }
}
