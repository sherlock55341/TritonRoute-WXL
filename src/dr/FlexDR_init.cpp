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

void FlexDRWorker::initNet_addNet(unique_ptr<drNet> &in) {
  auto [owner, inserted] = owner2nets.try_emplace(in->getFrNet());
  auto& subnets = owner->second;
  const auto previousSize = subnets.size();
  try {
    subnets.push_back(in.get());
    nets.push_back(std::move(in));
  } catch (...) {
    // Keep the lookup in step with the owning vector if either append fails.
    if (inserted) {
      owner2nets.erase(owner);
    } else {
      subnets.resize(previousSize);
    }
    throw;
  }
}

void FlexDRWorker::initNet(frNet* net,
                           vector<unique_ptr<drConnFig> > &routeObjs,
                           vector<unique_ptr<drConnFig> > &extObjs,
                           vector<frRect> &origGuides,
                           vector<frBlockObject*> &terms) {
  auto dNet = make_unique<drNet>();
  dNet->setFrNet(net);
  initNet_term_new(dNet.get(), terms);
  // Boundary pins can coincide with terminal pins.
  initNet_boundary(dNet.get(), extObjs);
  // External geometry is kept in every mode. Only mode 0 keeps the existing route.
  for (auto &obj: extObjs) {
    dNet->addRoute(obj, true);
  }
  if (getRipupMode() == 0) {
    for (auto &obj: routeObjs) {
      dNet->addRoute(obj, false);
    }
  }
  dNet->setOrigGuides(origGuides);
  dNet->setId(nets.size());
  initNet_addNet(dNet);
}

void FlexDRWorker::initNets_regionQuery() {
  auto &workerRegionQuery = getWorkerRegionQuery();
  workerRegionQuery.init();
}

namespace {

// Terminal and boundary pin construction each supply at least one access pattern.
// Pin density uses the first zero-cost point in insertion order, or the first point.
frPoint pinLocationForDensity(const drPin& pin) {
  const auto& patterns = pin.getAccessPatterns();
  const auto* selected = patterns.front().get();
  for (const auto& pattern : patterns) {
    if (pattern->getPinCost() == 0) {
      selected = pattern.get();
      break;
    }
  }
  frPoint location;
  selected->getPoint(location);
  return location;
}

} // namespace

void FlexDRWorker::initNets_numPinsIn() {
  vector<rq_rptr_value_t<drPin>> pins;
  for (const auto& net : nets) {
    for (const auto& pin : net->getPins()) {
      const auto location = pinLocationForDensity(*pin);
      const point_t point(location.x(), location.y());
      pins.emplace_back(box_t(point, point), pin.get());
    }
  }
  bgi::rtree<rq_rptr_value_t<drPin>, bgi::quadratic<16>> pinRegionQuery(pins);

  const auto& extBox = getExtBox();
  for (const auto& net : nets) {
    frCoord left = extBox.right();
    frCoord right = extBox.left();
    frCoord bottom = extBox.top();
    frCoord top = extBox.bottom();
    for (const auto& pin : net->getPins()) {
      const auto location = pinLocationForDensity(*pin);
      left = min(left, location.x());
      right = max(right, location.x());
      bottom = min(bottom, location.y());
      top = max(top, location.y());
    }
    if (left <= right && bottom <= top) {
      const box_t bounds(point_t(left, bottom), point_t(right, top));
      pins.clear();
      pinRegionQuery.query(bgi::intersects(bounds), back_inserter(pins));
      net->setNumPinsIn(pins.size());
      net->setPinBox(frBox(left, bottom, right, top));
    } else {
      net->setNumPinsIn(99999);
      net->setPinBox(extBox);
    }
  }
}

void FlexDRWorker::initNets_boundaryArea() {
  frPoint bp, psBp, psEp, pt2/*, psBp2, psEp2*/;
  frLayerNum lNum;
  auto &workerRegionQuery = getWorkerRegionQuery();
  vector<rq_rptr_value_t<drConnFig> > results;
  vector<rq_rptr_value_t<drConnFig> > results2;
  frBox queryBox;
  frBox queryBox2;
  frCoord currArea = 0;
  frSegStyle segStyle;
  frBox viaBox2;
  //frSegStyle segStyle2;
  for (auto &uNet: nets) {
    auto net = uNet.get();
    for (auto &pin: net->getPins()) {
      if (pin->hasFrTerm()) {
        continue;
      }
      for (auto &ap: pin->getAccessPatterns()) {
        // initialization
        results.clear();
        currArea = 0;

        ap->getPoint(bp);
        lNum = ap->getBeginLayerNum();
        queryBox.set(bp, bp);
        workerRegionQuery.query(queryBox, lNum, results);
        for (auto &[boostB, connFig]: results) {
          if (connFig->getNet() != net) {
            continue;
          }
          if (connFig->typeId() == drcPathSeg) {
            auto obj = static_cast<drPathSeg*>(connFig);
            obj->getPoints(psBp, psEp);
            // psEp is outside
            if (bp == psBp && (!getRouteBox().contains(psEp))) {
              // calc area
              obj->getStyle(segStyle);
              currArea += (abs(psEp.x() - psBp.x()) + abs(psEp.y() - psBp.y())) * segStyle.getWidth();
              results2.clear();
              queryBox2.set(psEp, psEp);
              workerRegionQuery.query(queryBox2, lNum, results2);
              for (auto &[boostB2, connFig2]: results) {
                if (connFig2->getNet() != net) {
                  continue;
                }
                //if (connFig2->typeId() == drcPathSeg) {
                //  auto obj2 = static_cast<drPathSeg*>(connFig2);
                //  obj2->getPoints(psBp2, psEp2);
                //  if (psBp2 == psBp && psEp2 == psEp) {
                //    continue;
                //  }
                //  obj2->getStyle(segStyle2);
                //  currArea += (abs(psEp2.x() - psBp2.x()) + abs(psEp2.y() - psBp2.y())) * segStyle2.getWidth();
                //}
                if (connFig2->typeId() == drcVia) {
                  auto obj2 = static_cast<drVia*>(connFig2);
                  obj2->getOrigin(pt2);
                  if (pt2 == psEp) {
                    viaBox2.set(boostB2.min_corner().x(), boostB2.min_corner().y(),
                                boostB2.max_corner().x(), boostB2.max_corner().y());
                    currArea += viaBox2.width() * viaBox2.length() / 2;
                    break;
                  }
                } else if (connFig2->typeId() == drcPatchWire) {
                  auto obj2 = static_cast<drPatchWire*>(connFig2);
                  obj2->getOrigin(pt2);
                  if (pt2 == psEp) {
                    viaBox2.set(boostB2.min_corner().x(), boostB2.min_corner().y(),
                                boostB2.max_corner().x(), boostB2.max_corner().y());
                    //currArea += viaBox2.width() * viaBox2.length() / 2;
                    currArea += viaBox2.width() * viaBox2.length(); // patch wire no need / 2
                    break;
                  }
                }
              }
            }
            // psBp is outside
            if ((!getRouteBox().contains(psBp)) && bp == psEp) {
              // calc area
              obj->getStyle(segStyle);
              currArea += (abs(psEp.x() - psBp.x()) + abs(psEp.y() - psBp.y())) * segStyle.getWidth();
              results2.clear();
              queryBox2.set(psEp, psEp);
              workerRegionQuery.query(queryBox2, lNum, results2);
              for (auto &[boostB2, connFig2]: results) {
                if (connFig2->getNet() != net) {
                  continue;
                }
                //if (connFig2->typeId() == drcPathSeg) {
                //  auto obj2 = static_cast<drPathSeg*>(connFig2);
                //  obj2->getPoints(psBp2, psEp2);
                //  if (psBp2 == psBp && psEp2 == psEp) {
                //    continue;
                //  }
                //  obj2->getStyle(segStyle2);
                //  currArea += (abs(psEp2.x() - psBp2.x()) + abs(psEp2.y() - psBp2.y())) * segStyle2.getWidth();
                //}
                if (connFig2->typeId() == drcVia) {
                  auto obj2 = static_cast<drVia*>(connFig2);
                  obj2->getOrigin(pt2);
                  if (pt2 == psBp) {
                    viaBox2.set(boostB2.min_corner().x(), boostB2.min_corner().y(),
                                boostB2.max_corner().x(), boostB2.max_corner().y());
                    currArea += viaBox2.width() * viaBox2.length() / 2;
                    break;
                  }
                } else if (connFig2->typeId() == drcPatchWire) {
                  auto obj2 = static_cast<drPatchWire*>(connFig2);
                  obj2->getOrigin(pt2);
                  if (pt2 == psBp) {
                    viaBox2.set(boostB2.min_corner().x(), boostB2.min_corner().y(),
                                boostB2.max_corner().x(), boostB2.max_corner().y());
                    //currArea += viaBox2.width() * viaBox2.length() / 2;
                    currArea += viaBox2.width() * viaBox2.length();
                    break;
                  }
                }
              }
            }
          }
        }
        ap->setBeginArea(currArea);
      }
    }
  }
}

void FlexDRWorker::initNets() {
  set<frNet*, frBlockObjectComp>                                      nets;
  map<frNet*, vector<unique_ptr<drConnFig> >, frBlockObjectComp>      netRouteObjs;
  map<frNet*, vector<unique_ptr<drConnFig> >, frBlockObjectComp>      netExtObjs;
  map<frNet*, vector<frRect>, frBlockObjectComp>                      netOrigGuides;
  // get lock
  initNetObjs(nets, netRouteObjs, netExtObjs, netOrigGuides);
  // release lock
  if (isInitDR()) {
    buildInitialSubnets(nets, netRouteObjs, netExtObjs, netOrigGuides);
  } else {
    // find inteTerm/terms using netRouteObjs;
    buildRepairSubnets(nets, netRouteObjs, netExtObjs, netOrigGuides);
  }
  initNets_regionQuery();
  initNets_numPinsIn();
  // here because region query is needed
  if (ENABLE_BOUNDARY_MAR_FIX) {
    initNets_boundaryArea();
  }
}

void FlexDRWorker::initFixedObjs() {
  const auto& extBox = getExtBox();
  box_t queryBox(point_t(extBox.left(), extBox.bottom()), point_t(extBox.right(), extBox.top()));
  set<frBlockObject*> seen;
  for (auto layer = getTech()->getBottomLayerNum(); layer <= getTech()->getTopLayerNum(); ++layer) {
    vector<rq_rptr_value_t<frBlockObject>> hits;
    getRegionQuery()->query(queryBox, layer, hits);
    // One object can have several indexed shapes. Keep the first encounter in query order.
    for (const auto& hit : hits) {
      if (seen.find(hit.second) == seen.end()) {
        seen.insert(hit.second);
        fixedObjs.push_back(hit.second);
      }
    }
  }
}

void FlexDRWorker::initMarkers() {
  vector<frMarker*> designMarkers;
  getRegionQuery()->queryMarker(getDrcBox(), designMarkers);
  for (const auto* marker : designMarkers) {
    markers.push_back(*marker);
  }
  setInitNumMarkers(getNumMarkers());
}

void FlexDRWorker::init() {
  prepareWorker(FlexGridGraph::AStarStorage::allocate);
}

void FlexDRWorker::prepareWorker(FlexGridGraph::AStarStorage storage) {
  initMarkers();
  // In a later DRC pass, mode 2 still revisits workers with no markers.
  if (isEnableDRC() && getDRIter() && getInitNumMarkers() == 0 && getRipupMode() != 2) {
    skipRouting = true;
  }
  if (skipRouting) {
    return;
  }

  initFixedObjs();
  initNets();
  buildGridGraph(storage);
  initMazeIdx();
  initMazeCost();
}
