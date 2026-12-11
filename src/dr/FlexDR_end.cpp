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

using namespace std;
using namespace fr;

void FlexDRWorker::endGetModNets(set<frNet*, frBlockObjectComp> &modNets) {
  for (auto &net: nets) {
    if (net->isModified()) {
      modNets.insert(net->getFrNet());
    }
  }
  // Mark every worker subnet of each modified design net for writeback.
  for (auto &net: nets) {
    if (!net->isModified() && modNets.find(net->getFrNet()) != modNets.end()) {
      net->setModified(true);
    }
  }
}

void FlexDRWorker::endRemoveNets_pathSeg(frPathSeg* pathSeg,
                                         set<pair<frPoint, frLayerNum> > &boundPts) {
  frPoint begin, end;
  pathSeg->getPoints(begin, end);
  auto routeBox = getRouteBox();
  auto net = pathSeg->getNet();
  auto regionQuery = getRegionQuery();

  // A segment that just touches the clip keeps its original end style.
  // A cut through its interior exposes a new end with half a layer width of extension.
  auto keepBeforeClip = [&](const frPoint &boundary, bool crossesBoundary) {
    auto outside = make_unique<frPathSeg>(*pathSeg);
    outside->setPoints(begin, boundary);
    if (crossesBoundary) {
      frSegStyle style;
      pathSeg->getStyle(style);
      style.setEndStyle(frEndStyle(frcExtendEndStyle), getTech()->getLayer(pathSeg->getLayerNum())->getWidth() / 2);
      outside->setStyle(style);
    }
    const auto layer = outside->getLayerNum();
    regionQuery->addRoutedSegment(*net, std::move(outside));
    boundPts.insert(make_pair(boundary, layer));
  };
  auto keepAfterClip = [&](const frPoint &boundary, bool crossesBoundary) {
    auto outside = make_unique<frPathSeg>(*pathSeg);
    outside->setPoints(boundary, end);
    if (crossesBoundary) {
      frSegStyle style;
      pathSeg->getStyle(style);
      style.setBeginStyle(frEndStyle(frcExtendEndStyle), getTech()->getLayer(pathSeg->getLayerNum())->getWidth() / 2);
      outside->setStyle(style);
    }
    const auto layer = outside->getLayerNum();
    regionQuery->addRoutedSegment(*net, std::move(outside));
    boundPts.insert(make_pair(boundary, layer));
  };

  // In initial routing a track on the high edge belongs to the adjacent clip.
  // Both passes include endpoints that touch a clip along the wire's direction.
  if (begin.x() == end.x()) {
    const bool ownsTrack = routeBox.left() <= begin.x()
        && (isInitDR() ? begin.x() < routeBox.right() : begin.x() <= routeBox.right());
    if (!ownsTrack || end.y() < routeBox.bottom() || begin.y() > routeBox.top()) {
      return;
    }
    if (begin.y() < routeBox.bottom()) {
      keepBeforeClip({end.x(), routeBox.bottom()}, end.y() > routeBox.bottom());
    }
    if (end.y() > routeBox.top()) {
      keepAfterClip({begin.x(), routeBox.top()}, begin.y() < routeBox.top());
    }
  } else if (begin.y() == end.y()) {
    const bool ownsTrack = routeBox.bottom() <= begin.y()
        && (isInitDR() ? begin.y() < routeBox.top() : begin.y() <= routeBox.top());
    if (!ownsTrack || end.x() < routeBox.left() || begin.x() > routeBox.right()) {
      return;
    }
    if (begin.x() < routeBox.left()) {
      keepBeforeClip({routeBox.left(), end.y()}, end.x() > routeBox.left());
    }
    if (end.x() > routeBox.right()) {
      keepAfterClip({routeBox.right(), begin.y()}, begin.x() < routeBox.right());
    }
  } else {
    return;
  }
  regionQuery->removeRoutedSegment(*pathSeg);
}

void FlexDRWorker::endRemoveNets_via(frVia* via) {
  //bool enableOutput = true;
  bool enableOutput = false;
  auto gridBBox = getRouteBox();
  auto regionQuery = getRegionQuery();
  frPoint viaPoint;
  via->getOrigin(viaPoint);
  bool condition1 = isInitDR() ? 
                    (viaPoint.x() <  gridBBox.right() && viaPoint.y() <  gridBBox.top()) : 
                    (viaPoint.x() <= gridBBox.right() && viaPoint.y() <= gridBBox.top());
  if (viaPoint.x() >= gridBBox.left() && viaPoint.y() >= gridBBox.bottom() && condition1) {
    regionQuery->removeRoutedVia(*via);
    if (enableOutput) {
      cout <<"delete via in route" <<endl;
    }
  }
}

void FlexDRWorker::endRemoveNets_patchWire(frPatchWire* pwire) {
  //bool enableOutput = true;
  bool enableOutput = false;
  auto gridBBox = getRouteBox();
  auto regionQuery = getRegionQuery();
  frPoint origin;
  pwire->getOrigin(origin);
  bool condition1 = isInitDR() ? 
                    (origin.x() <  gridBBox.right() && origin.y() <  gridBBox.top()) : 
                    (origin.x() <= gridBBox.right() && origin.y() <= gridBBox.top());
  if (origin.x() >= gridBBox.left() && origin.y() >= gridBBox.bottom() && condition1) {
    regionQuery->removeRoutedPatchWire(*pwire);
    if (enableOutput) {
      cout <<"delete pwire in route" <<endl;
    }
  }
}

void FlexDRWorker::endRemoveNets(set<frNet*, frBlockObjectComp> &modNets, 
                                 map<frNet*, set<pair<frPoint, frLayerNum> >, frBlockObjectComp> &boundPts) {
  vector<frBlockObject*> result;
  getRegionQuery()->queryDRObj(getRouteBox(), result);
  for (auto rptr: result) {
    if (rptr->typeId() == frcPathSeg) {
      auto cptr = static_cast<frPathSeg*>(rptr);
      if (cptr->hasNet()) {
        if (modNets.find(cptr->getNet()) != modNets.end()) {
          endRemoveNets_pathSeg(cptr, boundPts[cptr->getNet()]);
        }
      } else {
        cout <<"Error: endRemoveNet hasNet() empty" <<endl;
      }
    } else if (rptr->typeId() == frcVia) {
      auto cptr = static_cast<frVia*>(rptr);
      if (cptr->hasNet()) {
        if (modNets.find(cptr->getNet()) != modNets.end()) {
          endRemoveNets_via(cptr);
        }
      } else {
        cout <<"Error: endRemoveNet hasNet() empty" <<endl;
      }
    } else if (rptr->typeId() == frcPatchWire) {
      auto cptr = static_cast<frPatchWire*>(rptr);
      if (cptr->hasNet()) {
        if (modNets.find(cptr->getNet()) != modNets.end()) {
          endRemoveNets_patchWire(cptr);
        }
      } else {
        cout <<"Error: endRemoveNet hasNet() empty" <<endl;
      }
    } else {
      cout <<"Error: endRemoveNets unsupported type" <<endl;
    }
  }
}

void FlexDRWorker::endAddNets_pathSeg(drPathSeg* pathSeg) {
  auto net = pathSeg->getNet()->getFrNet();
  getRegionQuery()->addRoutedSegment(*net, make_unique<frPathSeg>(*pathSeg));
}

void FlexDRWorker::endAddNets_via(drVia* via) {
  auto net = via->getNet()->getFrNet();
  getRegionQuery()->addRoutedVia(*net, make_unique<frVia>(*via));
}

void FlexDRWorker::endAddNets_patchWire(drPatchWire* pwire) {
  auto net = pwire->getNet()->getFrNet();
  getRegionQuery()->addRoutedPatchWire(*net, make_unique<frPatchWire>(*pwire));
}

void FlexDRWorker::endAddNets_merge(frNet* net, set<pair<frPoint, frLayerNum> > &boundPts) {
  vector<rq_rptr_value_t<frBlockObject> > result;
  vector<frBlockObject*> drObjs;
  vector<frPathSeg*> horzPathSegs;
  vector<frPathSeg*> vertPathSegs;
  bool hasPatchMetal = false;
  auto regionQuery = getRegionQuery();
  for (auto &[pt, lNum]: boundPts) {
    hasPatchMetal = false;
    bool skip = false;
    result.clear();
    regionQuery->query(frBox(pt, pt), lNum, result);
    for (auto &[bx, obj]: result) {
      if (obj->typeId() == frcInstTerm) {
        auto instTerm = static_cast<frInstTerm*>(obj);
        if (instTerm->getNet() == net) {
          skip = true;
          break;
        }
      } else if (obj->typeId() == frcTerm) {
        auto term = static_cast<frTerm*>(obj);
        if (term->getNet() == net) {
          skip = true;
          break;
        }
      }
    }
    // always merge offGrid boundary points
    frCoord manuGrid = getDesign()->getTech()->getManufacturingGrid();
    if (pt.x() % manuGrid || pt.y() % manuGrid) {
      skip = false;
    }

    if (skip) {
      continue;
    }
    // get all drObjs
    drObjs.clear();
    horzPathSegs.clear();
    vertPathSegs.clear();
    regionQuery->queryDRObj(frBox(pt, pt), lNum, drObjs);
    for (auto &obj: drObjs) {
      if (obj->typeId() == frcPathSeg) {
        auto ps = static_cast<frPathSeg*>(obj);
        if (!(ps->getNet() == net)) {
          continue;
        }
        frPoint bp, ep;
        ps->getPoints(bp, ep);
        if (bp == pt || ep == pt) {
          // vertical
          if (bp.x() == ep.x()) {
            vertPathSegs.push_back(ps);
          // horizontal
          } else {
            horzPathSegs.push_back(ps);
          }
        }
      } else if (obj->typeId() == frcPatchWire) {
        auto pwire = static_cast<frPatchWire*>(obj);
        if (!(pwire->getNet() == net)) {
          continue;
        }
        frPoint bp;
        pwire->getOrigin(bp);
        if (bp == pt) {
          hasPatchMetal = true;
          break;
        }
      }
    }
    // merge horz pathseg
    if ((int)horzPathSegs.size() == 2 && vertPathSegs.empty() && !hasPatchMetal) {
      auto segment = make_unique<frPathSeg>(*horzPathSegs[0]);
      auto rptr = segment.get();
      frPoint bp1, ep1, bp2, ep2;
      horzPathSegs[0]->getPoints(bp1, ep1);
      horzPathSegs[1]->getPoints(bp2, ep2);
      frPoint bp(min(bp1.x(), bp2.x()), bp1.y());
      frPoint ep(max(ep1.x(), ep2.x()), ep1.y());
      rptr->setPoints(bp, ep);

      frSegStyle style, style_1;
      horzPathSegs[0]->getStyle(style);
      horzPathSegs[1]->getStyle(style_1);
      if (bp1.x() < bp2.x()) {
        style.setEndStyle(style_1.getEndStyle(), style_1.getEndExt());
      } else {
        style.setBeginStyle(style_1.getBeginStyle(), style_1.getBeginExt());
      }
      rptr->setStyle(style);
      
      regionQuery->unindexRoutedSegment(*horzPathSegs[0]);
      regionQuery->unindexRoutedSegment(*horzPathSegs[1]);
      net->removeShape(horzPathSegs[0]);
      net->removeShape(horzPathSegs[1]);

      regionQuery->addRoutedSegment(*net, std::move(segment));
    }
    if ((int)vertPathSegs.size() == 2 && horzPathSegs.empty() && !hasPatchMetal) {
      auto segment = make_unique<frPathSeg>(*vertPathSegs[0]);
      auto rptr = segment.get();
      frPoint bp1, ep1, bp2, ep2;
      vertPathSegs[0]->getPoints(bp1, ep1);
      vertPathSegs[1]->getPoints(bp2, ep2);
      frPoint bp(bp1.x(), min(bp1.y(), bp2.y()));
      frPoint ep(ep1.x(), max(ep1.y(), ep2.y()));
      rptr->setPoints(bp, ep);

      frSegStyle style, style_1;
      vertPathSegs[0]->getStyle(style);
      vertPathSegs[1]->getStyle(style_1);
      if (bp1.y() < bp2.y()) {
        style.setEndStyle(style_1.getEndStyle(), style_1.getEndExt());
      } else {
        style.setBeginStyle(style_1.getBeginStyle(), style_1.getBeginExt());
      }
      rptr->setStyle(style);
      
      regionQuery->unindexRoutedSegment(*vertPathSegs[0]);
      regionQuery->unindexRoutedSegment(*vertPathSegs[1]);
      net->removeShape(vertPathSegs[0]);
      net->removeShape(vertPathSegs[1]);

      regionQuery->addRoutedSegment(*net, std::move(segment));
    }
  }
}

void FlexDRWorker::endAddNets(map<frNet*, set<pair<frPoint, frLayerNum> >, frBlockObjectComp> &boundPts) {
  for (auto &subnet: nets) {
    if (!subnet->isModified()) {
      continue;
    }
    for (auto &connFig: subnet->getBestRouteConnFigs()) {
      if (connFig->typeId() == drcPathSeg) {
        endAddNets_pathSeg(static_cast<drPathSeg*>(connFig.get()));
      } else if (connFig->typeId() == drcVia) {
        endAddNets_via(static_cast<drVia*>(connFig.get()));
      } else if (connFig->typeId() == drcPatchWire) {
        endAddNets_patchWire(static_cast<drPatchWire*>(connFig.get()));
      } else {
        cout <<"Error: endAddNets unsupported type" <<endl;
      }
    }
  }
  // Merge at clip boundaries after all replacement figures are indexed.
  for (auto &[net, bPts]: boundPts) {
    endAddNets_merge(net, bPts);
  }
}

void FlexDRWorker::endRemoveMarkers() {
  auto regionQuery = getRegionQuery();
  auto topBlock = getDesign()->getTopBlock();
  vector<frMarker*> result;
  regionQuery->queryMarker(getDrcBox(), result);
  for (auto mptr: result) {
    regionQuery->removeMarker(mptr);
    topBlock->removeMarker(mptr);
  }
}

void FlexDRWorker::endAddMarkers() {
  auto regionQuery = getRegionQuery();
  auto topBlock = getDesign()->getTopBlock();
  frBox mBox;
  //for (auto &m: getMarkers()) {
  for (auto &m: getBestMarkers()) {
    m.getBBox(mBox);
    if (getDrcBox().overlaps(mBox)) {
      auto uptr = make_unique<frMarker>(m);
      auto ptr = uptr.get();
      regionQuery->addMarker(ptr);
      topBlock->addMarker(uptr);
    }
  }
}

void FlexDRWorker::cleanup() {
  apSVia.clear();
  fixedObjs.clear();
  fixedObjs.shrink_to_fit();
  planarHistoryMarkers.clear();
  viaHistoryMarkers.clear();
  historyMarkers.clear();
  historyMarkers.shrink_to_fit();
  for (auto &net: getNets()) {
    net->cleanup();
  }
  owner2nets.clear();
  owner2pins.clear();
  gridGraph.cleanup();
  markers.clear();
  markers.shrink_to_fit();
  rq.cleanup();
}

void FlexDRWorker::end() {
  if (skipRouting == true) {
    return;
  }
  // skip if current clip does not have input DRCs
  // ripupMode = 0 must have enableDRC = true in previous iteration
  if (isEnableDRC() && getDRIter() && getRipupMode() != 2 && getInitNumMarkers() == 0) {
    return;
  // do not write back if current clip is worse than input
  } else if (isEnableDRC() && getDRIter() && getRipupMode() == 0 && getBestNumMarkers() > getInitNumMarkers()) {
    //cout <<"skip clip with #init/final = " <<getInitNumMarkers() <<"/" <<getNumMarkers() <<endl;
    return;
  } else if (isEnableDRC() && getDRIter() && getRipupMode() == 1 && getInitNumMarkers() && getBestNumMarkers() > 5 * getInitNumMarkers()) {
    return;
  } else if (isEnableDRC() && getDRIter() && getRipupMode() == 2 && /*getInitNumMarkers() &&*/ getBestNumMarkers() > 2 * getInitNumMarkers()) {
    return;
  }

  set<frNet*, frBlockObjectComp> modifiedDesignNets;
  endGetModNets(modifiedDesignNets);
  map<frNet*, set<pair<frPoint, frLayerNum> >, frBlockObjectComp> boundaryPoints;
  endRemoveNets(modifiedDesignNets, boundaryPoints);
  endAddNets(boundaryPoints);
  if (isEnableDRC()) {
    endRemoveMarkers();
    endAddMarkers();
  }
}

int FlexDRWorker::getNumQuickMarkers() {
  int totNum = 0;
  for (auto &net: nets) {
    totNum += net->getNumMarkers();
  }
  return totNum;
}
