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

#include <iostream>
#include <sstream>
#include <chrono>
#include "FlexPA.h"
#include "PinAccessCell.h"
#include "db/infra/frTime.h"
#include "gc/FlexGC.h"
#include <omp.h>

using namespace std;
using namespace fr;

bool FlexPA::prepPoint_pin_checkPoint_planar_ep(frPoint &ep,
                                                const vector<gtl::polygon_90_data<frCoord> > &layerPolys,
                                                const frPoint &bp, frLayerNum layerNum, frDirEnum dir, int stepSizeMultiplier) {
  frCoord x = bp.x();
  frCoord y = bp.y();
  frCoord width = getDesign()->getTech()->getLayer(layerNum)->getWidth();
  frCoord stepSize = stepSizeMultiplier * width;
  switch (dir) {
    case (frDirEnum::W):
      x -= stepSize;
      break;
    case (frDirEnum::E):
      x += stepSize;
      break;
    case (frDirEnum::S):
      y -= stepSize;
      break;
    case (frDirEnum::N):
      y += stepSize;
      break;
    default:
      std::cout << "unexpected direction in getPlanarEP\n";
  }
  ep.set(x, y);
  gtl::point_data<frCoord> pt(x, y);
  bool outside = true;
  for (auto &layerPoly: layerPolys) {
    if (gtl::contains(layerPoly, pt)) {
      outside = false;
      break;
    }
  }

  return outside;
}

void FlexPA::prepPoint_pin_checkPoint_planar(frAccessPoint* ap,
                                             const vector<gtl::polygon_90_data<frCoord> > &layerPolys,
                                             frDirEnum dir,
                                             frPin* pin, frInstTerm* instTerm) {
  frPoint bp, ep;
  ap->getPoint(bp);
  if (!ap->hasAccess(dir)) {
    return;
  }
  const bool isStdCellPin = pinAccessCell(instTerm) == PinAccessCell::standard;
  const bool outside = prepPoint_pin_checkPoint_planar_ep(ep, layerPolys, bp, ap->getLayerNum(), dir);
  if (isStdCellPin && !outside) {
    ap->setAccess(dir, false);
    return;
  }

  auto ps = make_unique<frPathSeg>();
  auto style = getDesign()->getTech()->getLayer(ap->getLayerNum())->getDefaultSegStyle();
  if (dir == frDirEnum::W || dir == frDirEnum::S) {
    ps->setPoints(ep, bp);
    style.setEndStyle(frcTruncateEndStyle, 0);
  } else {
    ps->setPoints(bp, ep);
    style.setBeginStyle(frcTruncateEndStyle, 0);
  }
  ps->setLayerNum(ap->getLayerNum());
  ps->setStyle(style);
  if (instTerm && instTerm->hasNet()) {
    ps->addToNet(instTerm->getNet());
  } else {
    ps->addToPin(pin);
  }

  FlexGCWorker gcWorker(getDesign());
  gcWorker.setIgnoreMinArea();
  frBox extBox(bp.x() - 3000, bp.y() - 3000, bp.x() + 3000, bp.y() + 3000);
  gcWorker.setExtBox(extBox);
  gcWorker.setDrcBox(extBox);
  if (instTerm) {
    gcWorker.setTargetObj(instTerm->getInst());
  } else {
    gcWorker.setTargetObj(pin->getTerm());
  }
  gcWorker.initPA0();
  if (instTerm) {
    if (instTerm->hasNet()) {
      gcWorker.addPAObj(ps.get(), instTerm->getNet());
    } else {
      gcWorker.addPAObj(ps.get(), instTerm);
    }
  } else {
    if (pin->getTerm()->hasNet()) {
      gcWorker.addPAObj(ps.get(), pin->getTerm()->getNet());
    } else {
      gcWorker.addPAObj(ps.get(), pin->getTerm());
    }
  }
  gcWorker.initPA1();
  gcWorker.main();
  gcWorker.end();

  ap->setAccess(dir, gcWorker.getMarkers().empty());
}

void FlexPA::prepPoint_pin_checkPoint_via(frAccessPoint* ap,
                                          const gtl::polygon_90_set_data<frCoord> &polyset,
                                          frDirEnum dir,
                                          frPin* pin, frInstTerm* instTerm) {
  frPoint bp;
  ap->getPoint(bp);
  auto layerNum = ap->getLayerNum();
  //cout <<"@@@mmm" <<endl;
  // skip planar only access
  if (!ap->hasAccess(dir)) {
    //cout <<"no via access, check " <<ap->hasAccess(frDirEnum::U) <<endl;
    return;
  }

  bool viainpin = false;
  if (isViaInPinLayer(layerNum)) {
    viainpin = true;
  } else if (ap->getType(true) == frAccessPointEnum::frcEncOptAP || ap->getType(false) == frAccessPointEnum::frcEncOptAP) {
    viainpin = true;
  }

  int maxNumViaTrial = 2;
  // use std:pair to ensure deterministic behavior
  vector<pair<int, frViaDef*> > viaDefs;
  // hardcode first two single vias
  int cnt = 0;
  for (auto &[tup, viaDef]: layerNum2ViaDefs[layerNum + 1][1]) {
    viaDefs.push_back(make_pair(viaDefs.size(), viaDef));
    cnt++;
    if (cnt >= maxNumViaTrial) {
      break;
    }
  }

  // check if ap is on the left/right boundary of the cell
  bool isLRBound = false;
  if (instTerm) {
    frBox boundaryBBox;
    instTerm->getInst()->getBoundaryBBox(boundaryBBox);
    frCoord width = getDesign()->getTech()->getLayer(layerNum)->getWidth();
    if (bp.x() <= boundaryBBox.left() + 3 * width || bp.x() >= boundaryBBox.right() - 3 * width) {
      isLRBound = true;
    }
  }

  set<tuple<frCoord, int, frViaDef*> > validViaDefs;
  frBox box;

  for (auto &[idx, viaDef]: viaDefs) {
    auto via = make_unique<frVia>(viaDef);
    via->setOrigin(bp);
    via->getLayer1BBox(box);
    gtl::rectangle_data<frCoord> viarect(box.left(), box.bottom(), box.right(), box.top());
    //auto viarectArea = gtl::area(viarect);
    using namespace boost::polygon::operators;
    gtl::polygon_90_set_data<frCoord> intersection = polyset & viarect;
    gtl::rectangle_data<frCoord> intersection_extRect;
    intersection.extents(intersection_extRect);
    frCoord leftExt   = std::max(0,   gtl::xl(intersection_extRect) - gtl::xl(viarect));
    frCoord rightExt  = std::max(0, - gtl::xh(intersection_extRect) + gtl::xh(viarect));
    frCoord bottomExt = std::max(0,   gtl::yl(intersection_extRect) - gtl::yl(viarect));
    frCoord topExt    = std::max(0, - gtl::yh(intersection_extRect) + gtl::yh(viarect));
    // via ranking criteria: max extension distance beyond pin shape
    frCoord maxExt = std::max(std::max(leftExt, rightExt), std::max(bottomExt, topExt));
    // via ranking criteria for boundary pin: max horizontal extension distance beyond pin shape
    if (isLRBound && !viainpin) {
      maxExt = std::max(leftExt, rightExt);
    }
    //cout <<"@@@?????" <<endl;
    if (viainpin && maxExt > 0) {
        continue;
    }
    if (instTerm) {
      frBox boundaryBBox;
      instTerm->getInst()->getBoundaryBBox(boundaryBBox);
      if (!boundaryBBox.contains(box)) {
        continue;
      }
    }

    // avoid layer2BBox outside of cell
    if (instTerm) {
      frBox layer2BBox, boundaryBBox;
      via->getLayer2BBox(layer2BBox);
      instTerm->getInst()->getBoundaryBBox(boundaryBBox);
      if (!boundaryBBox.contains(layer2BBox)) {
        continue;
      }
    }

    //cout <<"@@@start" <<endl;
    if (prepPoint_pin_checkPoint_via_helper(ap, via.get(), pin, instTerm)) {
      //cout <<"@@@clean" <<endl;
      validViaDefs.insert(make_tuple(maxExt, idx, viaDef));
    }
  }
  if (validViaDefs.empty()) {
    ap->setAccess(dir, false);
  }
  for (auto &[area, idx, viaDef]: validViaDefs) {
    ap->addViaDef(viaDef);
  }
}

bool FlexPA::prepPoint_pin_checkPoint_via_helper(frAccessPoint* ap, frVia* via, frPin* pin, frInstTerm* instTerm) {
  frPoint bp;
  ap->getPoint(bp);
  //auto layerNum = ap->getLayerNum();

  if (instTerm && instTerm->hasNet()) {
    via->addToNet(instTerm->getNet());
  } else {
    via->addToPin(pin);
  }

  FlexGCWorker gcWorker(getDesign());
  gcWorker.setIgnoreMinArea();
  frBox extBox(bp.x() - 3000, bp.y() - 3000, bp.x() + 3000, bp.y() + 3000);
  gcWorker.setExtBox(extBox);
  gcWorker.setDrcBox(extBox);
  if (instTerm) {
    gcWorker.setTargetObj(instTerm->getInst());
  } else {
    gcWorker.setTargetObj(pin->getTerm());
  }
  //cout <<flush;
  gcWorker.initPA0();
  if (instTerm) {
    if (instTerm->hasNet()) {
      gcWorker.addPAObj(via, instTerm->getNet());
    } else {
      gcWorker.addPAObj(via, instTerm);
    }
  } else {
    gcWorker.addPAObj(via, pin->getTerm());
  }
  gcWorker.initPA1();
  gcWorker.main();
  gcWorker.end();

  return gcWorker.getMarkers().empty();
}

void FlexPA::prepPoint_pin_checkPoint(frAccessPoint* ap,
                                      const gtl::polygon_90_set_data<frCoord> &polyset,
                                      const vector<gtl::polygon_90_data<frCoord> > &polys,
                                      frPin* pin, frInstTerm* instTerm) {
  prepPoint_pin_checkPoint_planar(ap, polys, frDirEnum::W, pin, instTerm);
  prepPoint_pin_checkPoint_planar(ap, polys, frDirEnum::E, pin, instTerm);
  prepPoint_pin_checkPoint_planar(ap, polys, frDirEnum::S, pin, instTerm);
  prepPoint_pin_checkPoint_planar(ap, polys, frDirEnum::N, pin, instTerm);
  prepPoint_pin_checkPoint_via(ap, polyset, frDirEnum::U, pin, instTerm);
}

void FlexPA::prepPoint_pin_checkPoints(vector<unique_ptr<frAccessPoint> > &aps,
                                       const vector<gtl::polygon_90_set_data<frCoord> > &layerPolysets,
                                       frPin* pin, frInstTerm* instTerm) {
  vector<vector<gtl::polygon_90_data<frCoord> > > layerPolys(layerPolysets.size());
  for (int i = 0; i < (int)layerPolysets.size(); i++) {
    layerPolysets[i].get_polygons(layerPolys[i]);
  }
  for (auto &ap: aps) {
    auto layerNum = ap->getLayerNum();
    frPoint pt;
    ap->getPoint(pt);
    //if (pt.x() == 189.3 * 2000 && pt.y() == 175.7 * 2000) {
    //  ;
    //} else {
    //  continue;
    //}
    prepPoint_pin_checkPoint(ap.get(), layerPolysets[layerNum], layerPolys[layerNum], pin, instTerm);
  }
}
