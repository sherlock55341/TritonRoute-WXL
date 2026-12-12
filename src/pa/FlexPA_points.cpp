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

void FlexPA::prepPoint_pin_mergePinShapes(vector<gtl::polygon_90_set_data<frCoord> > &pinShapes, frPin* pin, frInstTerm* instTerm, bool isShrink) {
  frInst* inst = nullptr;
  if (instTerm) {
    inst = instTerm->getInst();
  }

  frTransform xform;
  if (inst) {
    inst->getUpdatedXform(xform);
  }

  vector<frCoord> layerWidths;
  if (isShrink) {
    layerWidths.resize(getDesign()->getTech()->getLayers().size(), 0);
    for (int i = 0; i < int(layerWidths.size()); i++) {
      layerWidths[i] = getDesign()->getTech()->getLayer(i)->getWidth();
    }
  }

  pinShapes.clear();
  pinShapes.resize(getDesign()->getTech()->getLayers().size());
  for (auto &shape: pin->getFigs()) {
    if (shape->typeId() == frcRect) {
      auto obj = static_cast<frRect*>(shape.get());
      auto layerNum = obj->getLayerNum();
      if (getDesign()->getTech()->getLayer(layerNum)->getType() != frLayerTypeEnum::ROUTING) {
        continue;
      }
      frBox box;
      obj->getBBox(box);
      box.transform(xform);
      gtl::rectangle_data<frCoord> rect(box.left(), box.bottom(), box.right(), box.top());
      if (isShrink) {
        if (getDesign()->getTech()->getLayer(layerNum)->getDir() == frcHorzPrefRoutingDir) {
          gtl::shrink(rect, gtl::VERTICAL, layerWidths[layerNum] / 2);
        } else if (getDesign()->getTech()->getLayer(layerNum)->getDir() == frcVertPrefRoutingDir) {
          gtl::shrink(rect, gtl::HORIZONTAL, layerWidths[layerNum] / 2);
        }
      }
      using namespace boost::polygon::operators;
      pinShapes[layerNum] += rect;
    } else if (shape->typeId() == frcPolygon) {
      auto obj = static_cast<frPolygon*>(shape.get());
      auto layerNum = obj->getLayerNum();
      vector<gtl::point_data<frCoord> > points;
      // must be copied pts
      for (auto pt: obj->getPoints()) {
        pt.transform(xform);
        points.push_back(gtl::point_data<frCoord>(pt.x(), pt.y()));
      }
      gtl::polygon_90_data<frCoord> poly;
      poly.set(points.begin(), points.end());
      using namespace boost::polygon::operators;
      pinShapes[layerNum] += poly;
    } else {
      cout <<"Error: FlexPA mergePinShapes unsupported shape" <<endl;
      exit(1);
    }
  }
}

void FlexPA::prepPoint_pin_genPoints_rect_genGrid(map<frCoord, int> &coords, const map<frCoord, int> &trackCoords,
                                                  frCoord low, frCoord high) {
  for (auto it = trackCoords.lower_bound(low); it != trackCoords.end(); it++) {
    auto &[coord, cost] = *it;
    if (coord > high) {
      break;
    }
    coords.insert(*it);
  }
}

// will not generate center for wider edge
void FlexPA::prepPoint_pin_genPoints_rect_genCenter(map<frCoord, int> &coords, frLayerNum layerNum, frCoord low, frCoord high) {
  //bool enableOutput = true;
  bool enableOutput = false;
  // if touching two tracks, then no center??
  int cnt = 0;
  for (auto it = coords.lower_bound(low); it != coords.end(); it++) {
    auto &[c1, c2] = *it;
    if (c1 > high) {
      break;
    }
    if (c2 == 0) {
      cnt++;
    }
  }
  if (cnt >= 2) {
    return;
  }
  //if (high - low > 3 * (frCoord)(getDesign()->getTech()->getLayer(layerNum)->getWidth())) {
  //  return;
  //}

  frCoord manuGrid = getDesign()->getTech()->getManufacturingGrid();
  frCoord coord = (low + high) / 2 / manuGrid * manuGrid;
  auto it = coords.find(coord);
  if (it == coords.end()) {
    if (enableOutput) {
      double dbu = getDesign()->getTopBlock()->getDBUPerUU();
      cout <<"gen center pt@ " << coord / dbu <<endl;
    }
    coords.insert(make_pair(coord, 2));
  } else {
    coords[coord] = std::min(coords[coord], 2);
  }
}

void FlexPA::prepPoint_pin_genPoints_rect_ap_helper(vector<unique_ptr<frAccessPoint> > &aps, set<pair<frPoint, frLayerNum> > &apset,
                                                    const gtl::rectangle_data<frCoord> &maxrect, frCoord x, frCoord y,
                                                    frLayerNum layerNum, bool allowPlanar, bool allowVia,
                                                    int lowCost, int highCost) {
  gtl::point_data<frCoord> pt(x, y);
  if (!gtl::contains(maxrect, pt)) {
    return;
  }
  frPoint fpt(x, y);
  if (apset.find(make_pair(fpt, layerNum)) != apset.end()) {
    return;
  }
  auto ap = make_unique<frAccessPoint>();
  ap->setPoint(fpt);
  ap->setLayerNum(layerNum);
  if (allowPlanar) {
    auto lowerLayer = getDesign()->getTech()->getLayer(layerNum);
    ap->setAccess(frDirEnum::W, true);
    ap->setAccess(frDirEnum::E, true);
    ap->setAccess(frDirEnum::S, true);
    ap->setAccess(frDirEnum::N, true);
    // rectonly forbid wrongway planar access
    // rightway on grid only forbid off track rightway planar access
    // horz layer
    if (lowerLayer->getDir() == frPrefRoutingDirEnum::frcHorzPrefRoutingDir) {
      if (lowerLayer->getLef58RectOnlyConstraint()) {
        ap->setAccess(frDirEnum::S, false);
        ap->setAccess(frDirEnum::N, false);
      }
      if (lowerLayer->getLef58RightWayOnGridOnlyConstraint() && lowCost != 0) {
        ap->setAccess(frDirEnum::W, false);
        ap->setAccess(frDirEnum::E, false);
      }
    }
    // vert layer
    if (lowerLayer->getDir() == frPrefRoutingDirEnum::frcVertPrefRoutingDir) {
      if (lowerLayer->getLef58RectOnlyConstraint()) {
        ap->setAccess(frDirEnum::W, false);
        ap->setAccess(frDirEnum::E, false);
      }
      if (lowerLayer->getLef58RightWayOnGridOnlyConstraint() && lowCost != 0) {
        ap->setAccess(frDirEnum::S, false);
        ap->setAccess(frDirEnum::N, false);
      }
    }
  } else {
    ap->setAccess(frDirEnum::W, false);
    ap->setAccess(frDirEnum::E, false);
    ap->setAccess(frDirEnum::S, false);
    ap->setAccess(frDirEnum::N, false);
  }
  ap->setAccess(frDirEnum::D, false);
  if (allowVia) {
    // if (layerNum + 1 <= getDesign()->getTech()->getTopLayerNum()) {
      ap->setAccess(frDirEnum::U, true);
      //cout <<"@@@set U valid, check " <<ap->hasAccess(frDirEnum::U) <<endl;
    // }
  } else {
    ap->setAccess(frDirEnum::U, false);
  }
  ap->setType((frAccessPointEnum)lowCost, true);
  ap->setType((frAccessPointEnum)highCost, false);
  aps.push_back(std::move(ap));
  apset.insert(make_pair(fpt, layerNum));
}

void FlexPA::prepPoint_pin_genPoints_rect_ap(vector<unique_ptr<frAccessPoint> > &aps, set<pair<frPoint, frLayerNum> > &apset,
                                             const gtl::rectangle_data<frCoord> &rect,
                                             frLayerNum layerNum, bool allowPlanar, bool allowVia, bool isLayer1Horz,
                                             const map<frCoord, int> &xCoords, const map<frCoord, int> &yCoords,
                                             int lowerType, int upperType) {
  // build points;
  for (auto &[xCoord, costX]: xCoords) {
    for (auto &[yCoord, costY]: yCoords) {
      // lower full/half/center
      auto &lowCost  = isLayer1Horz    ? costY : costX;
      auto &highCost = (!isLayer1Horz) ? costY : costX;
      if (lowCost == lowerType && highCost == upperType) {
        prepPoint_pin_genPoints_rect_ap_helper(aps, apset, rect, xCoord, yCoord, layerNum, allowPlanar, allowVia, lowCost, highCost);
      }
    }
  }
}

void FlexPA::prepPoint_pin_genPoints_rect_genEnc(map<frCoord, int> &coords, const gtl::rectangle_data<frCoord> &rect,
                                                 frLayerNum layerNum, bool isCurrLayerHorz) {
  auto rectWidth  = gtl::delta(rect, gtl::HORIZONTAL);
  auto rectHeight = gtl::delta(rect, gtl::VERTICAL);
  int maxNumViaTrial = 2;
  if (layerNum + 1 > getDesign()->getTech()->getTopLayerNum()) {
    return;
  }
  // hardcode first two single vias
  vector<frViaDef*> viaDefs;
  int cnt = 0;
  for (auto &[tup, via]: layerNum2ViaDefs[layerNum + 1][1]) {
    viaDefs.push_back(via);
    cnt++;
    if (cnt >= maxNumViaTrial) {
      break;
    }
  }
  frBox box;
  for (auto &viaDef: viaDefs) {
    frVia via(viaDef);
    via.getLayer1BBox(box);
    auto viaWidth  = box.right() - box.left();
    auto viaHeight = box.top()   - box.bottom();
    if (viaWidth > rectWidth || viaHeight > rectHeight) {
      //cout <<"@@@" <<viaDef->getName() <<" rect " <<rectWidth <<" " <<rectHeight <<" via " <<viaWidth <<" " <<viaHeight <<endl;
      continue;
    }
    if (isCurrLayerHorz) {
      auto coord = gtl::yh(rect) - (box.top() - 0);
      auto it = coords.find(coord);
      if (it == coords.end()) {
        //cout << coord / 2000.0 <<endl;
        coords.insert(make_pair(coord, 3));
      } else {
        coords[coord] = std::min(coords[coord], 3);
      }
      coord = gtl::yl(rect) + (0 - box.bottom());
      it = coords.find(coord);
      if (it == coords.end()) {
        //cout << coord / 2000.0 <<endl;
        coords.insert(make_pair(coord, 3));
      } else {
        coords[coord] = std::min(coords[coord], 3);
      }
    } else {
      auto coord = gtl::xh(rect) - (box.right() - 0);
      auto it = coords.find(coord);
      if (it == coords.end()) {
        //cout << coord / 2000.0 <<endl;
        coords.insert(make_pair(coord, 3));
      } else {
        coords[coord] = std::min(coords[coord], 3);
      }
      coord = gtl::xl(rect) + (0 - box.left());
      it = coords.find(coord);
      if (it == coords.end()) {
        //cout << coord / 2000.0 <<endl;
        coords.insert(make_pair(coord, 3));
      } else {
        coords[coord] = std::min(coords[coord], 3);
      }
    }
  }
}
void FlexPA::prepPoint_pin_genPoints_rect(vector<unique_ptr<frAccessPoint> > &aps, set<pair<frPoint, frLayerNum> > &apset,
                                          const gtl::rectangle_data<frCoord> &rect,
                                          frLayerNum layerNum, bool allowPlanar, bool allowVia, int lowerType, int upperType, bool isMacroCellPin) {
  if (std::min(gtl::delta(rect, gtl::HORIZONTAL), gtl::delta(rect, gtl::VERTICAL)) <
      getDesign()->getTech()->getLayer(layerNum)->getMinWidth()) {
    return;
  }
  frLayerNum secondLayerNum = 0;
  if (layerNum + 2 <= getDesign()->getTech()->getTopLayerNum()) {
    secondLayerNum = layerNum + 2;
  } else if (layerNum - 2 >= getDesign()->getTech()->getBottomLayerNum()) {
    secondLayerNum = layerNum - 2;
  } else {
    cout <<"Error: prepPoint_pin_genPoints_rect cannot find secondLayerNum" <<endl;
    exit(1);
  }
  auto &layer1TrackCoords = trackCoords[layerNum];
  auto &layer2TrackCoords = trackCoords[secondLayerNum];
  bool isLayer1Horz = (getDesign()->getTech()->getLayer(layerNum)->getDir() == frPrefRoutingDirEnum::frcHorzPrefRoutingDir);

  map<frCoord, int> xCoords;
  map<frCoord, int> yCoords;

  bool useCenterLine = false;
  if (isMacroCellPin) {
    auto rectDir = gtl::guess_orientation(rect);
    if ((rectDir == gtl::HORIZONTAL && isLayer1Horz) ||
        (rectDir == gtl::VERTICAL && !isLayer1Horz)) {
      auto layerWidth = getDesign()->getTech()->getLayer(layerNum)->getWidth();
      if ((rectDir == gtl::HORIZONTAL && gtl::delta(rect, gtl::VERTICAL) < 2 * layerWidth) ||
          (rectDir == gtl::VERTICAL && gtl::delta(rect, gtl::HORIZONTAL) < 2 * layerWidth)) {
        useCenterLine = true;
      }
    }
  }

  // gen all full/half grid coords
  if (!isMacroCellPin || !useCenterLine) {
    if (isLayer1Horz) {
      prepPoint_pin_genPoints_rect_genGrid(yCoords, layer1TrackCoords, gtl::yl(rect), gtl::yh(rect));
      prepPoint_pin_genPoints_rect_genGrid(xCoords, layer2TrackCoords, gtl::xl(rect), gtl::xh(rect));
      if (lowerType >= 2) {
        prepPoint_pin_genPoints_rect_genCenter(yCoords, layerNum, gtl::yl(rect), gtl::yh(rect));
      }
      if (lowerType >= 3) {
        prepPoint_pin_genPoints_rect_genEnc(yCoords, rect, layerNum, isLayer1Horz);
      }
      if (upperType >= 2) {
        prepPoint_pin_genPoints_rect_genCenter(xCoords, layerNum, gtl::xl(rect), gtl::xh(rect));
      }
      if (upperType >= 3) {
        prepPoint_pin_genPoints_rect_genEnc(xCoords, rect, layerNum, !isLayer1Horz);
      }
    } else {
      prepPoint_pin_genPoints_rect_genGrid(xCoords, layer1TrackCoords, gtl::xl(rect), gtl::xh(rect));
      prepPoint_pin_genPoints_rect_genGrid(yCoords, layer2TrackCoords, gtl::yl(rect), gtl::yh(rect));
      if (lowerType >= 2) {
        prepPoint_pin_genPoints_rect_genCenter(xCoords, layerNum, gtl::xl(rect), gtl::xh(rect));
      }
      if (lowerType >= 3) {
        prepPoint_pin_genPoints_rect_genEnc(xCoords, rect, layerNum, isLayer1Horz);
      }
      if (upperType >= 2) {
        prepPoint_pin_genPoints_rect_genCenter(yCoords, layerNum, gtl::yl(rect), gtl::yh(rect));
      }
      if (upperType >= 3) {
        prepPoint_pin_genPoints_rect_genEnc(yCoords, rect, layerNum, !isLayer1Horz);
      }
    }
  } else {
    if (isLayer1Horz) {
      lowerType = 0;
      prepPoint_pin_genPoints_rect_genGrid(xCoords, layer2TrackCoords, gtl::xl(rect), gtl::xh(rect));
      if (upperType >= 2) {
        prepPoint_pin_genPoints_rect_genCenter(xCoords, layerNum, gtl::xl(rect), gtl::xh(rect));
      }
      if (upperType >= 3) {
        prepPoint_pin_genPoints_rect_genEnc(xCoords, rect, layerNum, !isLayer1Horz);
      }
      prepPoint_pin_genPoints_rect_genCenter(yCoords, layerNum, gtl::yl(rect), gtl::yh(rect));
      for (auto &[yCoord, cost]: yCoords) {
        yCoords[yCoord] = 0;
      }
    } else {
      // prepPoint_pin_genPoints_rect_genGrid(xCoords, layer1TrackCoords, gtl::xl(rect), gtl::xh(rect));
      prepPoint_pin_genPoints_rect_genGrid(yCoords, layer2TrackCoords, gtl::yl(rect), gtl::yh(rect));
      // if (lowerType >= 2) {
      //   prepPoint_pin_genPoints_rect_genCenter(xCoords, layerNum, gtl::xl(rect), gtl::xh(rect));
      // }
      // if (lowerType >= 3) {
      //   prepPoint_pin_genPoints_rect_genEnc(xCoords, rect, layerNum, isLayer1Horz);
      // }
      if (upperType >= 2) {
        prepPoint_pin_genPoints_rect_genCenter(yCoords, layerNum, gtl::yl(rect), gtl::yh(rect));
      }
      if (upperType >= 3) {
        prepPoint_pin_genPoints_rect_genEnc(yCoords, rect, layerNum, !isLayer1Horz);
      }
      prepPoint_pin_genPoints_rect_genCenter(xCoords, layerNum, gtl::xl(rect), gtl::xh(rect));
      for (auto &[xCoord, cost]: xCoords) {
        xCoords[xCoord] = 0;
      }
    }
  }
  prepPoint_pin_genPoints_rect_ap(aps, apset, rect, layerNum, allowPlanar, allowVia,
                                  isLayer1Horz, xCoords, yCoords, lowerType, upperType);
}

void FlexPA::prepPoint_pin_genPoints_layerShapes(vector<unique_ptr<frAccessPoint> > &aps, set<pair<frPoint, frLayerNum> > &apset,
                                                 frPin* pin, frInstTerm* instTerm,
                                                 const gtl::polygon_90_set_data<frCoord> &layerShapes,
                                                 frLayerNum layerNum, bool allowVia, int lowerType, int upperType) {
  //bool enableOutput = false;
  //bool enableOutput = true;
  if (getDesign()->getTech()->getLayer(layerNum)->getType() != frLayerTypeEnum::ROUTING) {
    return;
  }
  const auto cell = pinAccessCell(instTerm);
  const bool allowPlanar = cell != PinAccessCell::standard ||
                           !(isViaInPinLayer(layerNum) || layerNum <= VIA_ACCESS_LAYERNUM);
  // The top-level terminal uses macro pin geometry and permits planar access only.
  const bool isMacroCellPin = cell == PinAccessCell::macro || cell == PinAccessCell::io;
  if (cell == PinAccessCell::io) {
    allowVia = false;
  }
  // lower layer is current layer
  // righway on grid only forbid off track up via access on upper layer
  auto upperLayer = (layerNum + 2 <= getDesign()->getTech()->getTopLayerNum()) ? getDesign()->getTech()->getLayer(layerNum + 2) : nullptr;
  if (!isMacroCellPin && upperLayer && upperLayer->getLef58RightWayOnGridOnlyConstraint() && upperType != 0) {
    return;
  }
  vector<gtl::rectangle_data<frCoord> > maxrects;
  gtl::get_max_rectangles(maxrects, layerShapes);
  for (auto &bboxRect: maxrects) {
    prepPoint_pin_genPoints_rect(aps, apset, bboxRect, layerNum, allowPlanar, allowVia, lowerType, upperType, isMacroCellPin);
  }
}

// filter off-grid coordinate
// lower on-grid 0, upper on-grid 0 = 0
// lower 1/2     1, upper on-grid 0 = 1
// lower center  2, upper on-grid 0 = 2
// lower center  2, upper center  2 = 4
void FlexPA::prepPoint_pin_genPoints(vector<unique_ptr<frAccessPoint> > &aps, set<pair<frPoint, frLayerNum> > &apset,
                                     frPin* pin, frInstTerm *instTerm,
                                     const vector<gtl::polygon_90_set_data<frCoord> > &pinShapes,
                                     int lowerType, int upperType) {
  bool enableOutput = false;
  //bool enableOutput = true;
  // only VIA_ACCESS_LAYERNUM layer can have via access
  bool allowVia = true;
  frLayerNum layerNum = (int)pinShapes.size() - 1;
  for (auto it = pinShapes.rbegin(); it != pinShapes.rend(); it++) {
    if ((layerNum == VIA_ACCESS_LAYERNUM || layerNum == VIA_ACCESS_LAYERNUM + 2) && instTerm != nullptr) {
      allowVia = true;
    } else {
      allowVia = false;
    }
    if (!it->empty() && getDesign()->getTech()->getLayer(layerNum)->getType() == frLayerTypeEnum::ROUTING) {
      //cout <<"via layernum = " <<layerNum <<endl;
      prepPoint_pin_genPoints_layerShapes(aps, apset, pin, instTerm, *it, layerNum, allowVia, lowerType, upperType);
      // allowVia = false;
    }
    layerNum--;
  }
  if (enableOutput) {
    if (aps.empty()) {
      cout <<"Warning: prepPoint_pin_genPoints zero ap" <<endl;
    }
    double dbu = getDesign()->getTopBlock()->getDBUPerUU();
    frPoint pt;
    for (auto &ap: aps) {
      ap->getPoint(pt);
      cout <<"generated ap@(" <<pt.x() / dbu <<", " <<pt.y() / dbu <<") "
           <<getDesign()->getTech()->getLayer(ap->getLayerNum())->getName() <<" , cost="
           <<ap->getCost() <<endl;
    }
  }
}
