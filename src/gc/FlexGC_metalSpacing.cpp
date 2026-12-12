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
#include "gc/FlexGC.h"

using namespace std;
using namespace fr;

void FlexGCWorker::myBloat(const gtl::rectangle_data<frCoord> &rect, frCoord val, box_t &box) {
  bg::set<bg::min_corner, 0>(box, gtl::xl(rect) - val);
  bg::set<bg::min_corner, 1>(box, gtl::yl(rect) - val);
  bg::set<bg::max_corner, 0>(box, gtl::xh(rect) + val);
  bg::set<bg::max_corner, 1>(box, gtl::yh(rect) + val);
}

frCoord FlexGCWorker::checkMetalSpacing_getMaxSpcVal(frLayerNum layerNum) {
  frCoord maxSpcVal = 0;
  auto currLayer = getDesign()->getTech()->getLayer(layerNum);
  if (currLayer->hasMinSpacing()) {
    auto con = currLayer->getMinSpacing();
    switch (con->typeId()) {
      case frConstraintTypeEnum::frcSpacingConstraint:
        maxSpcVal = static_cast<frSpacingConstraint*>(con)->getMinSpacing();
        break;
      case frConstraintTypeEnum::frcSpacingTablePrlConstraint:
        maxSpcVal = static_cast<frSpacingTablePrlConstraint*>(con)->findMax();
        break;
      default:
        std::cout << "Warning: Unsupported metSpc rule\n";
    }
  }
  return maxSpcVal;
}

frCoord FlexGCWorker::checkMetalSpacing_prl_getReqSpcVal(gcRect* rect1, gcRect* rect2, frCoord prl/*, bool &hasRoute*/) {
  auto layerNum = rect1->getLayerNum();
  frCoord reqSpcVal = 0;
  auto currLayer = getDesign()->getTech()->getLayer(layerNum);
  bool isObs  = false;
  //bool hasOverrideSpacing = false;
  //bool hasOverrideWidth = false;
  //frCoord overrideSpacingVal = 0;
  auto width1 = rect1->width();
  auto width2 = rect2->width();
  // override width and spacing
  if (rect1->getNet()->getOwner() &&
      (rect1->getNet()->getOwner()->typeId() == frcInstBlockage || rect1->getNet()->getOwner()->typeId() == frcBlockage)) {
    isObs = true;
    if (getDesign()->getTech()->useMinSpacingForObstructions()) {
      width1 = currLayer->getWidth();
    }
    //frBlockage* obs1 = nullptr;
    //if (rect1->getNet()->getOwner()->typeId() == frcInstBlockage) {
    //  obs1 = static_cast<frInstBlockage*>(rect1->getNet()->getOwner())->getBlockage();
    //} else if (rect1->getNet()->getOwner()->typeId() == frcBlockage) {
    //  obs1 = static_cast<frBlockage*>(rect1->getNet()->getOwner());
    //}
    //if (obs1->hasSpacing(rect1->getLayerNum())) {
    //  hasOverrideSpacing = true;
    //  overrideSpacingVal = std::max(overrideSpacingVal, obs1->getSpacing(rect1->getLayerNum()));
    //}
    //if (obs1->hasDesignRuleWidth(rect1->getLayerNum())) {
    //  hasOverrideWidth = true;
    //  width1 = obs1->getDesignRuleWidth(rect1->getLayerNum());
    //}
  }
  if (rect2->getNet()->getOwner() &&
      (rect2->getNet()->getOwner()->typeId() == frcInstBlockage || rect2->getNet()->getOwner()->typeId() == frcBlockage)) {
    isObs = true;
    if (getDesign()->getTech()->useMinSpacingForObstructions()) {
      width2 = currLayer->getWidth();
    }
    //frBlockage* obs1 = nullptr;
    //if (rect2->getNet()->getOwner()->typeId() == frcInstBlockage) {
    //  obs1 = static_cast<frInstBlockage*>(rect2->getNet()->getOwner())->getBlockage();
    //} else if (rect1->getNet()->getOwner()->typeId() == frcBlockage) {
    //  obs1 = static_cast<frBlockage*>(rect2->getNet()->getOwner());
    //}
    //if (obs1->hasSpacing(rect2->getLayerNum())) {
    //  hasOverrideSpacing = true;
    //  overrideSpacingVal = std::max(overrideSpacingVal, obs1->getSpacing(rect2->getLayerNum()));
    //}
    //if (obs1->hasDesignRuleWidth(rect2->getLayerNum())) {
    //  hasOverrideWidth = true;
    //  width2 = obs1->getDesignRuleWidth(rect2->getLayerNum());
    //}
  }
  // check if width is a result of route shape
  // if the width a shape is smaller if only using fixed shape, then it's route shape -- wrong...
  if (currLayer->hasMinSpacing()) {
    auto con = currLayer->getMinSpacing();
    switch (con->typeId()) {
      //case frConstraintTypeEnum::frcSpacingConstraint:
      //  reqSpcVal = static_cast<frSpacingConstraint*>(con)->getMinSpacing();
      //  break;
      case frConstraintTypeEnum::frcSpacingTablePrlConstraint:
        reqSpcVal = static_cast<frSpacingTablePrlConstraint*>(con)->find(std::max(width1, width2), prl);
        // obs override
        //if (isObs) {
        //  if (hasOverrideSpacing) {
        //    reqSpcVal = overrideSpacingVal;
        //  }
        //}
        // same-net override
        if (!isObs && rect1->getNet() == rect2->getNet()) {
          if (currLayer->hasSpacingSamenet()) {
            auto conSamenet = currLayer->getSpacingSamenet();
            if (!conSamenet->hasPGonly()) {
              reqSpcVal = std::max(conSamenet->getMinSpacing(), static_cast<frSpacingTablePrlConstraint*>(con)->findMin());
            } else {
              bool isPG = false;
              auto owner = rect1->getNet()->getOwner();
              if (owner->typeId() == frcNet) {
                if (static_cast<frNet*>(owner)->getType() == frNetEnum::frcPowerNet ||
                    static_cast<frNet*>(owner)->getType() == frNetEnum::frcGroundNet) {
                  isPG = true;
                }
              } else if (owner->typeId() == frcInstTerm) {
                if (static_cast<frInstTerm*>(owner)->getTerm()->getType() == frTermEnum::frcPowerTerm ||
                    static_cast<frInstTerm*>(owner)->getTerm()->getType() == frTermEnum::frcGroundTerm) {
                  isPG = true;
                }
              } else if (owner->typeId() == frcTerm) {
                if (static_cast<frTerm*>(owner)->getType() == frTermEnum::frcPowerTerm ||
                    static_cast<frTerm*>(owner)->getType() == frTermEnum::frcGroundTerm) {
                  isPG = true;
                }
              }
              if (isPG) {
                reqSpcVal = std::max(conSamenet->getMinSpacing(), static_cast<frSpacingTablePrlConstraint*>(con)->findMin());
              }
            }
          }
        }
        break;
      default:
        std::cout << "Warning: Unsupported metSpc rule\n";
    }
  }
  return reqSpcVal;
}

// type: 0 -- check H edge only
// type: 1 -- check V edge only
// type: 2 -- check both
bool FlexGCWorker::checkMetalSpacing_prl_hasPolyEdge(gcRect* rect1, gcRect* rect2, const gtl::rectangle_data<frCoord> &markerRect, int type, frCoord prl) {
  auto layerNum = rect1->getLayerNum();
  auto net1 = rect1->getNet();
  auto net2 = rect2->getNet();
  auto &workerRegionQuery = getWorkerRegionQuery();
  vector<pair<segment_t, gcSegment*> > result;
  box_t queryBox(point_t(gtl::xl(markerRect), gtl::yl(markerRect)),
                 point_t(gtl::xh(markerRect), gtl::yh(markerRect)));
  workerRegionQuery.queryPolygonEdge(queryBox, layerNum, result);
  // whether markerRect edge has true poly edge of either net1 or net2
  bool flagL = false;
  bool flagR = false;
  bool flagB = false;
  bool flagT = false;
  // type == 2 allows zero overlapping
  if (prl <= 0) {
    for (auto &[seg, objPtr]: result) {
      if ((objPtr->getNet() != net1 && objPtr->getNet() != net2)) {
        continue;
      }
      if (objPtr->getDir() == frDirEnum::W && objPtr->low().y() == gtl::yl(markerRect)) {
        flagB = true;
      } else if (objPtr->getDir() == frDirEnum::E && objPtr->low().y() == gtl::yh(markerRect)) {
        flagT = true;
      } else if (objPtr->getDir() == frDirEnum::N && objPtr->low().x() == gtl::xl(markerRect)) { // mod 8/22/19
        flagL = true;
      } else if (objPtr->getDir() == frDirEnum::S && objPtr->low().x() == gtl::xh(markerRect)) { // mod 8/22/19
        flagR = true;
      }
    }
  // type == 0 / 1 requires non-zero overlapping poly edge
  } else {
    for (auto &[seg, objPtr]: result) {
      if ((objPtr->getNet() != net1 && objPtr->getNet() != net2)) {
        continue;
      }
      // allow fake edge if inside markerRect has same dir edge
      if (objPtr->getDir() == frDirEnum::W &&
          (objPtr->low().y() >= gtl::yl(markerRect) && objPtr->low().y() < gtl::yh(markerRect)) &&
          !(objPtr->low().x() <= gtl::xl(markerRect) || objPtr->high().x() >= gtl::xh(markerRect))) {
        flagB = true;
      } else if (objPtr->getDir() == frDirEnum::E &&
                 (objPtr->low().y() > gtl::yl(markerRect) && objPtr->low().y() <= gtl::yh(markerRect)) &&
                 !(objPtr->high().x() <= gtl::xl(markerRect) || objPtr->low().x() >= gtl::xh(markerRect))) {
        flagT = true;
      } else if (objPtr->getDir() == frDirEnum::N &&
                 (objPtr->low().x() >= gtl::xl(markerRect) && objPtr->low().x() < gtl::xh(markerRect)) &&
                 !(objPtr->high().y() <= gtl::yl(markerRect) || objPtr->low().y() >= gtl::yh(markerRect))) {
        flagL = true;
      } else if (objPtr->getDir() == frDirEnum::S &&
                 (objPtr->low().x() > gtl::xl(markerRect) && objPtr->low().x() <= gtl::xh(markerRect)) &&
                 !(objPtr->low().y() <= gtl::yl(markerRect) || objPtr->high().y() >= gtl::yh(markerRect))) {
        flagR = true;
      }
    }
  }

  if (gtl::xl(markerRect) == 1611250 && gtl::yl(markerRect) == 160350 &&
      gtl::xh(markerRect) == 1611360 && gtl::yh(markerRect) == 160380) {
    cout << "@@@ debug @@@: " << flagL << flagR << flagB << flagT << "\n";
  }

  if ((type == 0 || type == 2) && (flagB || flagT)) {
    return true;
  } else if ((type == 1 || type == 2) && (flagL || flagR)) {
    return true;
  } else {
    return false;
  }
}

void FlexGCWorker::checkMetalSpacing_prl(gcRect* rect1, gcRect* rect2, const gtl::rectangle_data<frCoord> &markerRect,
                                     frCoord prl, frCoord distX, frCoord distY) {
  bool enableOutput = printMarker;

  auto layerNum = rect1->getLayerNum();
  auto net1 = rect1->getNet();
  auto net2 = rect2->getNet();
  //bool hasRoute = false;
  auto reqSpcVal = checkMetalSpacing_prl_getReqSpcVal(rect1, rect2, prl);
  bool testflag = false;
  //if (gtl::xl(markerRect) == frCoord(264.01  * 2000) &&
  //    gtl::yl(markerRect) == frCoord(62.72   * 2000) &&
  //    gtl::xh(markerRect) == frCoord(264.445 * 2000) &&
  //    gtl::yh(markerRect) == frCoord(62.87   * 2000)) {
  //  cout <<"@@@0" <<endl;
  //  testflag = true;
  //}
  //if (layerNum == 0 &&
  //    gtl::xl(markerRect) == frCoord(210.370 * 2000) &&
  //    gtl::yl(markerRect) == frCoord( 96.455 * 2000) &&
  //    gtl::xh(markerRect) == frCoord(210.405 * 2000) &&
  //    gtl::yh(markerRect) == frCoord( 96.455 * 2000)) {
  //  cout <<"@@@0" <<endl;
  //  testflag = true;
  //}
  if (gtl::xl(markerRect) == 1611250 && gtl::yl(markerRect) == 160350 &&
      gtl::xh(markerRect) == 1611360 && gtl::yh(markerRect) == 160380) {
    cout << "@@@ debug @@@: here1\n";
  }
  // no violation if fixed shapes
  if (rect1->isFixed() && rect2->isFixed()) {
    if (testflag) {
      cout <<"@@@1" <<endl;
    }
    return;
  }
  if (gtl::xl(markerRect) == 1611250 && gtl::yl(markerRect) == 160350 &&
      gtl::xh(markerRect) == 1611360 && gtl::yh(markerRect) == 160380) {
    cout << "@@@ debug @@@: here2\n";
  }
  // no violation if spacing satisfied
  if (distX * distX + distY * distY >= reqSpcVal * reqSpcVal) {
    if (testflag) {
      cout <<"@@@2 " <<reqSpcVal <<endl;
    }
    return;
  }
  // no violation if no two true polygon edges (prl > 0 requires non-zero true poly edge; prl <= 0 allows zero true poly edge)
  int type = 0;
  if (prl <= 0) {
    type = 2;
  } else {
    if (distX == 0) {
      type = 0;
    } else if (distY == 0) {
      type = 1;
    }
  }
  if (gtl::xl(markerRect) == 1611250 && gtl::yl(markerRect) == 160350 &&
      gtl::xh(markerRect) == 1611360 && gtl::yh(markerRect) == 160380) {
    cout << "@@@ debug @@@: here3\n";
    cout << "  type = " << type << ", prl = " << prl << endl;
  }
  if (!checkMetalSpacing_prl_hasPolyEdge(rect1, rect2, markerRect, type, prl)) {
    if (testflag) {
      cout <<"@@@3" <<endl;
    }
    return;
  }
  // no violation if covered by shapes of the two nets
  // <--> (prl > 0) edge && markerRect should result in non-zero true edge length
  //auto &workerRegionQuery = getWorkerRegionQuery();
  //vector<rq_rptr_value_t<gcRect> > result;
  //box_t queryBox(point_t(gtl::xl(markerRect), gtl::yl(markerRect)),
  //               point_t(gtl::xh(markerRect), gtl::yh(markerRect)));
  //workerRegionQuery.queryMaxRectangle(queryBox, layerNum, result);
  //for (auto &[objBox, objPtr]: result) {
  //  if ((objPtr->getNet() == net1 || objPtr->getNet() == net2) && bg::covered_by(queryBox, objBox)) {
  //    if (testflag) {
  //      cout <<"@@@4" <<endl;
  //    }
  //    return;
  //  }
  //}
  // no violation if bloat width cannot find route shapes
  //{
  //  using namespace boost::polygon::operators;
  //  auto width = std::max(rect1->width(), rect2->width());
  //  auto width = std::max(rect1->width(), rect2->width());
  //  gtl::rectangle_data<frCoord> enlargedMarkerRect(markerRect);
  //  gtl::bloat(enlargedMarkerRect, width);
  //  auto &polys1 = net1->getPolygons(layerNum, false);
  //  auto intersection_polys1 = polys1 & enlargedMarkerRect;
  //  auto &polys2 = net2->getPolygons(layerNum, false);
  //  auto intersection_polys2 = polys2 & enlargedMarkerRect;
  //  if (gtl::empty(intersection_polys1) && gtl::empty(intersection_polys2)) {
  //    if (testflag) {
  //      cout <<"@@@5" <<endl;
  //    }
  //    return;
  //  }
  //}

  if (gtl::xl(markerRect) == 1611250 && gtl::yl(markerRect) == 160350 &&
      gtl::xh(markerRect) == 1611360 && gtl::yh(markerRect) == 160380) {
    cout << "@@@ debug @@@: here4\n";
  }

  // no violation if bloat width cannot find non-fixed route shapes
  bool hasRoute = false;
  if (!hasRoute) {
    // marker enlarged by width
    auto width = rect1->width();
    gtl::rectangle_data<frCoord> enlargedMarkerRect(markerRect);
    gtl::bloat(enlargedMarkerRect, width);
    // widthrect
    gtl::polygon_90_set_data<frCoord> tmpPoly;
    using namespace boost::polygon::operators;
    tmpPoly += enlargedMarkerRect;
    tmpPoly &= *rect1; // tmpPoly now is widthrect
    auto targetArea = gtl::area(tmpPoly);
    // get fixed shapes
    tmpPoly &= net1->getPolygons(layerNum, true);
    if (gtl::area(tmpPoly) < targetArea) {
      hasRoute = true;
    }
  }
  if (!hasRoute) {
    // marker enlarged by width
    auto width = rect2->width();
    gtl::rectangle_data<frCoord> enlargedMarkerRect(markerRect);
    gtl::bloat(enlargedMarkerRect, width);
    // widthrect
    gtl::polygon_90_set_data<frCoord> tmpPoly;
    using namespace boost::polygon::operators;
    tmpPoly += enlargedMarkerRect;
    tmpPoly &= *rect2; // tmpPoly now is widthrect
    auto targetArea = gtl::area(tmpPoly);
    // get fixed shapes
    tmpPoly &= net2->getPolygons(layerNum, true);
    if (gtl::area(tmpPoly) < targetArea) {
      hasRoute = true;
    }
  }
  if (!hasRoute) {
    if (testflag) {
      cout <<"@@@5" <<endl;
    }
    return;
  }

  auto marker = make_unique<frMarker>();
  frBox box(gtl::xl(markerRect), gtl::yl(markerRect), gtl::xh(markerRect), gtl::yh(markerRect));
  marker->setBBox(box);
  marker->setLayerNum(layerNum);
  marker->setConstraint(getDesign()->getTech()->getLayer(layerNum)->getMinSpacing());
  marker->addSrc(net1->getOwner());
  marker->addVictim(net1->getOwner(), make_tuple(rect1->getLayerNum(),
                                                 frBox(gtl::xl(*rect1), gtl::yl(*rect1), gtl::xh(*rect1), gtl::yh(*rect1)),
                                                 rect1->isFixed()));
  marker->addSrc(net2->getOwner());
  marker->addAggressor(net2->getOwner(), make_tuple(rect2->getLayerNum(),
                                                    frBox(gtl::xl(*rect2), gtl::yl(*rect2), gtl::xh(*rect2), gtl::yh(*rect2)),
                                                    rect2->isFixed()));
  if (addMarker(marker)) {
    // true marker
    if (enableOutput) {
      double dbu = getDesign()->getTopBlock()->getDBUPerUU();
      cout <<"MetSpc@(" <<gtl::xl(markerRect) / dbu <<", " <<gtl::yl(markerRect) / dbu <<") ("
                        <<gtl::xh(markerRect) / dbu <<", " <<gtl::yh(markerRect) / dbu <<") "
           <<getDesign()->getTech()->getLayer(layerNum)->getName() <<" ";
      auto owner = net1->getOwner();
      if (owner == nullptr) {
        cout <<"FLOATING";
      } else {
        if (owner->typeId() == frcNet) {
          cout <<static_cast<frNet*>(owner)->getName();
        } else if (owner->typeId() == frcInstTerm) {
          cout <<static_cast<frInstTerm*>(owner)->getInst()->getName() <<"/"
               <<static_cast<frInstTerm*>(owner)->getTerm()->getName();
        } else if (owner->typeId() == frcTerm) {
          cout <<"PIN/" <<static_cast<frTerm*>(owner)->getName();
        } else if (owner->typeId() == frcInstBlockage) {
          cout <<static_cast<frInstBlockage*>(owner)->getInst()->getName() <<"/OBS";
        } else if (owner->typeId() == frcBlockage) {
          cout <<"PIN/OBS";
        } else {
          cout <<"UNKNOWN";
        }
      }
      cout <<" ";
      owner = net2->getOwner();
      if (owner == nullptr) {
        cout <<"FLOATING";
      } else {
        if (owner->typeId() == frcNet) {
          cout <<static_cast<frNet*>(owner)->getName();
        } else if (owner->typeId() == frcInstTerm) {
          cout <<static_cast<frInstTerm*>(owner)->getInst()->getName() <<"/"
               <<static_cast<frInstTerm*>(owner)->getTerm()->getName();
        } else if (owner->typeId() == frcTerm) {
          cout <<"PIN/" <<static_cast<frTerm*>(owner)->getName();
        } else if (owner->typeId() == frcInstBlockage) {
          cout <<static_cast<frInstBlockage*>(owner)->getInst()->getName() <<"/OBS";
        } else if (owner->typeId() == frcBlockage) {
          cout <<"PIN/OBS";
        } else {
          cout <<"UNKNOWN";
        }
      }
      cout <<endl;
    }
  }
}

bool FlexGCWorker::checkMetalSpacing_short_skipOBSPin(gcRect* rect1, gcRect* rect2, const gtl::rectangle_data<frCoord> &markerRect) {
  bool isRect1Obs = false;
  bool isRect2Obs = false;
  if (rect1->getNet()->getOwner() &&
      (rect1->getNet()->getOwner()->typeId() == frcInstBlockage ||
       rect1->getNet()->getOwner()->typeId() == frcBlockage)) {
    isRect1Obs = true;
  }
  if (rect2->getNet()->getOwner() &&
      (rect2->getNet()->getOwner()->typeId() == frcInstBlockage ||
       rect2->getNet()->getOwner()->typeId() == frcBlockage)) {
    isRect2Obs = true;
  }
  if (!isRect1Obs && !isRect2Obs) {
    return false;
  }
  if (isRect1Obs && isRect2Obs) {
    return false;
  }
  // always make obs to be rect2
  if (isRect1Obs) {
    std::swap(rect1, rect2);
  }
  // now rect is not obs, rect2 is obs
  auto layerNum = rect1->getLayerNum();
  auto net1 = rect1->getNet();

  // check if markerRect is covered by fixed shapes of net1
  auto &polys1 = net1->getPolygons(layerNum, true);
  vector<gtl::rectangle_data<frCoord> > rects;
  gtl::get_max_rectangles(rects, polys1);
  for (auto &rect: rects) {
    if (gtl::contains(rect, markerRect)) {
      return true;
    }
  }
  return false;
}

void FlexGCWorker::checkMetalSpacing_short(gcRect* rect1, gcRect* rect2, const gtl::rectangle_data<frCoord> &markerRect) {
  bool enableOutput = printMarker;

  auto layerNum = rect1->getLayerNum();
  auto net1 = rect1->getNet();
  auto net2 = rect2->getNet();
  bool testflag = false;
  //bool testflag = true;
  //if (layerNum == 0 &&
  //    gtl::xl(markerRect) == frCoord(335.955 * 2000) &&
  //    gtl::yl(markerRect) == frCoord(134.500 * 2000) &&
  //    gtl::xh(markerRect) == frCoord(336.005 * 2000) &&
  //    gtl::yh(markerRect) == frCoord(134.545 * 2000)) {
  //  testflag = true;
  //  cout <<"@@@0" <<endl;
  //}
  //210.09, 88.89 ) ( 210.145, 88.945
  //if (layerNum == 0 &&
  //    gtl::xl(markerRect) == frCoord(210.090 * 2000) &&
  //    gtl::yl(markerRect) == frCoord( 88.890 * 2000) &&
  //    gtl::xh(markerRect) == frCoord(210.145 * 2000) &&
  //    gtl::yh(markerRect) == frCoord( 88.945 * 2000)) {
  //  testflag = true;
  //  cout <<"@@@0" <<endl;
  //}
  /// skip fixed shape
  if (rect1->isFixed() && rect2->isFixed()) {
    if (testflag) {
      cout <<"@@@1" <<endl;
    }
    return;
  }
  // skip obs overlaps with pin
  if (checkMetalSpacing_short_skipOBSPin(rect1, rect2, markerRect)) {
    return;
  }

  // skip if marker area does not have route shape, must exclude touching
  {
    // bloat marker by minimum coord if zero
    gtl::rectangle_data<frCoord> bloatMarkerRect(markerRect);
    if (gtl::delta(markerRect, gtl::HORIZONTAL) == 0) {
      gtl::bloat(bloatMarkerRect, gtl::HORIZONTAL, 1);
    }
    if (gtl::delta(markerRect, gtl::VERTICAL) == 0) {
      gtl::bloat(bloatMarkerRect, gtl::VERTICAL, 1);
    }
    using namespace boost::polygon::operators;
    auto &polys1 = net1->getPolygons(layerNum, false);
    auto intersection_polys1 = polys1 & bloatMarkerRect;
    auto &polys2 = net2->getPolygons(layerNum, false);
    auto intersection_polys2 = polys2 & bloatMarkerRect;
    if (gtl::empty(intersection_polys1) && gtl::empty(intersection_polys2)) {
      if (testflag) {
        cout <<"@@@2" <<endl;
      }
      return;
    }
  }
  // skip same-net sufficient metal
  if (net1 == net2) {
    // skip if good
    auto minWidth = getDesign()->getTech()->getLayer(layerNum)->getMinWidth();
    auto xLen = gtl::delta(markerRect, gtl::HORIZONTAL);
    auto yLen = gtl::delta(markerRect, gtl::VERTICAL);
    if (xLen * xLen + yLen * yLen >= minWidth * minWidth) {
      if (testflag) {
        cout <<"@@@3" <<endl;
      }
      return;
    }
    // skip if rect < minwidth
    if ((gtl::delta(*rect1, gtl::HORIZONTAL) < minWidth || gtl::delta(*rect1, gtl::VERTICAL) < minWidth) ||
        (gtl::delta(*rect2, gtl::HORIZONTAL) < minWidth || gtl::delta(*rect2, gtl::VERTICAL) < minWidth)) {
      if (testflag) {
        cout <<"@@@4" <<endl;
      }
      return;
    }
    // query third object that can bridge rect1 and rect2 in bloated marker area
    gtl::point_data<frCoord> centerPt;
    gtl::center(centerPt, markerRect);
    gtl::rectangle_data<frCoord> bloatMarkerRect(centerPt.x(), centerPt.y(), centerPt.x(), centerPt.y());
    box_t queryBox;
    myBloat(bloatMarkerRect, minWidth, queryBox);

    auto &workerRegionQuery = getWorkerRegionQuery();
    vector<rq_rptr_value_t<gcRect> > result;
    workerRegionQuery.queryMaxRectangle(queryBox, layerNum, result);
    //cout <<"3rd obj" <<endl;
    for (auto &[objBox, objPtr]: result) {
      if (objPtr == rect1 || objPtr == rect2) {
        continue;
      }
      if (objPtr->getNet() != net1) {
        continue;
      }
      if (!gtl::contains(*objPtr, markerRect)) {
        continue;
      }
      if (gtl::delta(*objPtr, gtl::HORIZONTAL) < minWidth || gtl::delta(*objPtr, gtl::VERTICAL) < minWidth) {
        continue;
      }
      //cout <<"@@@x ("
      //     <<gtl::xl(*objPtr) / 2000.0 <<", "
      //     <<gtl::yl(*objPtr) / 2000.0 <<") ("
      //     <<gtl::xh(*objPtr) / 2000.0 <<", "
      //     <<gtl::yh(*objPtr) / 2000.0 <<") ("
      //     <<endl;
      // only check same net third object
      gtl::rectangle_data<frCoord> tmpRect1(*rect1);
      gtl::rectangle_data<frCoord> tmpRect2(*rect2);
      if (gtl::intersect(tmpRect1, *objPtr) && gtl::intersect(tmpRect2, *objPtr)) {
        //if (gtl::intersect(tmpRect1, tmpRect2)) {
        //  if (gtl::contains(tmpRect1, markerRect)) {
        //    auto xLen1 = gtl::delta(tmpRect1, gtl::HORIZONTAL);
        //    auto yLen1 = gtl::delta(tmpRect1, gtl::VERTICAL);
        //    if (xLen1 * xLen1 + yLen1 * yLen1 >= minWidth * minWidth) {
        //      if (testflag) {
        //        cout <<"@@@5 ("
        //             <<gtl::xl(tmpRect1) / 2000.0 <<", "
        //             <<gtl::yl(tmpRect1) / 2000.0 <<") ("
        //             <<gtl::xh(tmpRect1) / 2000.0 <<", "
        //             <<gtl::yh(tmpRect1) / 2000.0 <<") ("
        //             <<endl;
        //      }
        //      return;
        //    }
        //  }
        //}
        auto xLen1 = gtl::delta(tmpRect1, gtl::HORIZONTAL);
        auto yLen1 = gtl::delta(tmpRect1, gtl::VERTICAL);
        auto xLen2 = gtl::delta(tmpRect2, gtl::HORIZONTAL);
        auto yLen2 = gtl::delta(tmpRect2, gtl::VERTICAL);
        //cout <<"@@@x5 ("
        //     <<gtl::xl(tmpRect1) / 2000.0 <<", "
        //     <<gtl::yl(tmpRect1) / 2000.0 <<") ("
        //     <<gtl::xh(tmpRect1) / 2000.0 <<", "
        //     <<gtl::yh(tmpRect1) / 2000.0 <<") ("
        //     <<gtl::xl(tmpRect2) / 2000.0 <<", "
        //     <<gtl::yl(tmpRect2) / 2000.0 <<") ("
        //     <<gtl::xh(tmpRect2) / 2000.0 <<", "
        //     <<gtl::yh(tmpRect2) / 2000.0 <<")"
        //     <<endl;
        if (xLen1 * xLen1 + yLen1 * yLen1 >= minWidth * minWidth &&
            xLen2 * xLen2 + yLen2 * yLen2 >= minWidth * minWidth) {
          //cout <<"@@@x5 returned" <<endl;
          if (testflag) {
            cout <<"@@@5 ("
                 <<gtl::xl(tmpRect1) / 2000.0 <<", "
                 <<gtl::yl(tmpRect1) / 2000.0 <<") ("
                 <<gtl::xh(tmpRect1) / 2000.0 <<", "
                 <<gtl::yh(tmpRect1) / 2000.0 <<") ("
                 <<gtl::xl(tmpRect2) / 2000.0 <<", "
                 <<gtl::yl(tmpRect2) / 2000.0 <<") ("
                 <<gtl::xh(tmpRect2) / 2000.0 <<", "
                 <<gtl::yh(tmpRect2) / 2000.0 <<")"
                 <<endl;
          }
          return;
        }
      }
    }
  }

  auto marker = make_unique<frMarker>();
  frBox box(gtl::xl(markerRect), gtl::yl(markerRect), gtl::xh(markerRect), gtl::yh(markerRect));
  marker->setBBox(box);
  marker->setLayerNum(layerNum);
  if (net1 == net2) {
    marker->setConstraint(getDesign()->getTech()->getLayer(layerNum)->getNonSufficientMetalConstraint());
  } else {
    marker->setConstraint(getDesign()->getTech()->getLayer(layerNum)->getShortConstraint());
  }
  marker->addSrc(net1->getOwner());
  marker->addVictim(net1->getOwner(), make_tuple(rect1->getLayerNum(),
                                                 frBox(gtl::xl(*rect1), gtl::yl(*rect1), gtl::xh(*rect1), gtl::yh(*rect1)),
                                                 rect1->isFixed()));
  marker->addSrc(net2->getOwner());
  marker->addAggressor(net2->getOwner(), make_tuple(rect2->getLayerNum(),
                                                    frBox(gtl::xl(*rect2), gtl::yl(*rect2), gtl::xh(*rect2), gtl::yh(*rect2)),
                                                    rect2->isFixed()));
  if (addMarker(marker)) {
    // true marker
    if (enableOutput) {
      double dbu = getDesign()->getTopBlock()->getDBUPerUU();
      //cout <<"@@@("
      //     <<gtl::xl(*rect1) / dbu <<", " <<gtl::yl(*rect1) / dbu <<") ("
      //     <<gtl::xh(*rect1) / dbu <<", " <<gtl::yh(*rect1) / dbu <<") ("
      //     <<gtl::xl(*rect2) / dbu <<", " <<gtl::yl(*rect2) / dbu <<") ("
      //     <<gtl::xh(*rect2) / dbu <<", " <<gtl::yh(*rect2) / dbu <<") "
      //     <<endl;
      if (net1 == net2) {
        cout <<"NSMetal@(";
      } else {
        cout <<"Short@(";
      }
      cout <<gtl::xl(markerRect) / dbu <<", " <<gtl::yl(markerRect) / dbu <<") ("
           <<gtl::xh(markerRect) / dbu <<", " <<gtl::yh(markerRect) / dbu <<") "
           <<getDesign()->getTech()->getLayer(layerNum)->getName() <<" ";
      auto owner = net1->getOwner();
      if (owner == nullptr) {
        cout <<"FLOATING";
      } else {
        if (owner->typeId() == frcNet) {
          cout <<static_cast<frNet*>(owner)->getName();
        } else if (owner->typeId() == frcInstTerm) {
          cout <<static_cast<frInstTerm*>(owner)->getInst()->getName() <<"/"
               <<static_cast<frInstTerm*>(owner)->getTerm()->getName();
        } else if (owner->typeId() == frcTerm) {
          cout <<"PIN/" <<static_cast<frTerm*>(owner)->getName();
        } else if (owner->typeId() == frcInstBlockage) {
          cout <<static_cast<frInstBlockage*>(owner)->getInst()->getName() <<"/OBS";
        } else if (owner->typeId() == frcBlockage) {
          cout <<"PIN/OBS";
        } else {
          cout <<"UNKNOWN";
        }
      }
      cout <<" ";
      owner = net2->getOwner();
      if (owner == nullptr) {
        cout <<"FLOATING";
      } else {
        if (owner->typeId() == frcNet) {
          cout <<static_cast<frNet*>(owner)->getName();
        } else if (owner->typeId() == frcInstTerm) {
          cout <<static_cast<frInstTerm*>(owner)->getInst()->getName() <<"/"
               <<static_cast<frInstTerm*>(owner)->getTerm()->getName();
        } else if (owner->typeId() == frcTerm) {
          cout <<"PIN/" <<static_cast<frTerm*>(owner)->getName();
        } else if (owner->typeId() == frcInstBlockage) {
          cout <<static_cast<frInstBlockage*>(owner)->getInst()->getName() <<"/OBS";
        } else if (owner->typeId() == frcBlockage) {
          cout <<"PIN/OBS";
        } else {
          cout <<"UNKNOWN";
        }
      }
      cout <<endl;
    }
  }
}

void FlexGCWorker::checkMetalSpacing_main(gcRect* ptr1, gcRect* ptr2) {
  //bool enableOutput = true;

  // NSMetal does not need self-intersection
  // Minimum width rule handles outsite this function
  if (ptr1 == ptr2) {
    return;
  }
  //auto layerNum = ptr1->getLayerNum();
  //auto net1 = ptr1->getNet();
  //auto net2 = ptr2->getNet();

  gtl::rectangle_data<frCoord> markerRect(*ptr1);
  auto distX = gtl::euclidean_distance(markerRect, *ptr2, gtl::HORIZONTAL);
  auto distY = gtl::euclidean_distance(markerRect, *ptr2, gtl::VERTICAL);

  gtl::generalized_intersect(markerRect, *ptr2);
  auto prlX = gtl::delta(markerRect, gtl::HORIZONTAL);
  auto prlY = gtl::delta(markerRect, gtl::VERTICAL);

  if (distX) {
    prlX = -prlX;
  }
  if (distY) {
    prlY = -prlY;
  }
  //// x spacing
  //if (distX > 0 && distY == 0) {
  //  checkMetalPrl_prl(ptr1, ptr2, markerRect, prlY, distX * distX);
  //// y spacing
  //} else if (distX == 0 && distY > 0) {
  //  checkMetalPrl_prl(ptr1, ptr2, markerRect, prlX, distY * distY);
  //// diag spacing
  //} else if (distX > 0 && distY > 0) {
  //  checkMetalPrl_prl(ptr1, ptr2, markerRect, std::max(prlX, prlY), distX * distX + distY * distY);
  //// short, nsmetal
  //} else {
  //  ;
  //}

  // short, nsmetal
  if (distX == 0 && distY == 0) {
    checkMetalSpacing_short(ptr1, ptr2, markerRect);
  // prl
  } else {
    checkMetalSpacing_prl(ptr1, ptr2, markerRect, std::max(prlX, prlY), distX, distY);
  }
}

void FlexGCWorker::checkMetalSpacing_main(gcRect* rect) {
  //bool enableOutput = true;
  bool enableOutput = false;

  auto layerNum = rect->getLayerNum();
  auto maxSpcVal = checkMetalSpacing_getMaxSpcVal(layerNum);
  box_t queryBox;
  myBloat(*rect, maxSpcVal, queryBox);
  if (enableOutput) {
    double dbu = getDesign()->getTopBlock()->getDBUPerUU();
    cout <<"checkMetalPrl maxRect ";
    if (rect->isFixed()) {
      cout <<"FIXED";
    } else {
      cout <<"ROUTE";
    }
    cout <<" (" <<gtl::xl(*rect) / dbu <<", " <<gtl::yl(*rect) / dbu <<") ("
                <<gtl::xh(*rect) / dbu <<", " <<gtl::yh(*rect) / dbu <<") "
         <<getDesign()->getTech()->getLayer(layerNum)->getName() <<" ";
    cout <<"bloat maxSpcVal@" <<maxSpcVal / dbu <<" (" <<queryBox.min_corner().x() / dbu <<", " <<queryBox.min_corner().x() / dbu <<") ("
                      <<queryBox.max_corner().x() / dbu <<", " <<queryBox.max_corner().x() / dbu <<") ";
    auto owner = rect->getNet()->getOwner();
    if (owner == nullptr) {
      cout <<" FLOATING";
    } else {
      if (owner->typeId() == frcNet) {
        cout <<static_cast<frNet*>(owner)->getName();
      } else if (owner->typeId() == frcInstTerm) {
        cout <<static_cast<frInstTerm*>(owner)->getInst()->getName() <<"/"
             <<static_cast<frInstTerm*>(owner)->getTerm()->getName();
      } else if (owner->typeId() == frcTerm) {
        cout <<"PIN/" <<static_cast<frTerm*>(owner)->getName();
      } else if (owner->typeId() == frcInstBlockage) {
        cout <<static_cast<frInstBlockage*>(owner)->getInst()->getName() <<"/OBS";
      } else if (owner->typeId() == frcBlockage) {
        cout <<"PIN/OBS";
      } else {
        cout <<"UNKNOWN";
      }
    }
    cout <<endl;
  }

  auto &workerRegionQuery = getWorkerRegionQuery();
  vector<rq_rptr_value_t<gcRect> > result;
  workerRegionQuery.queryMaxRectangle(queryBox, layerNum, result);
  // Short, metSpc, NSMetal here
  for (auto &[objBox, ptr]: result) {
    //cout <<"from " <<rect <<" to " <<ptr <<endl;
    checkMetalSpacing_main(rect, ptr);
  }
}

void FlexGCWorker::checkMetalSpacing() {
  if (targetNet) {
    // layer --> net --> polygon --> maxrect
    for (int i = std::max((frLayerNum)(getDesign()->getTech()->getBottomLayerNum()), minLayerNum);
         i <= std::min((frLayerNum)(getDesign()->getTech()->getTopLayerNum()), maxLayerNum); i++) {
      auto currLayer = getDesign()->getTech()->getLayer(i);
      if (currLayer->getType() != frLayerTypeEnum::ROUTING) {
        continue;
      }
      for (auto &pin: targetNet->getPins(i)) {
        for (auto &maxrect: pin->getMaxRectangles()) {
          checkMetalSpacing_main(maxrect.get());
        }
      }
    }
  } else {
    // layer --> net --> polygon --> maxrect
    for (int i = std::max((frLayerNum)(getDesign()->getTech()->getBottomLayerNum()), minLayerNum);
         i <= std::min((frLayerNum)(getDesign()->getTech()->getTopLayerNum()), maxLayerNum); i++) {
      auto currLayer = getDesign()->getTech()->getLayer(i);
      if (currLayer->getType() != frLayerTypeEnum::ROUTING) {
        continue;
      }
      for (auto &net: getNets()) {
        for (auto &pin: net->getPins(i)) {
          for (auto &maxrect: pin->getMaxRectangles()) {
            // Short, NSMetal, metSpc
            //cout <<"from " <<maxrect.get() <<endl;
            checkMetalSpacing_main(maxrect.get());
          }
        }
      }
    }
  }
}
