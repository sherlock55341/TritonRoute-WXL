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

namespace {
bool matchesRectangleCorner(gcCorner* corner, frCoord left, frCoord bottom,
                            frCoord right, frCoord top) {
  const auto point = corner->getNextEdge()->low();
  switch (corner->getDir()) {
    case frCornerDirEnum::NE: return point.x() == right && point.y() == top;
    case frCornerDirEnum::SE: return point.x() == right && point.y() == bottom;
    case frCornerDirEnum::SW: return point.x() == left && point.y() == bottom;
    case frCornerDirEnum::NW: return point.x() == left && point.y() == top;
    default: return false;
  }
}
} // namespace

bool FlexGCWorker::isCornerOverlap(gcCorner* corner, const box_t& box) {
  return matchesRectangleCorner(corner, box.min_corner().get<0>(), box.min_corner().get<1>(),
                                box.max_corner().get<0>(), box.max_corner().get<1>());
}

bool FlexGCWorker::isCornerOverlap(gcCorner* corner, const gtl::rectangle_data<frCoord>& rect) {
  return matchesRectangleCorner(corner, gtl::xl(rect), gtl::yl(rect), gtl::xh(rect), gtl::yh(rect));
}

void FlexGCWorker::checkMetalCornerSpacing_getMaxSpcVal(frLayerNum layerNum, frCoord &maxSpcValX, frCoord &maxSpcValY) {
  maxSpcValX = 0;
  maxSpcValY = 0;
  auto currLayer = getDesign()->getTech()->getLayer(layerNum);
  auto &lef58CornerSpacingCons = currLayer->getLef58CornerSpacingConstraints();
  if (!lef58CornerSpacingCons.empty()) {
    for (auto &con: lef58CornerSpacingCons) {
      maxSpcValX = std::max(maxSpcValX, con->findMax(true));
      maxSpcValY = std::max(maxSpcValY, con->findMax(false));
    }
  }
  return;
}

bool FlexGCWorker::isOppositeDir(gcCorner* corner, gcSegment* seg) {
  auto cornerDir = corner->getDir();
  auto segDir = seg->getDir();
  if ((cornerDir == frCornerDirEnum::NE && (segDir == frDirEnum::S || segDir == frDirEnum::E)) ||
      (cornerDir == frCornerDirEnum::SE && (segDir == frDirEnum::S || segDir == frDirEnum::W)) ||
      (cornerDir == frCornerDirEnum::SW && (segDir == frDirEnum::N || segDir == frDirEnum::W)) ||
      (cornerDir == frCornerDirEnum::NW && (segDir == frDirEnum::N || segDir == frDirEnum::E))) {
    return true;
  } else {
    return false;
  }
}

box_t FlexGCWorker::checkMetalCornerSpacing_getQueryBox(gcCorner* corner, frCoord &maxSpcValX, frCoord &maxSpcValY) {
  box_t queryBox;
  frCoord baseX = corner->getNextEdge()->low().x();
  frCoord baseY = corner->getNextEdge()->low().y();
  frCoord llx = baseX;
  frCoord lly = baseY;
  frCoord urx = baseX;
  frCoord ury = baseY;
  switch (corner->getDir()) {
    case frCornerDirEnum::NE:
      urx += maxSpcValX;
      ury += maxSpcValY;
      break;
    case frCornerDirEnum::SE:
      urx += maxSpcValX;
      lly -= maxSpcValY;
      break;
    case frCornerDirEnum::SW:
      llx -= maxSpcValX;
      lly -= maxSpcValY;
      break;
    case frCornerDirEnum::NW:
      llx -= maxSpcValX;
      ury += maxSpcValY;
      break;
    default:
      cout << "prevEdge dir = " << int(corner->getPrevEdge()->getDir()) << ", nextEdge dir = " << int(corner->getNextEdge()->getDir()) << endl;
      cout << "Error: UNKNOWN corner dir\n";
  }

  bg::set<bg::min_corner, 0>(queryBox, llx);
  bg::set<bg::min_corner, 1>(queryBox, lly);
  bg::set<bg::max_corner, 0>(queryBox, urx);
  bg::set<bg::max_corner, 1>(queryBox, ury);

  return queryBox;
}

void FlexGCWorker::checkMetalCornerSpacing_main(gcCorner* corner, gcRect* rect, frLef58CornerSpacingConstraint* con) {
  bool enableOutput = false;
  // skip if corner type mismatch
  if (corner->getType() != con->getCornerType()) {
    return;
  }
  // only trigger if the corner is not contained by the rect
  // TODO: check corner-touching case
  auto cornerPt = corner->getNextEdge()->low();
  if (gtl::contains(*rect, cornerPt)) {
    return;
  }
  frCoord cornerX = gtl::x(cornerPt);
  frCoord cornerY = gtl::y(cornerPt);
  // skip if convex corner and prl is greater than 0
  if (con->getCornerType() == frCornerTypeEnum::CONVEX) {
    if (cornerX > gtl::xl(*rect) && cornerX < gtl::xh(*rect)) {
      return;
    }
    if (cornerY > gtl::yl(*rect) && cornerY < gtl::yh(*rect)) {
      return;
    }
  }
  // skip for EXCEPTEOL eolWidth
  if (con->hasExceptEol()) {
    if (corner->getType() == frCornerTypeEnum::CONVEX) {
      if (corner->getNextCorner()->getType() == frCornerTypeEnum::CONVEX && gtl::length(*(corner->getNextEdge())) < con->getEolWidth()) {
        return;
      }
      if (corner->getPrevCorner()->getType() == frCornerTypeEnum::CONVEX && gtl::length(*(corner->getPrevEdge())) < con->getEolWidth()) {
        return;
      }
    }
  }

  // query and iterate only the rects that have the corner as its corner
  auto layerNum = corner->getNextEdge()->getLayerNum();
  auto net = corner->getNextEdge()->getNet();
  auto &workerRegionQuery = getWorkerRegionQuery();
  vector<rq_rptr_value_t<gcRect> > result;
  box_t queryBox(point_t(cornerX, cornerY), point_t(cornerX, cornerY));
  workerRegionQuery.queryMaxRectangle(queryBox, layerNum, result);
  for (auto &[objBox, objPtr]: result) {
    // skip if not same net
    if (objPtr->getNet() != net) {
      continue;
    }
    // skip if corner does not overlap with objBox
    if (!isCornerOverlap(corner, objBox)) {
      continue;
    }
    // get generalized rect between corner and rect
    gtl::rectangle_data<frCoord> markerRect(cornerX, cornerY, cornerX, cornerY);
    gtl::generalized_intersect(markerRect, *rect);
    frCoord maxXY = gtl::delta(markerRect, gtl::guess_orientation(markerRect));

    if (con->hasSameXY()) {
      frCoord reqSpcVal = con->find(objPtr->width());
      if (maxXY >= reqSpcVal) {
        continue;
      }
      // no vaiolation if fixed
      // if (corner->isFixed() && rect->isFixed() && objPtr->isFixed()) {
      if (rect->isFixed() && objPtr->isFixed()) {
      // if (corner->isFixed() && rect->isFixed()) {
        continue;
      }
      // no violation if width is not contributed by route obj
      bool hasRoute = false;
      if (!hasRoute) {
        // marker enlarged by width
        auto width = objPtr->width();
        gtl::rectangle_data<frCoord> enlargedMarkerRect(markerRect);
        gtl::bloat(enlargedMarkerRect, width);
        // widthrect
        gtl::polygon_90_set_data<frCoord> tmpPoly;
        using namespace boost::polygon::operators;
        tmpPoly += enlargedMarkerRect;
        tmpPoly &= *objPtr; // tmpPoly now is widthrect
        auto targetArea = gtl::area(tmpPoly);
        // get fixed shapes
        tmpPoly &= net->getPolygons(layerNum, true);
        if (gtl::area(tmpPoly) < targetArea) {
          hasRoute = true;
        }
      }

      if (!hasRoute) {
        // marker enlarged by width
        auto width = rect->width();
        gtl::rectangle_data<frCoord> enlargedMarkerRect(markerRect);
        gtl::bloat(enlargedMarkerRect, width);
        // widthrect
        gtl::polygon_90_set_data<frCoord> tmpPoly;
        using namespace boost::polygon::operators;
        tmpPoly += enlargedMarkerRect;
        tmpPoly &= *rect; // tmpPoly now is widthrect
        auto targetArea = gtl::area(tmpPoly);
        // get fixed shapes
        tmpPoly &= rect->getNet()->getPolygons(layerNum, true);
        if (gtl::area(tmpPoly) < targetArea) {
          hasRoute = true;
        }
      }

      if (!hasRoute) {
        continue;
      }

      // real violation
      auto marker = make_unique<frMarker>();
      frBox box(gtl::xl(markerRect), gtl::yl(markerRect), gtl::xh(markerRect), gtl::yh(markerRect));
      marker->setBBox(box);
      marker->setLayerNum(layerNum);
      marker->setConstraint(con);
      marker->addSrc(net->getOwner());
      marker->addVictim(net->getOwner(), make_tuple(layerNum,
                                                    frBox(corner->x(), corner->y(), corner->x(), corner->y()),
                                                    corner->isFixed()));
      marker->addSrc(rect->getNet()->getOwner());
      marker->addAggressor(rect->getNet()->getOwner(), make_tuple(rect->getLayerNum(),
                                                       frBox(gtl::xl(*rect), gtl::yl(*rect), gtl::xh(*rect), gtl::yh(*rect)),
                                                       rect->isFixed()));
      if (addMarker(marker)) {
        if (enableOutput) {
          double dbu = getDesign()->getTopBlock()->getDBUPerUU();
          cout <<"CornerSpc@(" <<gtl::xl(markerRect) / dbu <<", " <<gtl::yl(markerRect) / dbu <<") ("
                            <<gtl::xh(markerRect) / dbu <<", " <<gtl::yh(markerRect) / dbu <<") "
               <<getDesign()->getTech()->getLayer(layerNum)->getName() <<" ";
          auto owner = net->getOwner();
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
          owner = rect->getNet()->getOwner();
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
      return;
    } else {
      // TODO: implement others if necessary
    }

  }

}

// currently only support ISPD19-related part
void FlexGCWorker::checkMetalCornerSpacing_main(gcCorner* corner, gcSegment* seg, frLef58CornerSpacingConstraint* con) {
  bool enableOutput = false;
  // only trigger between opposite corner-edge
  if (!isOppositeDir(corner, seg)) {
    return;
  }
  // skip if corner type mismatch
  if (corner->getType() != con->getCornerType()) {
    return;
  }
  // skip for EXCEPTEOL eolWidth
  if (con->hasExceptEol()) {
    if (corner->getType() == frCornerTypeEnum::CONVEX) {
      if (corner->getNextCorner()->getType() == frCornerTypeEnum::CONVEX && gtl::length(*(corner->getNextEdge())) < con->getEolWidth()) {
        return;
      }
      if (corner->getPrevCorner()->getType() == frCornerTypeEnum::CONVEX && gtl::length(*(corner->getPrevEdge())) < con->getEolWidth()) {
        return;
      }
    }
  }
  // skip if convex and prl is greater than 0
  frCoord cornerX = corner->getNextEdge()->low().x();
  frCoord cornerY = corner->getNextEdge()->low().y();
  if (con->getCornerType() == frCornerTypeEnum::CONVEX) {
    if (seg->getDir() == frDirEnum::E || seg->getDir() == frDirEnum::W) {
      if (cornerX > seg->low().x() && cornerX < seg->high().x()) {
        return;
      }
    }
    if (seg->getDir() == frDirEnum::N || seg->getDir() == frDirEnum::S) {
      if (cornerY > seg->low().x() && cornerY < seg->high().x()) {
        return;
      }
    }
  }
  // get generalized rect between corner and seg
  gtl::rectangle_data<frCoord> markerRect(cornerX, cornerY, cornerX, cornerY);
  gtl::rectangle_data<frCoord> segRect(seg->low().x(), seg->low().y(), seg->high().x(), seg->high().y());
  gtl::generalized_intersect(markerRect, segRect);
  frCoord maxXY = gtl::delta(markerRect, gtl::guess_orientation(markerRect));

  // query and iterate overlapping rect of the same net
  auto layerNum = corner->getNextEdge()->getLayerNum();
  auto net = corner->getNextEdge()->getNet();
  auto segNet = seg->getNet();
  auto &workerRegionQuery = getWorkerRegionQuery();
  vector<rq_rptr_value_t<gcRect> > result;
  box_t queryBox(point_t(cornerX, cornerY), point_t(cornerX, cornerY));
  workerRegionQuery.queryMaxRectangle(queryBox, layerNum, result);
  for (auto &[objBox, objPtr]: result) {
    if (objPtr->getNet() != net) {
      continue;
    }
    if (con->hasSameXY()) {
      frCoord reqSpcVal = con->find(objPtr->width());
      if (maxXY >= reqSpcVal) {
        continue;
      }
      // no violation if fixed
      // if (corner->isFixed() && seg->isFixed() && objPtr->isFixed()) {
      if (seg->isFixed() && objPtr->isFixed()) {
      // if (corner->isFixed() && seg->isFixed()) {
        continue;
      }
      // no violation if width is not contributed by route obj
      // bool hasRoute = false;
      // if (!hasRoute) {
      //   // marker enlarged by width
      //   auto width = objPtr->width();
      //   gtl::rectangle_data<frCoord> enlargedMarkerRect(markerRect);
      //   gtl::bloat(enlargedMarkerRect, width);
      //   // widthrect
      //   gtl::polygon_90_set_data<frCoord> tmpPoly;
      //   using namespace boost::polygon::operators;
      //   tmpPoly += enlargedMarkerRect;
      //   tmpPoly &= *objPtr; // tmpPoly now is widthrect
      //   auto targetArea = gtl::area(tmpPoly);
      //   // get fixed shapes
      //   tmpPoly &= net->getPolygons(layerNum, true);
      //   if (gtl::area(tmpPoly) < targetArea) {
      //     hasRoute = true;
      //   }
      // }

      // if (!hasRoute) {
      //   continue;
      // }

      // real violation
      auto marker = make_unique<frMarker>();
      frBox box(gtl::xl(markerRect), gtl::yl(markerRect), gtl::xh(markerRect), gtl::yh(markerRect));
      marker->setBBox(box);
      marker->setLayerNum(layerNum);
      marker->setConstraint(con);
      marker->addSrc(net->getOwner());
      marker->addVictim(net->getOwner(), make_tuple(layerNum,
                                         frBox(corner->x(), corner->y(), corner->x(), corner->y()),
                                         corner->isFixed()));
      marker->addSrc(segNet->getOwner());
      frCoord llx = min(seg->getLowCorner()->x(), seg->getHighCorner()->x());
      frCoord lly = min(seg->getLowCorner()->y(), seg->getHighCorner()->y());
      frCoord urx = max(seg->getLowCorner()->x(), seg->getHighCorner()->x());
      frCoord ury = max(seg->getLowCorner()->y(), seg->getHighCorner()->y());
      marker->addAggressor(segNet->getOwner(), make_tuple(seg->getLayerNum(),
                                                          frBox(llx, lly, urx, ury),
                                                          seg->isFixed()));
      if (addMarker(marker)) {
        if (enableOutput) {
          double dbu = getDesign()->getTopBlock()->getDBUPerUU();
          cout <<"CornerSpc@(" <<gtl::xl(markerRect) / dbu <<", " <<gtl::yl(markerRect) / dbu <<") ("
                            <<gtl::xh(markerRect) / dbu <<", " <<gtl::yh(markerRect) / dbu <<") "
               <<getDesign()->getTech()->getLayer(layerNum)->getName() <<" ";
          auto owner = net->getOwner();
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
          owner = segNet->getOwner();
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
    } else {
      // to be implemented
    }
  }
}

void FlexGCWorker::checkMetalCornerSpacing_main(gcCorner* corner) {
  // bool enableOutput = true;

  auto layerNum = corner->getPrevEdge()->getLayerNum();
  frCoord maxSpcValX, maxSpcValY;
  checkMetalCornerSpacing_getMaxSpcVal(layerNum, maxSpcValX, maxSpcValY);
  box_t queryBox = checkMetalCornerSpacing_getQueryBox(corner, maxSpcValX, maxSpcValY);

  auto &workerRegionQuery = getWorkerRegionQuery();
  // vector<pair<segment_t, gcSegment*> > result;
  // workerRegionQuery.queryPolygonEdge(queryBox, layerNum, result);
  vector<rq_rptr_value_t<gcRect> > result;
  workerRegionQuery.queryMaxRectangle(queryBox, layerNum, result);
  // LEF58CornerSpacing
  auto &cons = getDesign()->getTech()->getLayer(layerNum)->getLef58CornerSpacingConstraints();
  for (auto &[objBox, ptr]: result) {
    for (auto &con: cons) {
      checkMetalCornerSpacing_main(corner, ptr, con);
    }
  }
}

void FlexGCWorker::checkMetalCornerSpacing() {
  if (targetNet) {
    // layer --> net --> polygon --> corner
    for (int i = std::max((frLayerNum)(getDesign()->getTech()->getBottomLayerNum()), minLayerNum);
         i <= std::min((frLayerNum)(getDesign()->getTech()->getTopLayerNum()), maxLayerNum); i++) {
      auto currLayer = getDesign()->getTech()->getLayer(i);
      if (currLayer->getType() != frLayerTypeEnum::ROUTING || !currLayer->hasLef58CornerSpacingConstraint()) {
        continue;
      }
      for (auto &pin: targetNet->getPins(i)) {
        for (auto &corners: pin->getPolygonCorners()) {
          for (auto &corner: corners) {
            // LEF58 corner spacing
            checkMetalCornerSpacing_main(corner.get());
          }
        }
      }
    }
  } else {
    // layer --> net --> polygon --> corner
    for (int i = std::max((frLayerNum)(getDesign()->getTech()->getBottomLayerNum()), minLayerNum);
         i <= std::min((frLayerNum)(getDesign()->getTech()->getTopLayerNum()), maxLayerNum); i++) {
      auto currLayer = getDesign()->getTech()->getLayer(i);
      if (currLayer->getType() != frLayerTypeEnum::ROUTING || !currLayer->hasLef58CornerSpacingConstraint()) {
        continue;
      }
      for (auto &net: getNets()) {
        for (auto &pin: net->getPins(i)) {
          for (auto &corners: pin->getPolygonCorners()) {
            for (auto &corner: corners) {
              // LEF58 corner spacing
              checkMetalCornerSpacing_main(corner.get());
            }
          }
        }
      }
    }
  }
}
