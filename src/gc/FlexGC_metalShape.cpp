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

void FlexGCWorker::checkMetalShape_minWidth(const gtl::rectangle_data<frCoord> &rect, frLayerNum layerNum, gcNet* net, bool isH) {
  bool enableOutput = printMarker;
  // skip enough width
  auto minWidth = getDesign()->getTech()->getLayer(layerNum)->getMinWidth();
  auto xLen = gtl::delta(rect, gtl::HORIZONTAL);
  auto yLen = gtl::delta(rect, gtl::VERTICAL);
  if (isH && xLen >= minWidth) {
    return;
  }
  if (!isH && yLen >= minWidth) {
    return;
  }
  // only show marker if fixed area < marker area
  {
    using namespace boost::polygon::operators;
    auto &fixedPolys = net->getPolygons(layerNum, true);
    auto intersection_fixedPolys = fixedPolys & rect;
    if (gtl::area(intersection_fixedPolys) == gtl::area(rect)) {
      return;
    }
  }

  auto marker = make_unique<frMarker>();
  frBox box(gtl::xl(rect), gtl::yl(rect), gtl::xh(rect), gtl::yh(rect));
  marker->setBBox(box);
  marker->setLayerNum(layerNum);
  marker->setConstraint(getDesign()->getTech()->getLayer(layerNum)->getMinWidthConstraint());
  marker->addSrc(net->getOwner());
  marker->addVictim(net->getOwner(), make_tuple(layerNum, box, false));
  marker->addAggressor(net->getOwner(), make_tuple(layerNum, box, false));
  if (addMarker(marker)) {
    // true marker
    if (enableOutput) {
      double dbu = getDesign()->getTopBlock()->getDBUPerUU();
      cout <<"MinWid@(";
      cout <<gtl::xl(rect) / dbu <<", " <<gtl::yl(rect) / dbu <<") ("
           <<gtl::xh(rect) / dbu <<", " <<gtl::yh(rect) / dbu <<") "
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
      cout <<endl;
    }
  }
}

void FlexGCWorker::checkMetalShape_minStep_helper(const frBox &markerBox, frLayerNum layerNum, gcNet* net,
                                                  frMinStepConstraint* con,
                                                  bool hasInsideCorner, bool hasOutsideCorner, bool hasStep,
                                                  int currEdges, frCoord currLength, bool hasRoute) {
  bool enableOutput = printMarker;
  // skip if no edge
  if (currEdges == 0) {
    return;
  }
  // skip if no route
  if (!hasRoute) {
    return;
  }

  if (con->hasMinstepType()) {
    // skip if no corner or step
    switch(con->getMinstepType()) {
      case frMinstepTypeEnum::INSIDECORNER:
        if (!hasInsideCorner) {
          return;
        }
        break;
      case frMinstepTypeEnum::OUTSIDECORNER:
        if (!hasOutsideCorner) {
          return;
        }
        break;
      case frMinstepTypeEnum::STEP:
        if (!hasStep) {
          return;
        }
        break;
      default:
        ;
    }
    // skip if <= maxlength
    if (currLength <= con->getMaxLength()) {
      return;
    }
  } else if (con->hasMaxEdges()) {
    // skip if <= maxedges
    if (currEdges <= con->getMaxEdges()) {
      return;
    }
  }

  // true marker
  auto marker = make_unique<frMarker>();
  marker->setBBox(markerBox);
  marker->setLayerNum(layerNum);
  marker->setConstraint(con);
  marker->addSrc(net->getOwner());
  marker->addVictim(net->getOwner(), make_tuple(layerNum, markerBox, false));
  marker->addAggressor(net->getOwner(), make_tuple(layerNum, markerBox, false));
  if (addMarker(marker)) {
    // true marker
    if (enableOutput) {
      double dbu = getDesign()->getTopBlock()->getDBUPerUU();
      cout <<"MinStp@(";
      cout <<markerBox.left()  / dbu <<", " <<markerBox.bottom() / dbu <<") ("
           <<markerBox.right() / dbu <<", " <<markerBox.top()    / dbu <<") "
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
      cout <<endl;
    }
  }
}

void FlexGCWorker::checkMetalShape_minArea(gcPin* pin) {
  bool enableOutput = false;

  if (ignoreMinArea) {
    return;
  }

  auto poly = pin->getPolygon();
  auto layerNum = poly->getLayerNum();
  auto net = poly->getNet();

  auto con = design->getTech()->getLayer(layerNum)->getAreaConstraint();

  if (!con) {
    return;
  }

  auto reqArea = con->getMinArea();
  auto actArea = gtl::area(*poly);

  if (actArea >= reqArea) {
    return;
  }

  bool hasNonFixedEdge = false;
  for (auto &edges: pin->getPolygonEdges()) {
    for (auto &edge: edges) {
      if (edge->isFixed() == false) {
        hasNonFixedEdge = true;
        break;
      }
    }
    if (hasNonFixedEdge) {
      break;
    }
  }

  if (!hasNonFixedEdge) {
    return;
  }

  // add marker
  gtl::polygon_90_set_data<frCoord> tmpPolys;
  using namespace boost::polygon::operators;
  tmpPolys += *poly;
  vector<gtl::rectangle_data<frCoord> > rects;
  gtl::get_max_rectangles(rects, tmpPolys);

  int maxArea = 0;
  gtl::rectangle_data<frCoord> maxRect;
  for (auto &rect: rects) {
    if (gtl::area(rect) > maxArea) {
      maxRect = rect;
      maxArea = gtl::area(rect);
    }
  }

  auto marker = make_unique<frMarker>();
  frBox markerBox(gtl::xl(maxRect), gtl::yl(maxRect), gtl::xh(maxRect), gtl::yh(maxRect));
  marker->setBBox(markerBox);
  marker->setLayerNum(layerNum);
  marker->setConstraint(con);
  marker->addSrc(net->getOwner());
  marker->addVictim(net->getOwner(), make_tuple(layerNum, markerBox, false));
  marker->addAggressor(net->getOwner(), make_tuple(layerNum, markerBox, false));

  if (addMarker(marker)) {
    // true marker
    if (enableOutput) {
      double dbu = getDesign()->getTopBlock()->getDBUPerUU();
      cout <<"MinArea@(";
      cout <<markerBox.left()  / dbu <<", " <<markerBox.bottom() / dbu <<") ("
           <<markerBox.right() / dbu <<", " <<markerBox.top()    / dbu <<") "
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
      cout <<endl;
    }
  }
}

void FlexGCWorker::checkMetalShape_lef58MinStep_noBetweenEol(gcPin* pin, frLef58MinStepConstraint* con) {
  auto enableOutput = false;
  // auto enableOutput = true;

  auto poly = pin->getPolygon();
  auto layerNum = poly->getLayerNum();
  auto net = poly->getNet();

  // gcSegment* be = nullptr;
  // gcSegment* firste = nullptr; // first edge to check
  vector<gcSegment*> startEdges;
  // int currLength = 0;
  // bool hasRoute = false;
  frCoord llx = 0;
  frCoord lly = 0;
  frCoord urx = 0;
  frCoord ury = 0;
  frBox markerBox;
  auto minStepLength = con->getMinStepLength();
  auto eolWidth = con->getEolWidth();
  for (auto &edges: pin->getPolygonEdges()) {
    // get the first edge that is >= minstep length
    for (auto &e: edges) {
      if (gtl::length(*e) < minStepLength) {
        startEdges.push_back(e.get());
      }
    }
  }

  for (auto startEdge: startEdges) {
    // skip if next next edge is not less than minStepLength
    if (gtl::length(*(startEdge->getNextEdge()->getNextEdge())) >= minStepLength) {
      continue;
    }
    // skip if next edge is not EOL edge
    auto nextEdge = startEdge->getNextEdge();
    if (nextEdge->getLowCorner()->getType() != frCornerTypeEnum::CONVEX ||
        nextEdge->getHighCorner()->getType() != frCornerTypeEnum::CONVEX) {
      continue;
    }
    if (gtl::length(*nextEdge) >= eolWidth) {
      continue;
    }

    // skip if all edges are fixed
    if (startEdge->isFixed() &&
        startEdge->getNextEdge()->isFixed() &&
        startEdge->getNextEdge()->getNextEdge()->isFixed()) {
      continue;
    }

    // real violation
    llx = startEdge->low().x();
    lly = startEdge->low().y();
    urx = startEdge->low().x();
    ury = startEdge->low().y();

    llx = min(llx, startEdge->high().x());
    lly = min(lly, startEdge->high().y());
    urx = max(urx, startEdge->high().x());
    ury = max(ury, startEdge->high().y());

    llx = min(llx, startEdge->getNextEdge()->high().x());
    lly = min(lly, startEdge->getNextEdge()->high().y());
    urx = max(urx, startEdge->getNextEdge()->high().x());
    ury = max(ury, startEdge->getNextEdge()->high().y());

    llx = min(llx, startEdge->getNextEdge()->getNextEdge()->high().x());
    lly = min(lly, startEdge->getNextEdge()->getNextEdge()->high().y());
    urx = max(urx, startEdge->getNextEdge()->getNextEdge()->high().x());
    ury = max(ury, startEdge->getNextEdge()->getNextEdge()->high().y());

    auto marker = make_unique<frMarker>();
    frBox box(llx, lly, urx, ury);
    marker->setBBox(box);
    marker->setLayerNum(layerNum);
    marker->setConstraint(con);
    marker->addSrc(net->getOwner());
    marker->addVictim(net->getOwner(), make_tuple(layerNum, box, false));
    marker->addAggressor(net->getOwner(), make_tuple(layerNum, box, false));
    if (addMarker(marker)) {
      // true marker
      if (enableOutput) {
        double dbu = getDesign()->getTopBlock()->getDBUPerUU();
        cout <<"Lef58MinStp@(";
        cout <<markerBox.left()  / dbu <<", " <<markerBox.bottom() / dbu <<") ("
             <<markerBox.right() / dbu <<", " <<markerBox.top()    / dbu <<") "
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
        cout <<endl;
      }
    }
  }
}

// currently only support nobetweeneol
void FlexGCWorker::checkMetalShape_lef58MinStep(gcPin* pin) {
  //bool enableOutput = true;

  auto poly = pin->getPolygon();
  auto layerNum = poly->getLayerNum();
  // auto net = poly->getNet();

  for (auto con: design->getTech()->getLayer(layerNum)->getLef58MinStepConstraints()) {
    if (!con->hasEolWidth()) {
      continue;
    }
    checkMetalShape_lef58MinStep_noBetweenEol(pin, con);
  }

}

void FlexGCWorker::checkMetalShape_minStep(gcPin* pin) {
  //bool enableOutput = true;

  auto poly = pin->getPolygon();
  auto layerNum = poly->getLayerNum();
  auto net = poly->getNet();

  auto con = design->getTech()->getLayer(layerNum)->getMinStepConstraint();

  if (!con) {
    return;
  }

  gcSegment* be = nullptr;
  gcSegment* firste = nullptr; // first edge to check
  int currEdges = 0;
  int currLength = 0;
  bool hasRoute = false;
  frCoord llx = 0;
  frCoord lly = 0;
  frCoord urx = 0;
  frCoord ury = 0;
  frBox markerBox;
  bool hasInsideCorner = false;
  bool hasOutsideCorner = false;
  bool hasStep = false;
  auto minStepLength = con->getMinStepLength();
  for (auto &edges: pin->getPolygonEdges()) {
    // get the first edge that is >= minstep length
    firste = nullptr;
    for (auto &e: edges) {
      if (gtl::length(*e) >= minStepLength) {
        firste = e.get();
        break;
      }
    }
    // skip if no first starting edge
    if (!firste) {
      continue;
    }
    // initialize all vars
    auto edge = firste;
    be = edge;
    currEdges = 0;
    currLength = 0;
    hasRoute = edge->isFixed() ? false : true;
    hasInsideCorner = false;
    hasOutsideCorner = false;
    hasStep = false;
    llx = edge->high().x();
    lly = edge->high().y();
    urx = edge->high().x();
    ury = edge->high().y();
    while (1) {
      edge = edge->getNextEdge();
      if (gtl::length(*edge) < minStepLength) {
        currEdges++;
        currLength += gtl::length(*edge);
        hasRoute = hasRoute || (edge->isFixed() ? false : true);
        llx = std::min(llx, edge->high().x());
        lly = std::min(lly, edge->high().y());
        urx = std::max(urx, edge->high().x());
        ury = std::max(ury, edge->high().y());
      } else {
        // skip if begin end edges are the same
        if (edge == be) {
          break;
        }
        // be and ee found, check rule here
        hasRoute = hasRoute || (edge->isFixed() ? false : true);
        markerBox.set(llx, lly, urx, ury);
        checkMetalShape_minStep_helper(markerBox, layerNum, net, con, hasInsideCorner, hasOutsideCorner, hasStep,
                                       currEdges, currLength, hasRoute);
        be = edge; // new begin edge
        // skip if new begin edge is the first begin edge
        if (be == firste) {
          break;
        }
        currEdges = 0;
        currLength = 0;
        hasRoute = edge->isFixed() ? false : true;
        hasInsideCorner = false;
        hasOutsideCorner = false;
        hasStep = false;
        llx = edge->high().x();
        lly = edge->high().y();
        urx = edge->high().x();
        ury = edge->high().y();
      }
    }
  }
}

void FlexGCWorker::checkMetalShape_rectOnly(gcPin* pin) {
  // bool enableOutput = true;
  bool enableOutput = false;

  auto poly = pin->getPolygon();
  auto layerNum = poly->getLayerNum();
  auto layerMinWidth = getDesign()->getTech()->getLayer(layerNum)->getMinWidth();
  auto net = poly->getNet();

  auto con = design->getTech()->getLayer(layerNum)->getLef58RectOnlyConstraint();

  if (!con) {
    return;
  }

  // not rectangle, potential violation
  vector<gtl::rectangle_data<frCoord> > rects;
  gtl::polygon_90_set_data<frCoord> polySet;
  {
    using namespace boost::polygon::operators;
    polySet += *poly;
  }
  gtl::get_max_rectangles(rects, polySet);
  // rect only is true
  if (rects.size() == 1) {
    return;
  }
  // only show marker if fixed area does not contain marker area
  vector<gtl::point_data<frCoord> > concaveCorners;
  // get concave corners of the polygon
  for (auto &edges: pin->getPolygonEdges()) {
    for (auto &edge: edges) {
      auto currEdge = edge.get();
      auto nextEdge = currEdge->getNextEdge();
      if (orientation(*currEdge, *nextEdge) == -1) {
        concaveCorners.push_back(boost::polygon::high(*currEdge));
      }
    }
  }
  // draw rect from concave corners and test intersection
  auto &fixedPolys = net->getPolygons(layerNum, true);
  for (auto &corner: concaveCorners) {
    gtl::rectangle_data<frCoord> rect(gtl::x(corner) - layerMinWidth, gtl::y(corner) - layerMinWidth,
                                      gtl::x(corner) + layerMinWidth, gtl::y(corner) + layerMinWidth);
    {
      using namespace boost::polygon::operators;
      auto intersectionPolySet = polySet & rect;
      auto intersectionFixedPolySet = intersectionPolySet & fixedPolys;
      if (gtl::area(intersectionFixedPolySet) == gtl::area(intersectionPolySet)) {
        continue;
      }

      vector<gtl::rectangle_data<frCoord> > maxRects;
      gtl::get_max_rectangles(maxRects, intersectionPolySet);
      for (auto &markerRect: maxRects) {
        auto marker = make_unique<frMarker>();
        frBox box(gtl::xl(markerRect), gtl::yl(markerRect), gtl::xh(markerRect), gtl::yh(markerRect));
        marker->setBBox(box);
        marker->setLayerNum(layerNum);
        marker->setConstraint(con);
        marker->addSrc(net->getOwner());
        marker->addVictim(net->getOwner(), make_tuple(layerNum, box, false));
        marker->addAggressor(net->getOwner(), make_tuple(layerNum, box, false));
        if (addMarker(marker)) {
          // true marker
          if (enableOutput) {
            double dbu = getDesign()->getTopBlock()->getDBUPerUU();
            cout <<"RectOnly@(" <<gtl::xl(markerRect) / dbu <<", " <<gtl::yl(markerRect) / dbu <<") ("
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
          }
        }
      }

    }
  }
}

void FlexGCWorker::checkMetalShape_offGrid(gcPin* pin) {
  bool enableOutput = false;
  auto net = pin->getNet();
  auto mGrid = getDesign()->getTech()->getManufacturingGrid();
  for (auto &rect: pin->getMaxRectangles()) {
    auto maxRect = rect.get();
    auto layerNum = maxRect->getLayerNum();
    // off grid maxRect
    if (gtl::xl(*maxRect) % mGrid ||
        gtl::xh(*maxRect) % mGrid ||
        gtl::yl(*maxRect) % mGrid ||
        gtl::yh(*maxRect) % mGrid) {
      // continue if the marker area does not have route shape
      auto &polys = net->getPolygons(layerNum, false);
      gtl::rectangle_data<frCoord> markerRect(*maxRect);
      using namespace boost::polygon::operators;
      auto intersection_polys = polys & markerRect;
      if (gtl::empty(intersection_polys)) {
        continue;
      }
      auto marker = make_unique<frMarker>();
      frBox box(gtl::xl(markerRect), gtl::yl(markerRect), gtl::xh(markerRect), gtl::yh(markerRect));
      marker->setBBox(box);
      marker->setLayerNum(layerNum);
      marker->setConstraint(getDesign()->getTech()->getLayer(layerNum)->getOffGridConstraint());
      marker->addSrc(net->getOwner());
      marker->addVictim(net->getOwner(), make_tuple(layerNum, box, false));
      marker->addAggressor(net->getOwner(), make_tuple(layerNum, box, false));
      if (addMarker(marker)) {
        if (enableOutput) {
          double dbu = getDesign()->getTopBlock()->getDBUPerUU();

          cout << "OffGrid@(";
          cout <<gtl::xl(markerRect) / dbu <<", " <<gtl::yl(markerRect) / dbu <<") ("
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
          cout << endl;
        }
      }
    }
  }
}

void FlexGCWorker::checkMetalShape_minEnclosedArea(gcPin* pin) {
  bool enableOutput = false;
  auto net = pin->getNet();
  auto poly = pin->getPolygon();
  auto layerNum = poly->getLayerNum();
  if (getDesign()->getTech()->getLayer(layerNum)->hasMinEnclosedArea()) {
    for (auto holeIt = poly->begin_holes(); holeIt != poly->end_holes(); holeIt++) {
      auto &hole_poly = *holeIt;
      for (auto con: getDesign()->getTech()->getLayer(layerNum)->getMinEnclosedAreaConstraints()) {
        auto reqArea = con->getArea();
        if (gtl::area(hole_poly) < reqArea) {
          auto &polys = net->getPolygons(layerNum, false);
          using namespace boost::polygon::operators;
          auto intersection_polys = polys & (*poly);
          if (gtl::empty(intersection_polys)) {
            continue;
          }
          // create marker
          gtl::rectangle_data<frCoord> markerRect;
          gtl::extents(markerRect, hole_poly);

          auto marker = make_unique<frMarker>();
          frBox box(gtl::xl(markerRect), gtl::yl(markerRect), gtl::xh(markerRect), gtl::yh(markerRect));
          marker->setBBox(box);
          marker->setLayerNum(layerNum);
          marker->setConstraint(con);
          marker->addSrc(net->getOwner());
          marker->addVictim(net->getOwner(), make_tuple(layerNum, box, false));
          marker->addAggressor(net->getOwner(), make_tuple(layerNum, box, false));
          if (addMarker(marker)) {
            if (enableOutput) {
              double dbu = getDesign()->getTopBlock()->getDBUPerUU();

              cout << "MinHole@(";
              cout <<gtl::xl(markerRect) / dbu <<", " <<gtl::yl(markerRect) / dbu <<") ("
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
              cout << endl;
            }
          }
        }
      }
    }
  }
}

void FlexGCWorker::checkMetalShape_main(gcPin* pin) {
  //bool enableOutput = true;

  auto poly = pin->getPolygon();
  auto layerNum = poly->getLayerNum();
  auto net = poly->getNet();

  // min width
  vector<gtl::rectangle_data<frCoord> > rects;
  gtl::polygon_90_set_data<frCoord> polySet;
  {
    using namespace boost::polygon::operators;
    polySet += *poly;
  }
  polySet.get_rectangles(rects, gtl::HORIZONTAL);
  for (auto &rect: rects) {
    checkMetalShape_minWidth(rect, layerNum, net, true);
  }
  rects.clear();
  polySet.get_rectangles(rects, gtl::VERTICAL);
  for (auto &rect: rects) {
    checkMetalShape_minWidth(rect, layerNum, net, false);
  }

  // min area
  // checkMetalShape_minArea(pin);

  // min step
  checkMetalShape_minStep(pin);

  // lef58 min step
  checkMetalShape_lef58MinStep(pin);

  // rect only
  checkMetalShape_rectOnly(pin);

  // off grid
  checkMetalShape_offGrid(pin);

  // min hole
  checkMetalShape_minEnclosedArea(pin);
}

void FlexGCWorker::checkMetalShape() {
  if (targetNet) {
    // layer --> net --> polygon
    for (int i = std::max((frLayerNum)(getDesign()->getTech()->getBottomLayerNum()), minLayerNum);
         i <= std::min((frLayerNum)(getDesign()->getTech()->getTopLayerNum()), maxLayerNum); i++) {
      auto currLayer = getDesign()->getTech()->getLayer(i);
      if (currLayer->getType() != frLayerTypeEnum::ROUTING) {
        continue;
      }
      for (auto &pin: targetNet->getPins(i)) {
        checkMetalShape_main(pin.get());
      }
    }
  } else {
    // layer --> net --> polygon
    for (int i = std::max((frLayerNum)(getDesign()->getTech()->getBottomLayerNum()), minLayerNum);
         i <= std::min((frLayerNum)(getDesign()->getTech()->getTopLayerNum()), maxLayerNum); i++) {
      auto currLayer = getDesign()->getTech()->getLayer(i);
      if (currLayer->getType() != frLayerTypeEnum::ROUTING) {
        continue;
      }
      for (auto &net: getNets()) {
        for (auto &pin: net->getPins(i)) {
          checkMetalShape_main(pin.get());
        }
      }
    }
  }
}
