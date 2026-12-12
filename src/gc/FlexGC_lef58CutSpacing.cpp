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

frCoord FlexGCWorker::checkLef58CutSpacing_getMaxSpcVal(frLef58CutSpacingConstraint* con) {
  frCoord maxSpcVal = 0;
  if (con) {
    maxSpcVal = con->getCutSpacing();
    if (con->hasAdjacentCuts()) {
      maxSpcVal = std::max(maxSpcVal, con->getCutWithin());
    }
  }
  return maxSpcVal;
}

void FlexGCWorker::checkLef58CutSpacing_main(gcRect* rect1, gcRect* rect2, frLef58CutSpacingConstraint* con) {
  // skip if same obj
  if (rect1 == rect2) {
    return;
  }
  // skip if con is same net rule but the two objs are diff net
  if (con->isSameNet() && rect1->getNet() != rect2->getNet()) {
    return;
  }

  gtl::rectangle_data<frCoord> markerRect(*rect1);
  auto distX = gtl::euclidean_distance(markerRect, *rect2, gtl::HORIZONTAL);
  auto distY = gtl::euclidean_distance(markerRect, *rect2, gtl::VERTICAL);

  gtl::generalized_intersect(markerRect, *rect2);
  auto prlX = gtl::delta(markerRect, gtl::HORIZONTAL);
  auto prlY = gtl::delta(markerRect, gtl::VERTICAL);

  if (distX) {
    prlX = -prlX;
  }
  if (distY) {
    prlY = -prlY;
  }

  if (con->hasSecondLayer()) {
    checkLef58CutSpacing_spc_layer(rect1, rect2, markerRect, con);
  } else if (con->hasAdjacentCuts()) {
    checkLef58CutSpacing_spc_adjCut(rect1, rect2, markerRect, con);
  } else {
    cout << "Warning: Unsupported LEF58_SPACING rule for cut layer, skipped...\n";
  }
}

bool FlexGCWorker::checkLef58CutSpacing_spc_hasAdjCuts(gcRect* rect, frLef58CutSpacingConstraint* con) {
  auto layerNum = rect->getLayerNum();
  auto layer = getDesign()->getTech()->getLayer(layerNum);

  // // rect is obs larger than min. size cut, must check against cutWithin
  // if (rect->getNet()->getOwner() &&
  //     (rect->getNet()->getOwner()->typeId() == frcInstBlockage ||
  //      rect->getNet()->getOwner()->typeId() == frcBlockage) &&
  //     rect->width() > int(layer->getWidth())) {
  //   return true;
  // }

  auto conCutClassIdx = con->getCutClassIdx();

  auto cutWithinSquare = con->getCutWithin();
  box_t queryBox;
  myBloat(*rect, cutWithinSquare, queryBox);
  cutWithinSquare *= cutWithinSquare;
  auto &workerRegionQuery = getWorkerRegionQuery();
  vector<rq_rptr_value_t<gcRect> > result;
  workerRegionQuery.queryMaxRectangle(queryBox, layerNum, result);
  int reqNumCut = con->getAdjacentCuts();
  int cnt = -1;
  gtl::point_data<frCoord> center1, center2;
  gtl::center(center1, *rect);
  // count adj cuts
  for (auto &[objBox, ptr]: result) {
    frCoord distSquare = 0;
    if (con->isCenterToCenter()) {
      gtl::center(center2, *ptr);
      distSquare = gtl::distance_squared(center1, center2);
    } else {
      distSquare = gtl::square_euclidean_distance(*rect, *ptr);
    }
    if (distSquare >= cutWithinSquare) {
      continue;
    }
    // // if target is a cut blockage shape larger than min. size, assume it is a blockage from MACRO
    // if (ptr->getNet()->getOwner() &&
    //     (ptr->getNet()->getOwner()->typeId() == frcInstBlockage ||
    //      ptr->getNet()->getOwner()->typeId() == frcBlockage) &&
    //     ptr->width() > int(layer->getWidth())) {
    //   cnt += reqNumCut;
    // } else {
    //   cnt++;
    // }

    auto cutClassIdx = layer->getCutClassIdx(ptr->width(), ptr->length());
    if (cutClassIdx == conCutClassIdx) {
      cnt++;
    }
  }
  if (cnt >= reqNumCut) {
    return true;
  } else {
    return false;
  }
}

bool FlexGCWorker::checkLef58CutSpacing_spc_hasTwoCuts(gcRect* rect1,
                                                       gcRect* rect2,
                                                       frLef58CutSpacingConstraint* con) {
  if (checkLef58CutSpacing_spc_hasTwoCuts_helper(rect1, con) && checkLef58CutSpacing_spc_hasTwoCuts_helper(rect2, con)) {
    return true;
  } else {
    return false;
  }
}

bool FlexGCWorker::checkLef58CutSpacing_spc_hasTwoCuts_helper(gcRect* rect,
                                                              frLef58CutSpacingConstraint* con) {
  auto layerNum = rect->getLayerNum();
  auto layer = getDesign()->getTech()->getLayer(layerNum);

  // // rect is obs larger than min. size cut, must check against cutWithin
  // if (rect->getNet()->getOwner() &&
  //     (rect->getNet()->getOwner()->typeId() == frcInstBlockage ||
  //      rect->getNet()->getOwner()->typeId() == frcBlockage) &&
  //     rect->width() > int(layer->getWidth())) {
  //   return true;
  // }

  auto conCutClassIdx = con->getCutClassIdx();

  auto cutWithinSquare = con->getCutWithin();
  box_t queryBox;
  myBloat(*rect, cutWithinSquare, queryBox);
  cutWithinSquare *= cutWithinSquare;
  auto &workerRegionQuery = getWorkerRegionQuery();
  vector<rq_rptr_value_t<gcRect> > result;
  workerRegionQuery.queryMaxRectangle(queryBox, layerNum, result);
  int reqNumCut = con->getTwoCuts();
  int cnt = -1;
  gtl::point_data<frCoord> center1, center2;
  gtl::center(center1, *rect);
  // count adj cuts
  for (auto &[objBox, ptr]: result) {
    frCoord distSquare = 0;
    if (con->isCenterToCenter()) {
      gtl::center(center2, *ptr);
      distSquare = gtl::distance_squared(center1, center2);
    } else {
      distSquare = gtl::square_euclidean_distance(*rect, *ptr);
    }
    if (distSquare >= cutWithinSquare) {
      continue;
    }
    // // if target is a cut blockage shape larger than min. size, assume it is a blockage from MACRO
    // if (ptr->getNet()->getOwner() &&
    //     (ptr->getNet()->getOwner()->typeId() == frcInstBlockage ||
    //      ptr->getNet()->getOwner()->typeId() == frcBlockage) &&
    //     ptr->width() > int(layer->getWidth())) {
    //   cnt += reqNumCut;
    // } else {
    //   cnt++;
    // }

    auto cutClassIdx = layer->getCutClassIdx(ptr->width(), ptr->length());
    if (cutClassIdx == conCutClassIdx) {
      cnt++;
    }
    // if (center1.x() == 692782 && center1.y() == 618112) {
    //   cout << "  @@@ debug: cutClassIdx = " << cutClassIdx << ", conCutClassIdx = " << conCutClassIdx << endl;
    // }
  }

  // if (center1.x() == 692782 && center1.y() == 618112) {
  //   cout << "  @@@ debug: cnt = " << cnt << ", reqNumCut = " << reqNumCut << endl;
  // }

  if (cnt >= reqNumCut) {
    // cout << "meet twoCuts\n";
    return true;
  } else {
    return false;
  }
}

frCoord FlexGCWorker::checkLef58CutSpacing_spc_getReqSpcVal(gcRect* ptr1, gcRect* ptr2, frLef58CutSpacingConstraint* con) {
  frCoord maxSpcVal = 0;
  if (con) {
    maxSpcVal = con->getCutSpacing();
    if (con->hasAdjacentCuts()) {
      auto owner = ptr1->getNet()->getOwner();
      auto ptr1LayerNum = ptr1->getLayerNum();
      auto ptr1Layer = getDesign()->getTech()->getLayer(ptr1LayerNum);
      if (owner && (owner->typeId() == frcInstBlockage || owner->typeId() == frcBlockage) && ptr1->width() > int(ptr1Layer->getWidth())) {
        maxSpcVal = con->getCutWithin();
      }
      owner = ptr2->getNet()->getOwner();
      auto ptr2LayerNum = ptr2->getLayerNum();
      auto ptr2Layer = getDesign()->getTech()->getLayer(ptr2LayerNum);
      if (owner && (owner->typeId() == frcInstBlockage || owner->typeId() == frcBlockage) && ptr2->width() > int(ptr2Layer->getWidth())) {
        maxSpcVal = con->getCutWithin();
      }
    }
  }
  return maxSpcVal;
}

// only works for GF14 syntax (i.e., TWOCUTS), not full rule support
void FlexGCWorker::checkLef58CutSpacing_spc_adjCut(gcRect* rect1,
                                                   gcRect* rect2,
                                                   const gtl::rectangle_data<frCoord> &markerRect,
                                                   frLef58CutSpacingConstraint* con) {
  // bool enableOutput = true;
  bool enableOutput = false;

  auto layerNum = rect1->getLayerNum();
  auto net1 = rect1->getNet();
  auto net2 = rect2->getNet();
  // auto reqSpcVal = con->getCutSpacing();
  // auto reqSpcValSquare = reqSpcVal * reqSpcVal;

  bool isSkip = true;
  if (checkLef58CutSpacing_spc_hasAdjCuts(rect1, con)) {
    isSkip = false;
  }
  if (con->hasTwoCuts() && checkLef58CutSpacing_spc_hasTwoCuts(rect1, rect2, con)) {
    isSkip = false;
  }
  // skip only when neither adjCuts nor twoCuts is satisfied
  if (isSkip) {
    return;
  }
  // cout << "here\n";

  if (con->hasExactAligned()) {
    cout << "Warning: unsupported branch EXACTALIGNED in checkLef58CutSpacing_spc_adjCut\n";
    return;
  }
  if (con->isExceptSamePGNet()) {
    cout << "Warning: unsupported branch EXCEPTSAMEPGNET in checkLef58CutSpacing_spc_adjCut\n";
    return;
  }
  if (con->hasExceptAllWithin()) {
    cout << "Warning: unsupported branch EXCEPTALLWITHIN in checkLef58CutSpacing_spc_adjCut\n";
    return;
  }
  if (con->isToAll()) {
    cout << "Warning: unsupported branch TO ALL in checkLef58CutSpacing_spc_adjCut\n";
    return;
  }
  if (con->isNoPrl()) {
    cout << "Warning: unsupported branch NOPRL in checkLef58CutSpacing_spc_adjCut\n";
    return;
  }
  if (con->hasEnclosure()) {
    cout << "Warning: unsupported branch ENCLOSURE in checkLef58CutSpacing_spc_adjCut\n";
    return;
  }
  if (con->isSideParallelOverlap()) {
    cout << "Warning: unsupported branch SIDEPARALLELOVERLAP in checkLef58CutSpacing_spc_adjCut\n";
    return;
  }
  if (con->isSameMask()) {
    cout << "Warning: unsupported branch SAMEMASK in checkLef58CutSpacing_spc_adjCut\n";
    return;
  }

  // start checking
  if (con->hasExactAligned()) {
    ;
  }
  if (con->isExceptSamePGNet()) {
    ;
  }
  if (con->hasExceptAllWithin()) {
    ;
  }
  if (con->hasEnclosure()) {
    ;
  }
  if (con->isNoPrl()) {
    ;
  }
  if (con->isSameMask()) {
    ;
  }

  auto reqSpcValSquare = checkLef58CutSpacing_spc_getReqSpcVal(rect1, rect2, con);
  reqSpcValSquare *= reqSpcValSquare;

  gtl::point_data<frCoord> center1, center2;
  gtl::center(center1, *rect1);
  gtl::center(center2, *rect2);
  frCoord distSquare = 0;
  if (con->isCenterToCenter()) {
    distSquare = gtl::distance_squared(center1, center2);
  } else {
    distSquare = gtl::square_euclidean_distance(*rect1, *rect2);
  }
  if (distSquare >= reqSpcValSquare) {
    return;
  }
  // no violation if fixed shapes
  if (rect1->isFixed() && rect2->isFixed()) {
    return;
  }

  auto marker = make_unique<frMarker>();
  frBox box(gtl::xl(markerRect), gtl::yl(markerRect), gtl::xh(markerRect), gtl::yh(markerRect));
  marker->setBBox(box);
  marker->setLayerNum(layerNum);
  marker->setConstraint(con);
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
      cout <<"CutSpc@(" <<gtl::xl(markerRect) / dbu <<", " <<gtl::yl(markerRect) / dbu <<") ("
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
      // cout << "  reqSpcValSquare = " << reqSpcValSquare / dbu / dbu << ", distSquare = " << distSquare / dbu / dbu << endl;
    }
  }

}

// only works for GF14 syntax, not full rule support
void FlexGCWorker::checkLef58CutSpacing_spc_layer(gcRect* rect1,
                                                  gcRect* rect2,
                                                  const gtl::rectangle_data<frCoord> &markerRect,
                                                  frLef58CutSpacingConstraint* con) {
  bool enableOutput = false;

  auto layerNum = rect1->getLayerNum();
  auto secondLayerNum = rect2->getLayerNum();
  auto net1 = rect1->getNet();
  auto net2 = rect2->getNet();
  auto reqSpcVal = con->getCutSpacing();
  auto reqSpcValSquare = reqSpcVal * reqSpcVal;

  // skip unsupported rule branch
  if (con->isStack()) {
    cout << "Warning: unsupported branch STACK in checkLef58CutSpacing_spc_layer\n";
    return;
  } else if (con->hasOrthogonalSpacing()) {
    cout << "Warning: unsupported branch ORTHOGONALSPACING in checkLef58CutSpacing_spc_layer\n";
    return;
  } else if (con->hasCutClass()) {
      ;
    if (con->isShortEdgeOnly()) {
      cout << "Warning: unsupported branch SHORTEDGEONLY in checkLef58CutSpacing_spc_layer\n";
      return;
    } else if (con->isConcaveCorner()) {
      if (con->hasWidth()) {
        cout << "Warning: unsupported branch WIDTH in checkLef58CutSpacing_spc_layer\n";
      } else if (con->hasParallel()) {
        cout << "Warning: unsupported branch PARALLEL in checkLef58CutSpacing_spc_layer\n";
      } else if (con->hasEdgeLength()) {
        cout << "Warning: unsupported branch EDGELENGTH in checkLef58CutSpacing_spc_layer\n";
      }
    } else if (con->hasExtension()) {
      cout << "Warning: unsupported branch EXTENSION in checkLef58CutSpacing_spc_layer\n";
    } else if (con->hasNonEolConvexCorner()) {
      ;
    } else if (con->hasAboveWidth()) {
      cout << "Warning: unsupported branch ABOVEWIDTH in checkLef58CutSpacing_spc_layer\n";
    } else if (con->isMaskOverlap()) {
      cout << "Warning: unsupported branch MASKOVERLAP in checkLef58CutSpacing_spc_layer\n";
    } else if (con->isWrongDirection()) {
      cout << "Warning: unsupported branch WRONGDIRECTION in checkLef58CutSpacing_spc_layer\n";
    }
  }

  // start checking
  if (con->isStack()) {
    ;
  } else if (con->hasOrthogonalSpacing()) {
    ;
  } else if (con->hasCutClass()) {
    auto conCutClassIdx = con->getCutClassIdx();
    auto cutClassIdx = getDesign()->getTech()->getLayer(layerNum)->getCutClassIdx(rect1->width(), rect1->length());
    if (cutClassIdx != conCutClassIdx) {
      // cout << "cutClassIdx mismatch, conCutClassIdx = " << conCutClassIdx << ", cutClassIdx = " << cutClassIdx << "\n";
      return;
    }

    if (con->isShortEdgeOnly()) {
      ;
    } else if (con->isConcaveCorner()) {
      // skip if rect2 does not contains rect1
      if (!gtl::contains(*rect2, *rect1)) {
        return;
      }
      // query segment corner using the rect, not efficient, but code is cleaner
      box_t queryBox(point_t(gtl::xl(*rect2), gtl::yl(*rect2)),
                     point_t(gtl::xh(*rect2), gtl::yh(*rect2)));
      vector<pair<segment_t, gcSegment*> > results;
      auto &workerRegionQuery = getWorkerRegionQuery();
      workerRegionQuery.queryPolygonEdge(queryBox, secondLayerNum, results);
      for (auto &[boostSeg, gcSeg]: results) {
        auto corner = gcSeg->getLowCorner();
        if (corner->getType() != frCornerTypeEnum::CONCAVE) {
          continue;
        }
        // exclude non-rect-boundary case
        if ((corner->x() != gtl::xl(*rect2) && corner->x() != gtl::xh(*rect2)) &&
            (corner->y() != gtl::yl(*rect2) && corner->y() != gtl::yh(*rect2))) {
          continue;
        }
        gtl::rectangle_data<frCoord> markerRect(corner->x(), corner->y(), corner->x(), corner->y());
        gtl::generalized_intersect(markerRect, *rect1);

        frCoord distSquare = 0;
        if (con->isCenterToCenter()) {
          gtl::point_data<frCoord> center1;
          gtl::center(center1, *rect1);
          distSquare = gtl::distance_squared(center1, corner->getNextEdge()->low());
        } else {
          distSquare = gtl::square_euclidean_distance(*rect1, corner->getNextEdge()->low());
        }
        if (distSquare >= reqSpcValSquare) {
          continue;
        }

        if (rect1->isFixed() && corner->isFixed()) {
          continue;
        }
        // this should only happen between samenet
        auto marker = make_unique<frMarker>();
        frBox box(gtl::xl(markerRect), gtl::yl(markerRect), gtl::xh(markerRect), gtl::yh(markerRect));
        marker->setBBox(box);
        marker->setLayerNum(layerNum);
        marker->setConstraint(con);
        marker->addSrc(net1->getOwner());
        marker->addVictim(net1->getOwner(), make_tuple(layerNum,
                                                       frBox(gtl::xl(*rect1), gtl::yl(*rect1), gtl::xh(*rect1), gtl::yh(*rect1)),
                                                       rect1->isFixed()));
        marker->addSrc(net2->getOwner());
        marker->addAggressor(net2->getOwner(), make_tuple(secondLayerNum,
                                                          frBox(corner->x(), corner->y(), corner->x(), corner->y()),
                                                          corner->isFixed()));
        if (addMarker(marker)) {
          if (enableOutput) {
            double dbu = getDesign()->getTopBlock()->getDBUPerUU();
            cout <<"CutSpc@(" <<gtl::xl(markerRect) / dbu <<", " <<gtl::yl(markerRect) / dbu <<") ("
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
    } else if (con->hasExtension()) {
      ;
    } else if (con->hasNonEolConvexCorner()) {
      // skip if rect2 does not contains rect1
      if (!gtl::contains(*rect2, *rect1)) {
        return;
      }
      // query segment corner using the rect, not efficient, but code is cleaner
      box_t queryBox(point_t(gtl::xl(*rect2), gtl::yl(*rect2)),
                     point_t(gtl::xh(*rect2), gtl::yh(*rect2)));
      vector<pair<segment_t, gcSegment*> > results;
      auto &workerRegionQuery = getWorkerRegionQuery();
      workerRegionQuery.queryPolygonEdge(queryBox, secondLayerNum, results);
      for (auto &[boostSeg, gcSeg]: results) {
        auto corner = gcSeg->getLowCorner();
        if (corner->getType() != frCornerTypeEnum::CONVEX) {
          continue;
        }

        // skip for EOL corner
        bool isPrevEdgeEOL = false;
        bool isNextEdgeEOL = false;

        // check curr and prev form an EOL edge
        if (corner->getPrevCorner()->getType() == frCornerTypeEnum::CONVEX) {
          if (con->hasMinLength()) {
            // not EOL if minLength is not satisfied
            if (gtl::length(*(corner->getNextEdge())) < con->getMinLength() ||
                gtl::length(*(corner->getPrevCorner()->getPrevEdge())) < con->getMinLength()) {
              isPrevEdgeEOL = false;
            } else {
              isPrevEdgeEOL = true;
            }
          } else {
            isPrevEdgeEOL = true;
          }
        } else {
          isPrevEdgeEOL = false;
        }
        // check curr and next form an EOL edge
        if (corner->getNextCorner()->getType() == frCornerTypeEnum::CONVEX) {
          if (con->hasMinLength()) {
            // not EOL if minLength is not satsified
            if (gtl::length(*(corner->getPrevEdge())) < con->getMinLength() ||
                gtl::length(*(corner->getNextCorner()->getNextEdge())) < con->getMinLength()) {
              isNextEdgeEOL = false;
            } else {
              isNextEdgeEOL = true;
            }
          } else {
            isNextEdgeEOL = true;
          }
        } else {
          isNextEdgeEOL = false;
        }

        if (isPrevEdgeEOL && gtl::length(*(corner->getPrevEdge())) < con->getEolWidth()) {
          continue;
        }
        if (isNextEdgeEOL && gtl::length(*(corner->getNextEdge())) < con->getEolWidth()) {
          continue;
        }

        // start checking
        gtl::rectangle_data<frCoord> markerRect(corner->x(), corner->y(), corner->x(), corner->y());
        gtl::generalized_intersect(markerRect, *rect1);

        auto dx = gtl::delta(markerRect, gtl::HORIZONTAL);
        auto dy = gtl::delta(markerRect, gtl::VERTICAL);

        auto edgeX = reqSpcVal;
        auto edgeY = reqSpcVal;
        if (corner->getNextEdge()->getDir() == frDirEnum::N || corner->getNextEdge()->getDir() == frDirEnum::S) {
          edgeX = min(edgeX, int(gtl::length(*(corner->getPrevEdge()))));
          edgeY = min(edgeY, int(gtl::length(*(corner->getNextEdge()))));
        } else {
          edgeX = min(edgeX, int(gtl::length(*(corner->getNextEdge()))));
          edgeY = min(edgeY, int(gtl::length(*(corner->getPrevEdge()))));
        }
        // outside of keepout zone
        // cout << "check keepout zone, dx = " << dx << ", dy = " << dy << ", edgeX = " << edgeX << ", edgeY = " << edgeY <<"\n";
        // cout << "  corner (" << corner->x() << ", " << corner->y() << "), cutRect (" << gtl::xl(*rect1) << ", " << gtl::yl(*rect1) << ") - ("
        //                                                                              << gtl::xh(*rect1) << ", " << gtl::yh(*rect1) << ")\n";
        if (edgeX * dy + edgeY * dx >= edgeX * edgeY) {
          continue;
        }

        if (rect1->isFixed() && corner->isFixed()) {
          continue;
        }

        // this should only happen between samenet
        auto marker = make_unique<frMarker>();
        frBox box(gtl::xl(markerRect), gtl::yl(markerRect), gtl::xh(markerRect), gtl::yh(markerRect));
        marker->setBBox(box);
        marker->setLayerNum(layerNum);
        marker->setConstraint(con);
        marker->addSrc(net1->getOwner());
        marker->addVictim(net1->getOwner(), make_tuple(layerNum,
                                                       frBox(gtl::xl(*rect1), gtl::yl(*rect1), gtl::xh(*rect1), gtl::yh(*rect1)),
                                                       rect1->isFixed()));
        marker->addSrc(net2->getOwner());
        marker->addAggressor(net2->getOwner(), make_tuple(secondLayerNum,
                                                          frBox(corner->x(), corner->y(), corner->x(), corner->y()),
                                                          corner->isFixed()));
        if (addMarker(marker)) {
          // cout << "NONEOLCONVEXCORNER violation\n";
          if (enableOutput) {
            double dbu = getDesign()->getTopBlock()->getDBUPerUU();
            cout <<"CutSpc@(" <<gtl::xl(markerRect) / dbu <<", " <<gtl::yl(markerRect) / dbu <<") ("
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
    } else if (con->hasAboveWidth()) {
      ;
    } else if (con->isMaskOverlap()) {
      ;
    } else if (con->isWrongDirection()) {
      ;
    }
  }

}

// check short for every spacing rule except layer

void FlexGCWorker::checkLef58CutSpacing_main(gcRect* rect, frLef58CutSpacingConstraint* con, bool skipDiffNet) {
  // bool enableOutput = false;
  auto layerNum = rect->getLayerNum();
  auto maxSpcVal = checkLef58CutSpacing_getMaxSpcVal(con);
  box_t queryBox;
  myBloat(*rect, maxSpcVal, queryBox);

  auto &workerRegionQuery = getWorkerRegionQuery();
  vector<rq_rptr_value_t<gcRect> > result;
  if (con->hasSecondLayer()) {
    workerRegionQuery.queryMaxRectangle(queryBox, con->getSecondLayerNum(), result);
  } else {
    workerRegionQuery.queryMaxRectangle(queryBox, layerNum, result);
  }

  for (auto &[objBox, ptr]: result) {
    if (skipDiffNet && rect->getNet() != ptr->getNet()) {
      continue;
    }
    checkLef58CutSpacing_main(rect, ptr, con);
  }
}
