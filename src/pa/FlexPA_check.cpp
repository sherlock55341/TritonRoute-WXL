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

  // width enclosure
  // bool isWidthEnclosed = false;
  // frCoord widthX1 = bp.x();
  // frCoord widthX2 = bp.x();
  // frCoord widthY1 = bp.y();
  // frCoord widthY2 = bp.y();

  // if (dir == frDirEnum::E || dir == frDirEnum::W) {
  //   widthY1 += width / 2;
  //   widthY2 -= width / 2;
  // } else if (dir == frDirEnum::N || dir == frDirEnum::S) {
  //   widthX1 += width / 2;
  //   widthX2 -= width / 2;
  // }
  // gtl::point_data<frCoord> widthPt1(widthX1, widthY1);
  // gtl::point_data<frCoord> widthPt2(widthX2, widthY2);
  // for (auto &layerPoly: layerPolys) {
  //   if (gtl::contains(layerPoly, widthPt1) && gtl::contains(layerPoly, widthPt2)) {
  //     isWidthEnclosed = true;
  //     break;
  //   }
  // }

  // check width
  // return (outside && isWidthEnclosed);
  return outside;
}

void FlexPA::prepPoint_pin_checkPoint_print_helper(frAccessPoint* ap, frPin* pin, frInstTerm* instTerm,
                                                   frDirEnum dir, int typeGC, int typeDRC,
                                                   frPoint bp, frPoint ep, frViaDef* viaDef) {
  //double dbu = getDesign()->getTopBlock()->getDBUPerUU();
  // type == 1 clean; type == 2 drc
  if (typeDRC != -1) { // compare mode
    if (typeGC == 1 && typeDRC == 2) {
      cout <<"  gcmisses";
    } else if (typeGC == 2 && typeDRC == 1) {
      cout <<"  gcfalsealarm";
    } else {
      return;
    }
  } else { // pure gc mode
    if (typeGC == 1) {
      cout <<"  gcclean";
    } else if (typeGC == 2) {
      cout <<"  gcdirty";
    } else {
      return;
    }
  }
  if (viaDef) {
    cout <<"via";
  } else {
    cout <<"seg";
  }
  frTransform xform, revertCellXForm;
  if (instTerm) {
    frInst* inst = instTerm->getInst();
    inst->getTransform(xform);
    revertCellXForm.set(-xform.xOffset(), -xform.yOffset());
    revertCellXForm.set(frcR0);
    bp.transform(revertCellXForm);
    ep.transform(revertCellXForm);
  }
  frPoint transSP, transEP;
  if (bp < ep) {
    transSP = bp;
    transEP = ep;
  } else {
    transSP = ep;
    transEP = bp;
  }
  map<frOrientEnum, string> orient2Name = {{frcR0, "R0"},
                                           {frcR90, "R90"},
                                           {frcR180, "R180"},
                                           {frcR270, "R270"},
                                           {frcMY, "MY"},
                                           {frcMXR90, "MX90"},
                                           {frcMX, "MX"},
                                           {frcMYR90, "MY90"}};
  if (viaDef) {
    cout <<" " << instTerm->getInst()->getRefBlock()->getName() << " "
         << instTerm->getTerm()->getName() << " " << viaDef->getName() << " "
         << bp.x() << " " << bp.y()
         << " " << orient2Name[instTerm->getInst()->getOrient()] << "\n";
  } else {
    frCoord layerWidth = getDesign()->getTech()->getLayer(ap->getLayerNum())->getWidth();
    if (transSP.x() == transEP.x()) {
      cout << " " << instTerm->getInst()->getRefBlock()->getName() << " "
           << instTerm->getTerm()->getName() << " "
           << transSP.x() << " " << transSP.y() - layerWidth / 2 << " "
           << transEP.x() << " " << transEP.y() + layerWidth / 2 << " "
           << orient2Name[instTerm->getInst()->getOrient()]      << " "
           << getDesign()->getTech()->getLayer(ap->getLayerNum())->getName() << "\n";
    } else {
      cout << " " << instTerm->getInst()->getRefBlock()->getName() << " "
           << instTerm->getTerm()->getName() << " "
           << transSP.x() - layerWidth / 2 << " " << transSP.y() << " "
           << transEP.x() + layerWidth / 2 << " " << transEP.y() << " "
           << orient2Name[instTerm->getInst()->getOrient()]      << " "
           << getDesign()->getTech()->getLayer(ap->getLayerNum())->getName() << "\n";
    }
  }
}

void FlexPA::prepPoint_pin_checkPoint_planar(frAccessPoint* ap,
                                             const vector<gtl::polygon_90_data<frCoord> > &layerPolys,
                                             frDirEnum dir,
                                             frPin* pin, frInstTerm* instTerm) {
  bool enableOutput = false;
  //bool enableOutput = true;
  //bool compMode = false;
  frPoint bp, ep;
  ap->getPoint(bp);
  // skip viaonly access
  if (!ap->hasAccess(dir)) {
    //if (enableOutput) {
    //  prepPoint_pin_checkPoint_print_helper(ap, pin, instTerm, dir, 0, -1, bp, ep, nullptr);
    //}
    return;
  }
  const auto cell = pinAccessCell(instTerm);
  const bool isStdCellPin = cell == PinAccessCell::standard;
  // if (DBPROCESSNODE == "GF14_13M_3Mx_2Cx_4Kx_2Hx_2Gx_LB") {

  // } else {
    bool isOutSide = prepPoint_pin_checkPoint_planar_ep(ep, layerPolys, bp, ap->getLayerNum(), dir);
    // skip if two width within shape for standard cell
    if (isStdCellPin && !isOutSide) {
      ap->setAccess(dir, false);
      if (enableOutput) {
        prepPoint_pin_checkPoint_print_helper(ap, pin, instTerm, dir, 0, -1, bp, ep, nullptr);
      }
      return;
    }
  // }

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

  // old drcWorker
  int typeDRC = -1;
  // if (compMode) {
  //   std::vector<frBlockObject*> pinObjs;
  //   std::set<frBlockObject*> pinObjSet;
  //   {
  //     frBox box;
  //     frInst* inst = nullptr;
  //     if (instTerm) {
  //       inst = instTerm->getInst();
  //       instTerm->getInst()->getBoundaryBBox(box);
  //     }
  //     auto regionQuery = design->getRegionQuery();
  //     std::vector<rq_rptr_value_t<frBlockObject> > queryResult;
  //     for (auto layerNum = design->getTech()->getBottomLayerNum(); layerNum <= design->getTech()->getTopLayerNum(); ++layerNum) {
  //       queryResult.clear();
  //       regionQuery->query(box, layerNum, queryResult);
  //       for (auto &[objBox, objPtr]: queryResult) {
  //         auto it = pinObjSet.find(objPtr);
  //         if (it == pinObjSet.end()) {
  //           if ((objPtr->typeId() == frcInstTerm && (static_cast<frInstTerm*>(objPtr))->getInst() == inst) ||
  //               (objPtr->typeId() == frcInstBlockage && (static_cast<frInstBlockage*>(objPtr)->getInst() == inst))) {
  //             pinObjs.push_back(objPtr);
  //           }
  //           pinObjSet.insert(objPtr);
  //         }
  //       }
  //     }
  //   }
  //   pinObjs.push_back(ps.get());
  //   DRCWorker drcWorker(design, pinObjs);
  //   drcWorker.init();
  //   drcWorker.setup();
  //   drcWorker.check();
  //   if (drcWorker.getViolations().empty()) {
  //     typeDRC = 1;
  //   } else {
  //     typeDRC = 2;
  //   }
  // }

  // new gcWorker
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

  int typeGC  = 0;
  if (gcWorker.getMarkers().empty()) {
    ap->setAccess(dir, true);
    // if (instTerm->getInst()->getRefBlock()->getName() == string("gf14_1rw_d128_w116_m2_bit_mod") && pin->getTerm()->getName() == string("EMAS")) {
    //     cout << " @@@ debug @@@ here1" << endl;
    //     cout << " bp (" << bp.x() / 2000.0 << ", " << bp.y() / 2000.0 << ")\n";
    //     cout << " ep (" << ep.x() / 2000.0 << ", " << ep.y() / 2000.0 << ")\n";
    // }
    // if (instTerm->getInst()->getRefBlock()->getName() == string("gf14_1rw_d128_w116_m2_bit_mod") && pin->getTerm()->getName() == string("CEN")) {
    //     cout << " @@@ debug @@@ here1 CEN" << endl;
    //     cout << " bp (" << bp.x() / 2000.0 << ", " << bp.y() / 2000.0 << ")\n";
    //     cout << " ep (" << ep.x() / 2000.0 << ", " << ep.y() / 2000.0 << ")\n";
    // }
    typeGC = 1;
  } else {
    // if (instTerm->getInst()->getRefBlock()->getName() == string("gf14_1rw_d128_w116_m2_bit_mod") && pin->getTerm()->getName() == string("EMAS")) {
    //   cout << "inst: " << instTerm->getInst()->getName() << ", isStdCellPin = " << isStdCellPin << endl;
    //   cout << " bp (" << bp.x() / 2000.0 << ", " << bp.y() / 2000.0 << ")\n";
    //   cout << " ep (" << ep.x() / 2000.0 << ", " << ep.y() / 2000.0 << ")\n";
    //   for (auto &marker: gcWorker.getMarkers()) {
    //     cout << " @@@ debug @@@ " << (int)marker->getConstraint()->typeId() << endl;
    //     frBox bbox;
    //     marker->getBBox(bbox);
    //     cout << "    (" << bbox.left() / 2000.0 << ", " << bbox.bottom() / 2000.0 << ") - ("
    //          << bbox.right() / 2000.0 << ", " << bbox.top() / 2000.0 << ")\n";
    //     for (auto src: marker->getSrcs()) {
    //       if (src) {
    //         cout << "      " << (int)src->typeId() << endl;
    //         if (src->typeId() == frcNet) {
    //           cout << "        " << static_cast<frNet*>(src)->getName() << endl;
    //         }
    //       } else {
    //         cout << "      nullptr\n";
    //       }
    //     }
    //   }
    // }
    ap->setAccess(dir, false);
    typeGC = 2;
  }
  if (enableOutput) {
    prepPoint_pin_checkPoint_print_helper(ap, pin, instTerm, dir, typeGC, typeDRC, bp, ep, nullptr);
  }
}

void FlexPA::prepPoint_pin_checkPoint_via(frAccessPoint* ap,
                                          const gtl::polygon_90_set_data<frCoord> &polyset,
                                          frDirEnum dir,
                                          frPin* pin, frInstTerm* instTerm) {
  //bool enableOutput = false;
  //bool enableOutput = true;
  //bool compMode = false;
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
  //for (auto &[idx, viaDef]: viaDefs) {
  //  auto via = make_unique<frVia>(viaDef);
  //  via->setOrigin(bp);
  //  via->getLayer1BBox(box);
  //  gtl::rectangle_data<frCoord> viarect(box.left(), box.bottom(), box.right(), box.top());
  //  auto viarectArea = gtl::area(viarect);
  //  using namespace boost::polygon::operators;
  //  auto intersection = polyset & viarect;
  //  auto intersectionArea = gtl::area(intersection);
  //  //cout <<"@@@?????" <<endl;
  //  if (viainpin && intersectionArea < viarectArea) {
  //      continue;
  //  }
  //  auto nonEnclosedArea = viarectArea - intersectionArea;
  //  //cout <<"@@@start" <<endl;
  //  if (prepPoint_pin_checkPoint_via_helper(ap, via.get(), pin, instTerm)) {
  //    //cout <<"@@@clean" <<endl;
  //    validViaDefs.insert(make_tuple(nonEnclosedArea, idx, viaDef));
  //  }
  //}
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
  bool enableOutput = false;
  // bool enableOutput = true;
  //bool compMode = false;
  frPoint bp, ep;
  ap->getPoint(bp);
  //auto layerNum = ap->getLayerNum();

  if (instTerm && instTerm->hasNet()) {
    via->addToNet(instTerm->getNet());
  } else {
    via->addToPin(pin);
  }

  // old drcWorker
  int typeDRC = -1;
  // if (compMode) {
  //   std::vector<frBlockObject*> pinObjs;
  //   std::set<frBlockObject*> pinObjSet;
  //   {
  //     frBox box;
  //     frInst* inst = nullptr;
  //     if (instTerm) {
  //       inst = instTerm->getInst();
  //       instTerm->getInst()->getBoundaryBBox(box);
  //     }
  //     auto regionQuery = design->getRegionQuery();
  //     std::vector<rq_rptr_value_t<frBlockObject> > queryResult;
  //     for (auto layerNum = design->getTech()->getBottomLayerNum(); layerNum <= design->getTech()->getTopLayerNum(); ++layerNum) {
  //       queryResult.clear();
  //       regionQuery->query(box, layerNum, queryResult);
  //       for (auto &[objBox, objPtr]: queryResult) {
  //         auto it = pinObjSet.find(objPtr);
  //         if (it == pinObjSet.end()) {
  //           if ((objPtr->typeId() == frcInstTerm && (static_cast<frInstTerm*>(objPtr))->getInst() == inst) ||
  //               (objPtr->typeId() == frcInstBlockage && (static_cast<frInstBlockage*>(objPtr)->getInst() == inst))) {
  //             pinObjs.push_back(objPtr);
  //           }
  //           pinObjSet.insert(objPtr);
  //         }
  //       }
  //     }
  //   }
  //   pinObjs.push_back(via);
  //   DRCWorker drcWorker(design, pinObjs);
  //   drcWorker.addIgnoredConstraintType(frConstraintTypeEnum::frcAreaConstraint);
  //   drcWorker.init();
  //   drcWorker.setup();
  //   drcWorker.check();
  //   if (drcWorker.getViolations().empty()) {
  //     typeDRC = 1;
  //   } else {
  //     typeDRC = 2;
  //   }
  // }

  // new gcWorker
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

  int typeGC  = 0;
  bool sol = false;
  if (gcWorker.getMarkers().empty()) {
    typeGC = 1;
    sol = true;
  } else {
    typeGC = 2;
  }
  if (enableOutput) {
    // if (instTerm->getInst()->getName() == string("_14797_") && instTerm->getTerm()->getName() == string("Y")) {
      prepPoint_pin_checkPoint_print_helper(ap, pin, instTerm, frDirEnum::U, typeGC, typeDRC, bp, ep, via->getViaDef());
      //if (typeGC == 2) {
      //  for (auto &marker: gcWorker.getMarkers()) {
      //    frBox bbox;
      //    marker.get()->getBBox(bbox);
      //    cout << "  violation on layer " << marker.get()->getLayerNum()
      //         << ", bbox = (" << bbox.left() / 2000.0 << ", " << bbox.bottom() / 2000.0 << ") - (" << bbox.right() / 2000.0 << ", " << bbox.top() / 2000.0 << ")"
      //         << ", constraint enum = " << int(marker.get()->getConstraint()->typeId()) << "\n";
      //  }
      //}
    // }
  }
  return sol;
}

void FlexPA::prepPoint_pin_checkPoint(frAccessPoint* ap,
                                      const gtl::polygon_90_set_data<frCoord> &polyset,
                                      const vector<gtl::polygon_90_data<frCoord> > &polys,
                                      frPin* pin, frInstTerm* instTerm) {
  bool enableOutput = false;
  // bool enableOutput = true;
  if (enableOutput) {
    double dbu = getDesign()->getTopBlock()->getDBUPerUU();
    frPoint pt;
    ap->getPoint(pt);
    cout <<"checking ap@( " <<pt.x() / dbu <<" " <<pt.y() / dbu <<" ) "
         <<getDesign()->getTech()->getLayer(ap->getLayerNum())->getName() <<" , cost="
         <<ap->getCost() <<endl;
    //if (pt.x() != 28.8 * 2000 && pt.y() != 125.26 * 2000) {
    //  return;
    //}
  }
  /*
  frPoint bp, ep;
  ap->getPoint(bp);
  bool boundaryPlanrFound = false;
  if (!prepPoint_pin_checkPoint_planar_ep(ep, polys, bp, ap->getLayerNum(), frDirEnum::W, 1)) {
    ap->setAccess(frDirEnum::W, false);
  } else {
    boundaryPlanrFound = true;
  }
  if (!prepPoint_pin_checkPoint_planar_ep(ep, polys, bp, ap->getLayerNum(), frDirEnum::E, 1)) {
    ap->setAccess(frDirEnum::E, false);
  } else {
    boundaryPlanrFound = true;
  }
  if (!prepPoint_pin_checkPoint_planar_ep(ep, polys, bp, ap->getLayerNum(), frDirEnum::S, 1)) {
    ap->setAccess(frDirEnum::S, false);
  } else {
    boundaryPlanrFound = true;
  }
  if (!prepPoint_pin_checkPoint_planar_ep(ep, polys, bp, ap->getLayerNum(), frDirEnum::N, 1)) {
    ap->setAccess(frDirEnum::N, false);
  } else {
    boundaryPlanrFound = true;
  }

  if (!boundaryPlanrFound) {
    ap->setAccess(frDirEnum::W, true);
    ap->setAccess(frDirEnum::E, true);
    ap->setAccess(frDirEnum::S, true);
    ap->setAccess(frDirEnum::N, true);
  }
  */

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
