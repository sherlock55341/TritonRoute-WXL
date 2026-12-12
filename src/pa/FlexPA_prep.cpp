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

void FlexPA::prepPoint_pin_updateStat(const vector<unique_ptr<frAccessPoint> > &tmpAps, frPin* pin, frInstTerm* instTerm) {
  const auto cell = pinAccessCell(instTerm);
  const bool isStdCellPin = cell == PinAccessCell::standard;
  const bool isMacroCellPin = cell == PinAccessCell::macro;
  //bool hasAccess = false;
  for (auto &ap: tmpAps) {
    //if (ap->hasAccess()) {
    //  hasAccess = true;
    //}
    if (ap->hasAccess(frDirEnum::W) || ap->hasAccess(frDirEnum::E) ||
        ap->hasAccess(frDirEnum::S) || ap->hasAccess(frDirEnum::N)) {
      if (isStdCellPin) {
        #pragma omp atomic
        stdCellPinValidPlanarApCnt++;
      }
      if (isMacroCellPin) {
        #pragma omp atomic
        macroCellPinValidPlanarApCnt++;
      }
    }
    if (ap->hasAccess(frDirEnum::U)) {
      if (isStdCellPin) {
        #pragma omp atomic
        stdCellPinValidViaApCnt++;
      }
      if (isMacroCellPin) {
        #pragma omp atomic
        macroCellPinValidViaApCnt++;
      }
    }
  }
}

bool FlexPA::prepPoint_pin_helper(vector<unique_ptr<frAccessPoint> > &aps,
                                  set<pair<frPoint, frLayerNum> > &apset,
                                  vector<gtl::polygon_90_set_data<frCoord> > &pinShapes,
                                  frPin* pin, frInstTerm* instTerm, int lowerType, int upperType) {
  const auto cell = pinAccessCell(instTerm);
  const bool isStdCellPin = cell == PinAccessCell::standard;
  const bool isMacroCellPin = cell == PinAccessCell::macro;
  const bool isIOPin = cell == PinAccessCell::io;
  vector<unique_ptr<frAccessPoint> > tmpAps;
  // int prevSize = apset.size();
  // set<pair<frPoint, frLayerNum> > prevApset = apset, diffApset;
  prepPoint_pin_genPoints(tmpAps, apset, pin, instTerm, pinShapes, lowerType, upperType);
  // std::set_difference(apset.begin(), apset.end(), prevApset.begin(), prevApset.end(), std::inserter(diffApset, diffApset.end()));
  // int currSize = apset.size();
  // if (instTerm->getInst()->getName() == string("dcnt_reg_3_") && instTerm->getTerm()->getName() == string("Q")) {
  //   cout << "dcnt_reg_3_/" << instTerm->getTerm()->getName() <<" has " << currSize - prevSize
  //        << " new access points with lowerType = " << lowerType
  //        << " and upperType = " << upperType << "\n";
  //   // for (auto ap: diffApset) {
  //   //   cout << "  (" << ap.first.x() / 2000.0 << ", " << ap.first.y() / 2000.0 << ", " << ap.second << ")\n";
  //   // }
  // }
  // if (instTerm->getInst()->getRefBlock()->getName() == string("gf14_1rw_d128_w116_m2_bit_mod") && pin->getTerm()->getName() == string("EMAS")) {
  //   cout << "apset.size() " << apset.size() << endl;
  //   for (auto ap: apset) {
  //     cout << " ap (" << ap.first.x() / 2000.0 << ", " << ap.first.y() / 2000.0 << ")\n";
  //   }
  // }
  prepPoint_pin_checkPoints(tmpAps, pinShapes, pin, instTerm);
  if (isStdCellPin) {
    #pragma omp atomic
    stdCellPinGenApCnt += tmpAps.size();
  }
  if (isMacroCellPin) {
    #pragma omp atomic
    macroCellPinGenApCnt += tmpAps.size();
  }
  for (auto &ap: tmpAps) {
    // for stdcell, add (i) planar access if layerNum != VIA_ACCESS_LAYERNUM, and (ii) access if exist access
    // for macro, allow pure planar ap
    if (isStdCellPin) {
      auto layerNum = ap->getLayerNum();
      if ((layerNum == VIA_ACCESS_LAYERNUM && ap->hasAccess(frDirEnum::U)) ||
          (layerNum != VIA_ACCESS_LAYERNUM && ap->hasAccess())) {
      // if (ap->hasAccess(frDirEnum::U)) {
        aps.push_back(std::move(ap));
      }
    } else if ((isMacroCellPin || isIOPin) && ap->hasAccess()) {
      aps.push_back(std::move(ap));
    }
  }
  if (isStdCellPin && (int)aps.size() >= MINNUMACCESSPOINT_STDCELLPIN) {
    prepPoint_pin_updateStat(aps, pin, instTerm);
    // write to pa
    auto it = unique2paidx.find(instTerm->getInst());
    if (it == unique2paidx.end()) {
      cout <<"Error: prepPoint_pin_helper unique2paidx not found" <<endl;
      exit(1);
    } else {
      for (auto &ap: aps) {
        pin->getPinAccess(it->second)->addAccessPoint(ap);
      }
    }
    return true;
  }
  if (isMacroCellPin && (int)aps.size() >= MINNUMACCESSPOINT_MACROCELLPIN) {
    prepPoint_pin_updateStat(aps, pin, instTerm);
    // write to pa
    auto it = unique2paidx.find(instTerm->getInst());
    if (it == unique2paidx.end()) {
      cout <<"Error: prepPoint_pin_helper unique2paidx not found" <<endl;
      exit(1);
    } else {
      for (auto &ap: aps) {
        pin->getPinAccess(it->second)->addAccessPoint(ap);
      }
    }
    return true;
  }
  if (isIOPin && (int)aps.size() > 0) {
    // IO term pin always only have one access
    for (auto &ap: aps) {
      pin->getPinAccess(0)->addAccessPoint(ap);
    }
    return true;
  }
  return false;
}

// first create all access points with costs
void FlexPA::prepPoint_pin(frPin* pin, frInstTerm* instTerm) {
  // aps are after xform
  // before checkPoints, ap->hasAccess(dir) indicates whether to check drc
  vector<unique_ptr<frAccessPoint> > aps;
  set<pair<frPoint, frLayerNum> > apset;
  const auto cell = pinAccessCell(instTerm);
  const bool isStdCellPin = cell == PinAccessCell::standard;
  const bool isMacroCellPin = cell == PinAccessCell::macro;

  vector<gtl::polygon_90_set_data<frCoord> > pinShapes;
  prepPoint_pin_mergePinShapes(pinShapes, pin, instTerm);

  // Exhaust lower-layer choices before relaxing the upper-layer grid.
  for (auto upper : {frAccessPointEnum::frcOnGridAP, frAccessPointEnum::frcHalfGridAP,
                     frAccessPointEnum::frcCenterAP}) {
    for (auto lower : {frAccessPointEnum::frcOnGridAP, frAccessPointEnum::frcHalfGridAP,
                       frAccessPointEnum::frcCenterAP, frAccessPointEnum::frcEncOptAP}) {
      if (prepPoint_pin_helper(aps, apset, pinShapes, pin, instTerm,
                               static_cast<int>(lower), static_cast<int>(upper))) {
        return;
      }
    }
  }

  // instTerm aps are written back here if not early stopped
  // IO term aps are are written back in prepPoint_pin_helper and always early stopped
  prepPoint_pin_updateStat(aps, pin, instTerm);
  if (aps.empty()) {
    if (instTerm) {
      cout <<"Error: no ap for " <<instTerm->getInst()->getName() <<"/" <<instTerm->getTerm()->getName() <<endl;
    } else {
      cout <<"Error: no ap for PIN/" <<pin->getTerm()->getName() <<endl;
    }
    if (isStdCellPin) {
      #pragma omp atomic
      stdCellPinNoApCnt++;
    }
    if (isMacroCellPin) {
      #pragma omp atomic
      macroCellPinNoApCnt++;
    }
  } else {
    // write to pa
    auto it = unique2paidx.find(instTerm->getInst());
    if (it == unique2paidx.end()) {
      cout <<"Error: prepPoint_pin unique2paidx not found" <<endl;
      exit(1);
    } else {
      for (auto &ap: aps) {
        // if (instTerm->getInst()->getRefBlock()->getName() == string("INVP_X1F_A9PP84TR_C14") && instTerm->getTerm()->getName() == string("Y")) {
        //  double dbu = getDesign()->getTopBlock()->getDBUPerUU();
        //  frPoint pt;
        //  for (auto &ap: aps) {
        //    ap->getPoint(pt);
        //    cout <<"checked ap@(" <<pt.x() / dbu <<", " <<pt.y() / dbu <<") "
        //         <<getDesign()->getTech()->getLayer(ap->getLayerNum())->getName() <<" , cost="
        //         <<ap->getCost() <<endl;
        //  }
        // }
        pin->getPinAccess(it->second)->addAccessPoint(ap);
      }
    }
  }
}

void FlexPA::prepPoint() {
  // bool enableOutput = true;
  bool enableOutput = false;
  if (enableOutput) {
    cout <<endl;
  }
  int cnt = 0;

  omp_set_num_threads(threads);
  #pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < (int)uniqueInstances.size(); i++) {
    auto &inst = uniqueInstances[i];
    const auto cell = pinAccessCell(*inst);
    if (cell != PinAccessCell::standard && cell != PinAccessCell::macro) {
      continue;
    }
    // temporary for testing ap
    // if (inst->getRefBlock()->getMacroClass() == MacroClassEnum::BLOCK) {
    //   continue;
    // }
    for (auto &instTerm: inst->getInstTerms()) {
      // only do for normal and clock terms
      if (isSkipInstTerm(instTerm.get())) {
        continue;
      }
      for (auto &pin: instTerm->getTerm()->getPins()) {
        // tmporary
        //if (inst->getName() == string(R"(u0\/u0\/U81)") && instTerm->getTerm()->getName() == string("Y")) {
        //  ;
        //} else {
        //  continue;
        //}
        if (enableOutput) {
          cout <<"pin prep for " <<inst->getName() <<" / " <<instTerm->getTerm()->getName()
               <<" " <<inst->getRefBlock()->getName() <<" " <<inst->getOrient() <<endl;
        }
        prepPoint_pin(pin.get(), instTerm.get());
      }
      #pragma omp critical
      {
        cnt++;
        if (verbosity > 0) {
          if (cnt < 1000) {
            if (cnt % 100 == 0) {
              cout <<"  complete " <<cnt <<" pins" <<endl;
            }
          } else {
            if (cnt % 1000 == 0) {
              cout <<"  complete " <<cnt <<" pins" <<endl;
            }
          }
        }
      }
    }
  }

  //cout << "PA for IO terms\n" << flush;

  // PA for IO terms
  omp_set_num_threads(threads);
  #pragma omp parallel for schedule(dynamic)
  for (unsigned i = 0; i < getDesign()->getTopBlock()->getTerms().size(); i++) {
    //for (auto &term: getDesign()->getTopBlock()->getTerms()) { // only gcc 9  support this
    auto &term = getDesign()->getTopBlock()->getTerms()[i];
    if (term->getType() != frTermEnum::frcNormalTerm && term->getType() != frTermEnum::frcClockTerm) {
      continue;
    }
    auto net = term->getNet();
    if (net == nullptr) {
      continue;
    }
    // cout << term->getName() << endl;
    for (auto &pin: term->getPins()) {
      if (enableOutput) {
        cout << "pin prep for PIN/" << term->getName() << " " << endl;
      }
      prepPoint_pin(pin.get(), nullptr);
    }
  }

  if (verbosity > 0) {
    cout <<"  complete " <<cnt <<" pins" <<endl;
  }
}

void FlexPA::prepPattern() {
  //bool enableOutput = true;
  bool enableOutput = false;
  if (enableOutput) {
    cout <<endl;
  }

  // revert access points to origin
  uniqueInstPatterns.resize(uniqueInstances.size());

  // int cnt = 0;
  // currUniqueInstIdx = 0;
  int cnt = 0;

  omp_set_num_threads(threads);
  #pragma omp parallel for schedule(dynamic)
  for (int currUniqueInstIdx = 0; currUniqueInstIdx < (int)uniqueInstances.size(); currUniqueInstIdx++) {
    auto &inst = uniqueInstances[currUniqueInstIdx];
    if (pinAccessCell(*inst) != PinAccessCell::standard) {
      // currUniqueInstIdx++;
      continue;
    }

    prepPattern_inst(inst, currUniqueInstIdx);
    // currUniqueInstIdx++;
    #pragma omp critical
    {
      cnt++;
      if (verbosity > 0) {
        if (cnt < 1000) {
          if (cnt % 100 == 0) {
            cout <<"  complete " <<cnt <<" unique inst patterns" <<endl;
          }
        } else {
          if (cnt % 1000 == 0) {
            cout <<"  complete " <<cnt <<" unique inst patterns" <<endl;
          }
        }
      }
    }
  }
  if (verbosity > 0) {
    cout <<"  complete " <<cnt <<" unique inst patterns" <<endl;
  }

  // prep pattern for each row
  std::vector<frInst*> insts;
  std::vector<std::vector<frInst*> > instRows;
  std::vector<frInst*> rowInsts;

  auto instLocComp = [](frInst* const &a, frInst* const &b) {
    frPoint originA, originB;
    a->getOrigin(originA);
    b->getOrigin(originB);
    if (originA.y() == originB.y()) {
      return (originA.x() < originB.x());
    } else {
      return (originA.y() < originB.y());
    }
  };

  getInsts(insts);
  std::sort(insts.begin(), insts.end(), instLocComp);

  // gen rows of insts
  int prevYCoord = INT_MIN;
  int prevXEndCoord = INT_MIN;
  //if (enableOutput) {
  //  cout << "sorted insts...\n" << flush;
  //}
  frBox instBoundaryBox;
  for (auto inst: insts) {
    frPoint origin;
    inst->getOrigin(origin);
    // cout << inst->getName() << " (" << origin.x() << ", " << origin.y() << ") -- ";
    if (origin.y() != prevYCoord || origin.x() > prevXEndCoord) {
      // cout << "\n";
      if (!rowInsts.empty()) {
        instRows.push_back(rowInsts);
        rowInsts.clear();
      }
    }
    rowInsts.push_back(inst);
    prevYCoord = origin.y();
    inst->getBoundaryBBox(instBoundaryBox);
    prevXEndCoord = instBoundaryBox.right();
  }
  if (!rowInsts.empty()) {
    instRows.push_back(rowInsts);
  }

  if (enableOutput) {
    cout << "gen inst row access patterns...\n" << flush;
  }
  // choose access pattern of a row of insts
  int rowIdx = 0;
  cnt = 0;
  // for (auto &instRow: instRows) {
  omp_set_num_threads(threads);
  #pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < (int)instRows.size(); i++) {
    auto &instRow = instRows[i];
    genInstPattern(instRow);
    #pragma omp critical
    {
      if (enableOutput) {
        cout << "Row " << rowIdx << "\n" << flush;
      }
      rowIdx++;
      cnt++;
      if (verbosity > 0) {
        if (cnt < 10000) {
          if (cnt % 1000 == 0) {
            cout <<"  complete " <<cnt <<" groups" <<endl;
          }
        } else {
          if (cnt % 10000 == 0) {
            cout <<"  complete " <<cnt <<" groups" <<endl;
          }
        }
      }
    }
  }
  if (verbosity > 0) {
    cout <<"  complete " <<cnt <<" groups" <<endl;
  }

}

void FlexPA::revertAccessPoints() {
  for (auto &inst: uniqueInstances) {
    frTransform xform, revertXform;
    inst->getTransform(xform);
    revertXform.set(-xform.xOffset(), -xform.yOffset());
    revertXform.set(frcR0);

    auto paIdx = unique2paidx[inst];
    for (auto &instTerm: inst->getInstTerms()) {
      // if (isSkipInstTerm(instTerm.get())) {
      //   continue;
      // }

      for (auto &pin: instTerm->getTerm()->getPins()) {
        auto pinAccess = pin->getPinAccess(paIdx);
        for (auto &accessPoint: pinAccess->getAccessPoints()) {
          frPoint uniqueAPPoint(accessPoint->getPoint());
          uniqueAPPoint.transform(revertXform);
          accessPoint->setPoint(uniqueAPPoint);
        }
      }
    }
  }
}

// calculate which pattern to be used for each inst
// the insts must be in the same row and sorted from left to right

void FlexPA::getInsts(std::vector<frInst*> &insts) {
  for (auto &inst: design->getTopBlock()->getInsts()) {
    if (pinAccessCell(*inst) != PinAccessCell::standard) {
      continue;
    }
    bool isSkip = true;
    for (auto &instTerm: inst->getInstTerms()) {
      if (!isSkipInstTerm(instTerm.get())) {
        isSkip = false;
        break;
      }
    }
    if (!isSkip) {
      insts.push_back(inst.get());
    }
  }
}

bool FlexPA::isSkipInstTerm(frInstTerm *in) {
  if (in->getTerm()->getType() != frTermEnum::frcNormalTerm &&
      in->getTerm()->getType() != frTermEnum::frcClockTerm) {
    return true;
  } else {
    return false;
  }
}

// the input inst must be unique instance
void FlexPA::prepPattern_inst(frInst *inst, int currUniqueInstIdx) {
  //bool enableOutput = true;
  bool enableOutput = false;
  std::vector<std::pair<frCoord, std::pair<frPin*, frInstTerm*> > > pins;
  if (enableOutput) {
    cout << "start prepPattern " << inst->getName() << "\n" << flush;
  }
  // TODO: add assert in case input inst is not unique inst
  int paIdx = unique2paidx[inst];
  for (auto &instTerm: inst->getInstTerms()) {
    if (isSkipInstTerm(instTerm.get())) {
      continue;
    }

    for (auto &pin: instTerm->getTerm()->getPins()) {
      // container of access points
      auto pinAccess = pin->getPinAccess(paIdx);
      int sumXCoord = 0;
      int sumYCoord = 0;
      int cnt = 0;
      // get avg x coord for sort
      for (auto &accessPoint: pinAccess->getAccessPoints()) {
        sumXCoord += accessPoint->getPoint().x();
        sumYCoord += accessPoint->getPoint().y();
        cnt++;
      }
      if (cnt != 0) {
        // pins.push_back(std::make_pair(sumXCoord / cnt, std::make_pair(pin.get(), instTerm.get())));
        // pins.push_back(std::make_pair((sumXCoord + 0.5 * sumYCoord) / cnt, std::make_pair(pin.get(), instTerm.get())));
        pins.push_back(std::make_pair((sumXCoord + 0.0 * sumYCoord) / cnt, std::make_pair(pin.get(), instTerm.get())));
      } else {
        std::cout << "Error: pin does not have access point\n";
      }
    }
  }
  std::sort(pins.begin(), pins.end(), [](const std::pair<frCoord, std::pair<frPin*, frInstTerm*> > &lhs,
                                         const std::pair<frCoord, std::pair<frPin*, frInstTerm*> > &rhs)
                                        {return lhs.first < rhs.first;} );
  if (enableOutput) {
    cout <<inst->getName() <<":";
    for (auto &[x, m]: pins) {
      auto &[pin, instTerm] = m;
      cout << " " <<pin->getTerm()->getName() << "(" << pin->getPinAccess(paIdx)->getNumAccessPoints() << ")";
    }
    cout << endl;
  }

  std::vector<std::pair<frPin*, frInstTerm*> > pinInstTermPairs;
  for (auto &[x, m]: pins) {
    pinInstTermPairs.push_back(m);
  }

  genPatterns(pinInstTermPairs, currUniqueInstIdx);
}
