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
#include "db/infra/frTime.h"
#include "gc/FlexGC.h"
#include <omp.h>

using namespace std;
using namespace fr;

void FlexPA::genPatterns(const std::vector<std::pair<frPin*, frInstTerm*> > &pins, int currUniqueInstIdx) {
  bool enableOutput = false;
  // bool enableOutput = true;

  if (pins.empty()) {
    return;
  }

  int maxAccessPointSize = 0;
  int paIdx = unique2paidx[pins[0].second->getInst()];
  for (auto &[pin, instTerm]: pins) {
    maxAccessPointSize = std::max(maxAccessPointSize, pin->getPinAccess(paIdx)->getNumAccessPoints());
  }
  int numNode = (pins.size() + 2) * maxAccessPointSize;
  int numEdge = numNode * maxAccessPointSize;

  std::vector<FlexDPNode> nodes(numNode);
  std::vector<int> vioEdge(numEdge, -1);
  // moved for mt
  std::set<std::vector<int> > instAccessPatterns;
  std::set<std::pair<int, int> > usedAccessPoints;
  std::set<std::pair<int, int> > violAccessPoints;

  if (enableOutput) {
    auto &[pin, instTerm] = pins[0];
    auto inst = instTerm->getInst();
    cout << "generate access pattern for uniqueInst" << currUniqueInstIdx << " (" << inst->getName() << ")\n";
  }

  genPatterns_init(nodes, pins, instAccessPatterns, usedAccessPoints, violAccessPoints, maxAccessPointSize);
  int numValidPattern = 0;
  for (int i = 0; i < ACCESS_PATTERN_END_ITERATION_NUM; i++) {
    genPatterns_reset(nodes, pins, maxAccessPointSize);
    genPatterns_perform(nodes, pins, vioEdge, usedAccessPoints, violAccessPoints, currUniqueInstIdx, maxAccessPointSize);
    bool isValid = false;
    if (genPatterns_commit(nodes, pins, isValid, instAccessPatterns, usedAccessPoints, violAccessPoints, currUniqueInstIdx, maxAccessPointSize)) {
      if (isValid) {
        numValidPattern++;
      } else {
        if (enableOutput) {
          genPatterns_print_debug(nodes, pins, maxAccessPointSize);
        }
      }
    } else {
      break;
    }
  }

  // try reverse order if no valid pattern
  if (numValidPattern == 0) {
    auto reversedPins = pins;
    reverse(reversedPins.begin(), reversedPins.end());

    std::vector<FlexDPNode> nodes(numNode);
    std::vector<int> vioEdge(numEdge, -1);

    genPatterns_init(nodes, reversedPins, instAccessPatterns, usedAccessPoints, violAccessPoints, maxAccessPointSize);
    for (int i = 0; i < ACCESS_PATTERN_END_ITERATION_NUM; i++) {
      genPatterns_reset(nodes, reversedPins, maxAccessPointSize);
      genPatterns_perform(nodes, reversedPins, vioEdge, usedAccessPoints, violAccessPoints, currUniqueInstIdx, maxAccessPointSize);
      bool isValid = false;
      if (genPatterns_commit(nodes, reversedPins, isValid, instAccessPatterns, usedAccessPoints, violAccessPoints, currUniqueInstIdx, maxAccessPointSize)) {
        if (isValid) {
          numValidPattern++;
        } else {
          if (enableOutput) {
            genPatterns_print_debug(nodes, reversedPins, maxAccessPointSize);
          }
        }
      } else {
        break;
      }
    }
  }

  if (numValidPattern == 0) {
    auto inst = pins[0].second->getInst();
    cout << "Error: no valid pattern for unique instance "
         << inst->getName() <<", refBlock is "
         << inst->getRefBlock()->getName() <<endl;
    //int paIdx = unique2paidx[pins[0].second->getInst()];
    double dbu = getDesign()->getTopBlock()->getDBUPerUU();
    frTransform shiftXform;
    inst->getTransform(shiftXform);
    shiftXform.set(frOrient(frcR0));
    cout <<"  pin ordering (with ap): " <<endl;
    for (auto &[pin, instTerm]: pins) {
      cout <<"    " <<instTerm->getTerm()->getName();
      for (auto &ap: pin->getPinAccess(paIdx)->getAccessPoints()) {
        frPoint pt;
        ap->getPoint(pt);
        //auto bNum = ap->getLayerNum();
        //auto bLayer = getDesign()->getTech()->getLayer(bNum);
        pt.transform(shiftXform);
        cout <<" (" <<pt.x() / dbu <<", " <<pt.y() / dbu <<")";
      }
      cout <<endl;
    }
    //cout << "Error: no valid pattern for unique instance " ;
  }

}

// init dp node array for valid access points
void FlexPA::genPatterns_init(std::vector<FlexDPNode> &nodes,
                              const std::vector<std::pair<frPin*, frInstTerm*> > &pins,
                              std::set<std::vector<int> > &instAccessPatterns,
                              std::set<std::pair<int, int> > &usedAccessPoints,
                              std::set<std::pair<int, int> > &violAccessPoints,
                              int maxAccessPointSize) {
  bool enableOutput = false;
  if (enableOutput) {
    cout << "  init\n" << flush;
  }
  // clear temp storage and flag
  instAccessPatterns.clear();
  usedAccessPoints.clear();
  violAccessPoints.clear();

  // init virtual nodes
  int startNodeIdx = getFlatIdx(-1, 0, maxAccessPointSize);
  int endNodeIdx = getFlatIdx(pins.size(), 0, maxAccessPointSize);
  nodes[startNodeIdx].setNodeCost(0);
  nodes[startNodeIdx].setPathCost(0);
  nodes[endNodeIdx].setNodeCost(0);
  // init pin nodes
  int pinIdx = 0;
  int apIdx = 0;
  int paIdx = unique2paidx[pins[0].second->getInst()];

  for (auto &[pin, instTerm]: pins) {
    apIdx = 0;
    for (auto &ap: pin->getPinAccess(paIdx)->getAccessPoints()) {
      int nodeIdx = getFlatIdx(pinIdx, apIdx, maxAccessPointSize);
      nodes[nodeIdx].setNodeCost(ap->getCost());
      apIdx++;
    }
    pinIdx++;
  }
}

void FlexPA::genPatterns_reset(std::vector<FlexDPNode> &nodes,
                               const std::vector<std::pair<frPin*, frInstTerm*> > &pins,
                               int maxAccessPointSize) {
  for (int i = 0; i < (int)nodes.size(); i++) {
    auto node = &nodes[i];
    node->setPathCost(std::numeric_limits<int>::max());
    node->setPrevNodeIdx(-1);
  }

  int startNodeIdx = getFlatIdx(-1, 0, maxAccessPointSize);
  int endNodeIdx = getFlatIdx(pins.size(), 0, maxAccessPointSize);
  nodes[startNodeIdx].setNodeCost(0);
  nodes[startNodeIdx].setPathCost(0);
  nodes[endNodeIdx].setNodeCost(0);
}

// objs must hold at least 1 obj
bool FlexPA::genPatterns_gc(frBlockObject* targetObj, vector<pair<frConnFig*, frBlockObject*> > &objs,
                            std::set<frBlockObject*> *owners) {
  if (objs.empty()) {
    if (verbosity > 1) {
      cout <<"Warning: genPattern_gc objs empty" <<endl;
    }
    return false;
  }

  FlexGCWorker gcWorker(getDesign());
  gcWorker.setIgnoreMinArea();

  frCoord llx = std::numeric_limits<frCoord>::max();
  frCoord lly = std::numeric_limits<frCoord>::max();
  frCoord urx = std::numeric_limits<frCoord>::min();
  frCoord ury = std::numeric_limits<frCoord>::min();
  frBox bbox;
  for (auto &[connFig, owner]: objs) {
    connFig->getBBox(bbox);
    llx = std::min(llx, bbox.left());
    lly = std::min(llx, bbox.bottom());
    urx = std::max(llx, bbox.right());
    ury = std::max(llx, bbox.top());
  }
  frBox extBox(llx - 3000, lly - 3000, urx + 3000, ury + 3000);
  // frBox extBox(llx - 1000, lly - 1000, urx + 1000, ury + 1000);
  gcWorker.setExtBox(extBox);
  gcWorker.setDrcBox(extBox);

  gcWorker.setTargetObj(targetObj);
  gcWorker.setIgnoreDB();
  //cout <<flush;
  gcWorker.initPA0();
  for (auto &[connFig, owner]: objs) {
    gcWorker.addPAObj(connFig, owner);
  }
  gcWorker.initPA1();
  gcWorker.main();
  gcWorker.end();

  //int typeGC  = 0;
  bool sol = false;
  if (gcWorker.getMarkers().empty()) {
    //typeGC = 1;
    sol = true;
  } else {
    //typeGC = 2;
  }
  //if (enableOutput) {
    //prepPoint_pin_checkPoint_print_helper(ap, pin, instTerm, frDirEnum::U, typeGC, typeDRC, bp, ep, via->getViaDef());
  //}
  if (owners) {
    for (auto &marker: gcWorker.getMarkers()) {
      for (auto &src: marker->getSrcs()) {
        owners->insert(src);
      }
    }
  }
  return sol;
}

void FlexPA::genPatterns_perform(std::vector<FlexDPNode> &nodes,
                                 const std::vector<std::pair<frPin*, frInstTerm*> > &pins,
                                 std::vector<int> &vioEdges,
                                 std::set<std::pair<int, int> > &usedAccessPoints,
                                 std::set<std::pair<int, int> > &violAccessPoints,
                                 int currUniqueInstIdx,
                                 int maxAccessPointSize) {
  bool enableOutput = false;
  if (enableOutput) {
    cout << "  perform\n" << flush;
  }
  for (int currIdx1 = 0; currIdx1 <= (int)pins.size(); currIdx1++) {
    for (int currIdx2 = 0; currIdx2 < maxAccessPointSize; currIdx2++) {
      auto currNodeIdx = getFlatIdx(currIdx1, currIdx2, maxAccessPointSize);
      auto &currNode = nodes[currNodeIdx];
      if (currNode.getNodeCost() == std::numeric_limits<int>::max()) {
        continue;
      }
      int prevIdx1 = currIdx1 - 1;
      for (int prevIdx2 = 0; prevIdx2 < maxAccessPointSize; prevIdx2++) {
        int prevNodeIdx = getFlatIdx(prevIdx1, prevIdx2, maxAccessPointSize);
        auto &prevNode = nodes[prevNodeIdx];
        if (prevNode.getPathCost() == std::numeric_limits<int>::max()) {
          continue;
        }

        int edgeCost = getEdgeCost(prevNodeIdx, currNodeIdx, nodes, pins, vioEdges, usedAccessPoints, violAccessPoints, currUniqueInstIdx, maxAccessPointSize);
        if (currNode.getPathCost() == std::numeric_limits<int>::max() ||
            currNode.getPathCost() > prevNode.getPathCost() + edgeCost) {
          currNode.setPathCost(prevNode.getPathCost() + edgeCost);
          currNode.setPrevNodeIdx(prevNodeIdx);
        }
      }
    }
  }
}

int FlexPA::getEdgeCost(int prevNodeIdx,
                        int currNodeIdx,
                        const std::vector<FlexDPNode> &nodes,
                        const std::vector<std::pair<frPin*, frInstTerm*> > &pins,
                        std::vector<int> &vioEdges,
                        std::set<std::pair<int, int> > &usedAccessPoints,
                        std::set<std::pair<int, int> > &violAccessPoints,
                        int currUniqueInstIdx,
                        int maxAccessPointSize) {
  int edgeCost = 0;
  int prevIdx1, prevIdx2, currIdx1, currIdx2;
  getNestedIdx(prevNodeIdx, prevIdx1, prevIdx2, maxAccessPointSize);
  getNestedIdx(currNodeIdx, currIdx1, currIdx2, maxAccessPointSize);
  if (prevIdx1 == -1 || currIdx1 == (int)pins.size()) {
    return edgeCost;
  }

  bool hasVio = false;
  // check if the edge has been calculated
  int edgeIdx = getFlatEdgeIdx(prevIdx1, prevIdx2, currIdx2, maxAccessPointSize);
  if (vioEdges[edgeIdx] != -1) {
    hasVio = (vioEdges[edgeIdx] == 1);
  } else {
    auto &currUniqueInst = uniqueInstances[currUniqueInstIdx];
    frTransform xform;
    currUniqueInst->getUpdatedXform(xform, true);
    // check DRC
    vector<pair<frConnFig*, frBlockObject*> > objs;
    auto &[pin1, instTerm1] = pins[prevIdx1];
    auto targetObj = instTerm1->getInst();
    int paIdx = unique2paidx[targetObj];
    auto pa1 = pin1->getPinAccess(paIdx);
    // unique_ptr<frVia> via1 = make_unique<frVia>(pa1->getAccessPoint(prevIdx2)->getViaDef());
    unique_ptr<frVia> via1;
    if (pa1->getAccessPoint(prevIdx2)->hasAccess(frDirEnum::U)) {
      via1 = make_unique<frVia>(pa1->getAccessPoint(prevIdx2)->getViaDef());
      frPoint pt1(pa1->getAccessPoint(prevIdx2)->getPoint());
      pt1.transform(xform);
      via1->setOrigin(pt1);
      if (instTerm1->hasNet()) {
        objs.push_back(make_pair(via1.get(), instTerm1->getNet()));
      } else {
        objs.push_back(make_pair(via1.get(), instTerm1));
      }
    }

    auto &[pin2, instTerm2] = pins[currIdx1];
    auto pa2 = pin2->getPinAccess(paIdx);
    // unique_ptr<frVia> via2 = make_unique<frVia>(pa2->getAccessPoint(currIdx2)->getViaDef());
    unique_ptr<frVia> via2;
    if (pa2->getAccessPoint(currIdx2)->hasAccess(frDirEnum::U)) {
      via2 = make_unique<frVia>(pa2->getAccessPoint(currIdx2)->getViaDef());
      frPoint pt2(pa2->getAccessPoint(currIdx2)->getPoint());
      pt2.transform(xform);
      via2->setOrigin(pt2);
      if (instTerm2->hasNet()) {
        objs.push_back(make_pair(via2.get(), instTerm2->getNet()));
      } else {
        objs.push_back(make_pair(via2.get(), instTerm2));
      }
    }

    hasVio = !genPatterns_gc(targetObj, objs);
    vioEdges[edgeIdx] = hasVio;

    // look back for GN14
    if (!hasVio && prevNodeIdx != -1) {
      // check one more back
      auto prevPrevNodeIdx = nodes[prevNodeIdx].getPrevNodeIdx();
      if (prevPrevNodeIdx != -1) {
        int prevPrevIdx1, prevPrevIdx2;
        getNestedIdx(prevPrevNodeIdx, prevPrevIdx1, prevPrevIdx2, maxAccessPointSize);
        if (prevPrevIdx1 != -1) {
          auto &[pin3, instTerm3] = pins[prevPrevIdx1];
          auto pa3 = pin3->getPinAccess(paIdx);
          // unique_ptr<frVia> via3 = make_unique<frVia>(pa3->getAccessPoint(prevPrevIdx2)->getViaDef());
          unique_ptr<frVia> via3;
          if (pa3->getAccessPoint(prevPrevIdx2)->hasAccess(frDirEnum::U)) {
            via3 = make_unique<frVia>(pa3->getAccessPoint(prevPrevIdx2)->getViaDef());
            frPoint pt3(pa3->getAccessPoint(prevPrevIdx2)->getPoint());
            pt3.transform(xform);
            via3->setOrigin(pt3);
            if (instTerm3->hasNet()) {
              objs.push_back(make_pair(via3.get(), instTerm3->getNet()));
            } else {
              objs.push_back(make_pair(via3.get(), instTerm3));
            }
          }

          hasVio = !genPatterns_gc(targetObj, objs);
        }
      }
    }
  }

  if (!hasVio) {
  // if (true) {
    // edgeCost = std::abs(pt1.x() - pt2.x()) + std::abs(pt1.y() + pt2.y());
    // add penalty to cost if either boundary pin access points has been used before
    if ((prevIdx1 == 0 && usedAccessPoints.find(std::make_pair(prevIdx1, prevIdx2)) != usedAccessPoints.end()) ||
        (currIdx1 == (int)pins.size() - 1 && usedAccessPoints.find(std::make_pair(currIdx1, currIdx2)) != usedAccessPoints.end())) {
      edgeCost = 100;
    } else if (violAccessPoints.find(make_pair(prevIdx1, prevIdx2)) != violAccessPoints.end() ||
               violAccessPoints.find(make_pair(currIdx1, currIdx2)) != violAccessPoints.end()) {
      edgeCost = 1000;
    } else {
      int prevNodeCost = nodes[prevNodeIdx].getNodeCost();
      int currNodeCost = nodes[currNodeIdx].getNodeCost();
      edgeCost = (prevNodeCost + currNodeCost) / 2;
    }
  } else {
    edgeCost = 1000/*violation cost*/;
  }

  return edgeCost;
}

bool FlexPA::genPatterns_commit(std::vector<FlexDPNode> &nodes,
                                const std::vector<std::pair<frPin*, frInstTerm*> > &pins,
                                bool &isValid,
                                std::set<std::vector<int> > &instAccessPatterns,
                                std::set<std::pair<int, int> > &usedAccessPoints,
                                std::set<std::pair<int, int> > &violAccessPoints,
                                int currUniqueInstIdx,
                                int maxAccessPointSize) {
  bool hasNewPattern = false;
  bool enableOutput = false;
  //bool enableOutput = true;
  if (enableOutput) {
    cout << "  commit\n" << flush;
  }
  int currNodeIdx = getFlatIdx(pins.size(), 0, maxAccessPointSize);
  auto currNode = &(nodes[currNodeIdx]);
  int pinCnt = pins.size();
  std::vector<int> accessPattern(pinCnt, -1);
  while (currNode->getPrevNodeIdx() != -1) {
    // non-virtual node
    if (pinCnt != (int)pins.size()) {
      int currIdx1, currIdx2;
      getNestedIdx(currNodeIdx, currIdx1, currIdx2, maxAccessPointSize);
      accessPattern[currIdx1] = currIdx2;
      usedAccessPoints.insert(std::make_pair(currIdx1, currIdx2));
    }

    currNodeIdx = currNode->getPrevNodeIdx();
    currNode = &(nodes[currNode->getPrevNodeIdx()]);
    pinCnt--;
  }

  if (pinCnt != -1) {
    cout << "Error: valid access pattern not found\n";
  }

  // if (enableOutput) {
  //   for (auto &apIdx: accessPattern) {
  //     cout << " " << apIdx;
  //   }
  //   cout << "\n";
  // }
  // add to pattern set if unique
  if (instAccessPatterns.find(accessPattern) == instAccessPatterns.end()) {
    instAccessPatterns.insert(accessPattern);
    // create new access pattern and push to uniqueInstances
    auto pinAccessPattern = std::make_unique<FlexPinAccessPattern>();
    std::map<frPin*, frAccessPoint*> pin2AP;
    // check DRC for the whole pattern
    vector<pair<frConnFig*, frBlockObject*> > objs;
    vector<unique_ptr<frVia> > tempVias;
    frInst *targetObj = nullptr;
    for (int idx1 = 0; idx1 < (int)pins.size(); idx1++) {
      auto idx2 = accessPattern[idx1];
      auto &[pin, instTerm] = pins[idx1];
      auto inst = instTerm->getInst();
      targetObj = inst;
      int paIdx = unique2paidx[inst];
      auto pa = pin->getPinAccess(paIdx);
      auto accessPoint = pa->getAccessPoint(idx2);
      pin2AP[pin] = accessPoint;
      // pinAccessPattern->addAccessPoint(accessPoint);

      // add objs
      unique_ptr<frVia> via;
      if (accessPoint->hasAccess(frDirEnum::U)) {
        via = make_unique<frVia>(accessPoint->getViaDef());
        auto rvia = via.get();
        tempVias.push_back(std::move(via));

        frTransform xform;
        inst->getUpdatedXform(xform, true);
        frPoint pt(accessPoint->getPoint());
        pt.transform(xform);
        rvia->setOrigin(pt);
        if (instTerm->hasNet()) {
          objs.push_back(make_pair(rvia, instTerm->getNet()));
        } else {
          objs.push_back(make_pair(rvia, instTerm));
        }
      }
    }

    frAccessPoint* leftAP = nullptr;
    frAccessPoint* rightAP = nullptr;
    frCoord leftPt  = std::numeric_limits<frCoord>::max();
    frCoord rightPt = std::numeric_limits<frCoord>::min();
    frPoint tmpPt;

    auto &[pin, instTerm] = pins[0];
    auto inst = instTerm->getInst();
    for (auto &instTerm: inst->getInstTerms()) {
      if (isSkipInstTerm(instTerm.get())) {
        continue;
      }
      for (auto &pin: instTerm->getTerm()->getPins()) {
        if (pin2AP.find(pin.get()) == pin2AP.end()) {
          cout << "Error: pin does not have valid ap\n";
        } else {
          auto &ap = pin2AP[pin.get()];
          ap->getPoint(tmpPt);
          if (tmpPt.x() < leftPt) {
            leftAP = ap;
            leftPt = tmpPt.x();
          }
          if (tmpPt.x() > rightPt) {
            rightAP = ap;
            rightPt = tmpPt.x();
          }
          pinAccessPattern->addAccessPoint(ap);
        }
      }
    }
    //if (leftAP == nullptr) {
    //  cout <<"@@@Warning leftAP == nullptr " <<instTerm->getInst()->getName() <<endl;
    //}
    //if (rightAP == nullptr) {
    //  cout <<"@@@Warning rightAP == nullptr " <<instTerm->getInst()->getName() <<endl;
    //}
    pinAccessPattern->setBoundaryAP(true,  leftAP);
    pinAccessPattern->setBoundaryAP(false, rightAP);

    set<frBlockObject*> owners;
    if (targetObj != nullptr && genPatterns_gc(targetObj, objs, &owners)) {
      pinAccessPattern->updateCost();
      //cout <<"commit ap:";
      //for (auto &ap: pinAccessPattern->getPattern()) {
      //  cout <<" " <<ap;
      //}
      //cout <<endl <<"l/r = "
      //     <<pinAccessPattern->getBoundaryAP(true) <<"/"
      //     <<pinAccessPattern->getBoundaryAP(false) <<", "
      //     <<currUniqueInstIdx <<", " <<uniqueInstances[currUniqueInstIdx]->getName() <<endl;
      uniqueInstPatterns[currUniqueInstIdx].push_back(std::move(pinAccessPattern));
      // genPatterns_print(nodes, pins, maxAccessPointSize);
      isValid = true;
    } else {
      for (int idx1 = 0; idx1 < (int)pins.size(); idx1++) {
        auto idx2 = accessPattern[idx1];
        auto &[pin, instTerm] = pins[idx1];
        if (instTerm->hasNet()) {
          if (owners.find(instTerm->getNet()) != owners.end()) {
            violAccessPoints.insert(make_pair(idx1, idx2));// idx ;
          }
        } else {
          if (owners.find(instTerm) != owners.end()) {
            violAccessPoints.insert(make_pair(idx1, idx2));// idx ;
          }
        }
      }
    }

    hasNewPattern = true;
  } else {
    hasNewPattern = false;
  }

  return hasNewPattern;
}

void FlexPA::genPatterns_print_debug(std::vector<FlexDPNode> &nodes,
                               const std::vector<std::pair<frPin*, frInstTerm*> > &pins,
                               int maxAccessPointSize) {
  // bool enableOutput = false;
  int currNodeIdx = getFlatIdx(pins.size(), 0, maxAccessPointSize);
  auto currNode = &(nodes[currNodeIdx]);
  int pinCnt = pins.size();

  frTransform xform;
  auto &[pin, instTerm] = pins[0];
  if (instTerm) {
    frInst* inst = instTerm->getInst();
    inst->getTransform(xform);
  //   revertCellXForm.set(-xform.xOffset(), -xform.yOffset());
    xform.set(frcR0);
  }

  // auto inst = instTerm->getInst();
  cout << "failed pattern:";

  double dbu = getDesign()->getTopBlock()->getDBUPerUU();
  while (currNode->getPrevNodeIdx() != -1) {
    // non-virtual node
    if (pinCnt != (int)pins.size()) {
      auto &[pin, instTerm] = pins[pinCnt];
      auto inst = instTerm->getInst();
      cout <<" " <<instTerm->getTerm()->getName();
      int paIdx = unique2paidx[inst];
      auto pa = pin->getPinAccess(paIdx);
      int currIdx1, currIdx2;
      getNestedIdx(currNodeIdx, currIdx1, currIdx2, maxAccessPointSize);
      //unique_ptr<frVia> via = make_unique<frVia>(pa->getAccessPoint(currIdx2)->getViaDef());
      frPoint pt(pa->getAccessPoint(currIdx2)->getPoint());
      pt.transform(xform);
      cout << " ("
           << pt.x() / dbu << ", " << pt.y() / dbu << ")";
    }

    currNodeIdx = currNode->getPrevNodeIdx();
    currNode = &(nodes[currNode->getPrevNodeIdx()]);
    pinCnt--;
  }
  cout <<endl;
  if (pinCnt != -1) {
    cout << "Error: valid access pattern not found\n";
  }
}

void FlexPA::genPatterns_print(std::vector<FlexDPNode> &nodes,
                               const std::vector<std::pair<frPin*, frInstTerm*> > &pins,
                               int maxAccessPointSize) {
  // bool enableOutput = false;
  int currNodeIdx = getFlatIdx(pins.size(), 0, maxAccessPointSize);
  auto currNode = &(nodes[currNodeIdx]);
  int pinCnt = pins.size();

  map<frOrientEnum, string> orient2Name = {{frcR0, "R0"},
                                           {frcR90, "R90"},
                                           {frcR180, "R180"},
                                           {frcR270, "R270"},
                                           {frcMY, "MY"},
                                           {frcMXR90, "MX90"},
                                           {frcMX, "MX"},
                                           {frcMYR90, "MY90"}};

  // frTransform xform, revertCellXForm;
  // auto &[pin, instTerm] = pins[0];
  // if (instTerm) {
  //   frInst* inst = instTerm->getInst();
  //   inst->getTransform(xform);
  //   revertCellXForm.set(-xform.xOffset(), -xform.yOffset());
  //   revertCellXForm.set(frcR0);
  // }

  // auto inst = instTerm->getInst();
  cout << "new pattern\n";

  while (currNode->getPrevNodeIdx() != -1) {
    // non-virtual node
    if (pinCnt != (int)pins.size()) {
      auto &[pin, instTerm] = pins[pinCnt];
      auto inst = instTerm->getInst();
      int paIdx = unique2paidx[inst];
      auto pa = pin->getPinAccess(paIdx);
      int currIdx1, currIdx2;
      getNestedIdx(currNodeIdx, currIdx1, currIdx2, maxAccessPointSize);
      unique_ptr<frVia> via = make_unique<frVia>(pa->getAccessPoint(currIdx2)->getViaDef());
      frPoint pt(pa->getAccessPoint(currIdx2)->getPoint());
      // pt.transform(revertCellXForm);
      cout << " gccleanvia " << instTerm->getInst()->getRefBlock()->getName() << " "
           << instTerm->getTerm()->getName() << " " << via->getViaDef()->getName() << " "
           << pt.x() << " " << pt.y() << " "
           << orient2Name[instTerm->getInst()->getOrient()] << "\n";
    }

    currNodeIdx = currNode->getPrevNodeIdx();
    currNode = &(nodes[currNode->getPrevNodeIdx()]);
    pinCnt--;
  }
  if (pinCnt != -1) {
    cout << "Error: valid access pattern not found\n";
  }
}

// get flat index
// idx1 is outer index and idx2 is inner index dpNodes[idx1][idx2]
int FlexPA::getFlatIdx(int idx1, int idx2, int idx2Dim) {
  return ((idx1 + 1) * idx2Dim + idx2);
}

// get idx1 and idx2 from flat index
void FlexPA::getNestedIdx(int flatIdx, int &idx1, int &idx2, int idx2Dim) {
  idx1 = flatIdx / idx2Dim - 1;
  idx2 = flatIdx % idx2Dim;
}

// get flat edge index
int FlexPA::getFlatEdgeIdx(int prevIdx1, int prevIdx2, int currIdx2, int idx2Dim) {
  return (((prevIdx1 + 1) * idx2Dim + prevIdx2) * idx2Dim + currIdx2);
}
