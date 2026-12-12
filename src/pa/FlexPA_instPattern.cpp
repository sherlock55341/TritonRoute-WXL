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

void FlexPA::genInstPattern(std::vector<frInst*> &insts) {
  // bool enableOutput = false;
  if (insts.empty()) {
    return;
  }

  // TODO: change to a global constant

  int numNode = (insts.size() + 2) * maxAccessPatternSize;
  // int numEdge = numNode *maxAccessPatternSize;

  std::vector<FlexDPNode> nodes(numNode);

  genInstPattern_init(nodes, insts);
  genInstPattern_perform(nodes, insts);
  genInstPattern_commit(nodes, insts);

}

// init dp node array for valide access patterns
void FlexPA::genInstPattern_init(std::vector<FlexDPNode> &nodes,
                                 const std::vector<frInst*> &insts) {
  // bool enableOutput = true;
  bool enableOutput = false;
  if (enableOutput) {
    cout << "  genInstPattern_init\n" << flush;
  }

  // init virutal nodes
  int startNodeIdx = getFlatIdx(-1, 0, maxAccessPatternSize);
  int endNodeIdx = getFlatIdx(insts.size(), 0, maxAccessPatternSize);
  nodes[startNodeIdx].setNodeCost(0);
  nodes[startNodeIdx].setPathCost(0);
  nodes[endNodeIdx].setNodeCost(0);

  // init inst nodes
  for (int idx1 = 0; idx1 < (int)insts.size(); idx1++) {
    auto &inst = insts[idx1];
    auto &uniqueInst = inst2unique[inst];
    auto uniqueInstIdx = unique2Idx[uniqueInst];
    auto &instPatterns = uniqueInstPatterns[uniqueInstIdx];
    for (int idx2 = 0; idx2 < (int)instPatterns.size(); idx2++) {
      int nodeIdx = getFlatIdx(idx1, idx2, maxAccessPatternSize);
      auto accessPattern = instPatterns[idx2].get();
      nodes[nodeIdx].setNodeCost(accessPattern->getCost());
    }
  }
}

void FlexPA::genInstPattern_perform(std::vector<FlexDPNode> &nodes,
                                    const std::vector<frInst*> &insts) {
  //bool enableOutput = true;
  bool enableOutput = false;
  //if (enableOutput) {
  //  cout << "  genInstPattern_perform\n" << flush;
  //}
  for (int currIdx1 = 0; currIdx1 <= (int)insts.size(); currIdx1++) {
    bool isSet = false;
    if (enableOutput) {
      if (currIdx1 != int(insts.size())) {
        cout << "  genInstPattern_perform " <<insts[currIdx1]->getName() << " uniqueInst "
             << inst2unique[insts[currIdx1]]->getName() <<endl <<flush;
      }
    }
    for (int currIdx2 = 0; currIdx2 < maxAccessPatternSize; currIdx2++) {
      auto currNodeIdx = getFlatIdx(currIdx1, currIdx2, maxAccessPatternSize);
      auto &currNode = nodes[currNodeIdx];
      if (currNode.getNodeCost() == std::numeric_limits<int>::max()) {
        continue;
      }
      int prevIdx1 = currIdx1 - 1;
      for (int prevIdx2 = 0; prevIdx2 < maxAccessPatternSize; prevIdx2++) {
        int prevNodeIdx = getFlatIdx(prevIdx1, prevIdx2, maxAccessPatternSize);
        auto &prevNode = nodes[prevNodeIdx];
        if (prevNode.getPathCost() == std::numeric_limits<int>::max()) {
          continue;
        }

        int edgeCost = getEdgeCost(prevNodeIdx, currNodeIdx, nodes, insts);
        if (currNode.getPathCost() == std::numeric_limits<int>::max() ||
            currNode.getPathCost() > prevNode.getPathCost() + edgeCost) {
          currNode.setPathCost(prevNode.getPathCost() + edgeCost);
          currNode.setPrevNodeIdx(prevNodeIdx);
          isSet = true;
        }
      }
    }
    if (!isSet) {
      cout << "@@@ dead end inst\n";
    }
  }
}

void FlexPA::genInstPattern_commit(std::vector<FlexDPNode> &nodes,
                                   const std::vector<frInst*> &insts) {
  //bool enableOutput = true;
  bool enableOutput = false;
  //bool isDebugMode = true;
  bool isDebugMode = false;
  if (enableOutput) {
    cout << "  genInstPattern_commit\n" << flush;
  }
  int currNodeIdx = getFlatIdx(insts.size(), 0, maxAccessPatternSize);
  auto currNode = &(nodes[currNodeIdx]);
  int instCnt = insts.size();
  std::vector<int> instAccessPatternIdx(insts.size(), -1);
  while (currNode->getPrevNodeIdx() != -1) {
    // non-virtual node
    if (instCnt != (int)insts.size()) {
      int currIdx1, currIdx2;
      getNestedIdx(currNodeIdx, currIdx1, currIdx2, maxAccessPatternSize);
      instAccessPatternIdx[currIdx1] = currIdx2;

      auto &inst = insts[currIdx1];
      if (enableOutput) {
        cout << inst->getName() << " ";
      }
      int accessPointIdx = 0;
      auto &uniqueInst = inst2unique[inst];
      auto &uniqueInstIdx = unique2Idx[uniqueInst];
      auto accessPattern = uniqueInstPatterns[uniqueInstIdx][currIdx2].get();
      auto &accessPoints = accessPattern->getPattern();

      // update instTerm ap
      for (auto &instTerm: inst->getInstTerms()) {
        if (isSkipInstTerm(instTerm.get())) {
          continue;
        }

        int pinIdx = 0;
        //for (auto &pin: instTerm->getTerm()->getPins()) {
        // to avoid unused variable warning in GCC
        for (int i = 0; i < (int)(instTerm->getTerm()->getPins().size()); i++) {
          auto &accessPoint = accessPoints[accessPointIdx];
          instTerm->setAccessPoint(pinIdx, accessPoint);
          pinIdx++;
          accessPointIdx++;
        }

      }

    }
    currNodeIdx = currNode->getPrevNodeIdx();
    currNode = &(nodes[currNode->getPrevNodeIdx()]);
    instCnt--;
  }
  if (enableOutput) {
    cout <<endl;
  }

  if (instCnt != -1) {
    cout << "Error: valid access pattern combination not found\n";
  }

  // for (int i = 0; i < (int)instAccessPatternIdx.size(); i++) {
  //   cout << instAccessPatternIdx[i] << " ";
  // }
  // cout << "\n";

  if (isDebugMode) {
    genInstPattern_print(nodes, insts);
  }

}

void FlexPA::genInstPattern_print(std::vector<FlexDPNode> &nodes,
                                 const std::vector<frInst*> &insts) {
  int currNodeIdx = getFlatIdx(insts.size(), 0, maxAccessPatternSize);
  auto currNode = &(nodes[currNodeIdx]);
  int instCnt = insts.size();
  std::vector<int> instAccessPatternIdx(insts.size(), -1);

  map<frOrientEnum, string> orient2Name = {{frcR0, "R0"},
                                           {frcR90, "R90"},
                                           {frcR180, "R180"},
                                           {frcR270, "R270"},
                                           {frcMY, "MY"},
                                           {frcMXR90, "MX90"},
                                           {frcMX, "MX"},
                                           {frcMYR90, "MY90"}};

  while (currNode->getPrevNodeIdx() != -1) {
    // non-virtual node
    if (instCnt != (int)insts.size()) {
      int currIdx1, currIdx2;
      getNestedIdx(currNodeIdx, currIdx1, currIdx2, maxAccessPatternSize);
      instAccessPatternIdx[currIdx1] = currIdx2;

      // print debug information
      auto &inst = insts[currIdx1];
      int accessPointIdx = 0;
      auto &uniqueInst = inst2unique[inst];
      auto &uniqueInstIdx = unique2Idx[uniqueInst];
      auto accessPattern = uniqueInstPatterns[uniqueInstIdx][currIdx2].get();
      auto &accessPoints = accessPattern->getPattern();

      for (auto &instTerm: inst->getInstTerms()) {
        if (isSkipInstTerm(instTerm.get())) {
          continue;
        }

        //for (auto &pin: instTerm->getTerm()->getPins()) {
        // to avoid unused variable warning in GCC
        for (int i = 0; i < (int)(instTerm->getTerm()->getPins().size()); i++) {
          auto &accessPoint = accessPoints[accessPointIdx];

          frPoint pt(accessPoint->getPoint());
          if (instTerm->hasNet()) {
            cout << " gcclean2via " << inst->getName() << " "
                 << instTerm->getTerm()->getName() << " " << accessPoint->getViaDef()->getName() << " "
                 << pt.x() << " " << pt.y() << " "
                 << orient2Name[inst->getOrient()] << "\n";
            instTermValidViaApCnt++;
            // cout << instTermValidViaApCnt << endl;
          }
          accessPointIdx++;
        }
      }
    }
    currNodeIdx = currNode->getPrevNodeIdx();
    currNode = &(nodes[currNode->getPrevNodeIdx()]);
    instCnt--;
  }

  cout << flush;

  if (instCnt != -1) {
    cout << "Error: valid access pattern combination not found\n";
  }
}

int FlexPA::getEdgeCost(int prevNodeIdx, int currNodeIdx,
                        std::vector<FlexDPNode> &nodes,
                        const std::vector<frInst*> &insts) {
  bool enableOutput = false;
  if (enableOutput) {
    cout << "  getEdgeCost\n";
  }
  int edgeCost = 0;
  int prevIdx1, prevIdx2, currIdx1, currIdx2;
  getNestedIdx(prevNodeIdx, prevIdx1, prevIdx2, maxAccessPatternSize);
  getNestedIdx(currNodeIdx, currIdx1, currIdx2, maxAccessPatternSize);
  if (prevIdx1 == -1 || currIdx1 == (int)insts.size()) {
    return edgeCost;
  }

  bool hasVio = false;

  // check DRC
  std::vector<std::unique_ptr<frVia> > tempVias;
  std::vector<std::pair<frConnFig*, frBlockObject*> > objs;
  // push the vias from prev inst access pattern and curr inst access pattern
  auto prevInst = insts[prevIdx1];
  auto prevUniqueInstIdx = unique2Idx[inst2unique[prevInst]];
  auto currInst = insts[currIdx1];
  auto currUniqueInstIdx = unique2Idx[inst2unique[currInst]];
  auto prevPinAccessPattern = uniqueInstPatterns[prevUniqueInstIdx][prevIdx2].get();
  auto currPinAccessPattern = uniqueInstPatterns[currUniqueInstIdx][currIdx2].get();
  addAccessPatternObj(prevInst, prevPinAccessPattern, objs, tempVias, true);
  addAccessPatternObj(currInst, currPinAccessPattern, objs, tempVias, false);

  hasVio = !genPatterns_gc(nullptr, objs);
  if (!hasVio) {
    int prevNodeCost = nodes[prevNodeIdx].getNodeCost();
    int currNodeCost = nodes[currNodeIdx].getNodeCost();
    edgeCost = (prevNodeCost + currNodeCost) / 2;
  } else {
    edgeCost = 1000;
  }

  return edgeCost;

}

void FlexPA::addAccessPatternObj(frInst* inst,
                                 FlexPinAccessPattern *accessPattern,
                                 std::vector<std::pair<frConnFig*, frBlockObject*> > &objs,
                                 std::vector<std::unique_ptr<frVia> > &vias, bool isPrev) {
  frTransform xform;
  inst->getUpdatedXform(xform, true);
  int accessPointIdx = 0;
  auto &accessPoints = accessPattern->getPattern();

  for (auto &instTerm: inst->getInstTerms()) {
    if (isSkipInstTerm(instTerm.get())) {
      continue;
    }

    //for (auto &pin: instTerm->getTerm()->getPins()) {
    // to avoid unused variable warning in GCC
    for (int i = 0; i < (int)(instTerm->getTerm()->getPins().size()); i++) {
      auto &accessPoint = accessPoints[accessPointIdx];
      //cout <<"@@@test: isPrev = " <<isPrev <<", apoint "
      //     <<accessPoint <<", leftAPoint "
      //     <<accessPattern->getBoundaryAP(true) <<", rightAPoint "
      //     <<accessPattern->getBoundaryAP(false) <<endl <<flush;
      if (isPrev && accessPoint != accessPattern->getBoundaryAP(false)) {
        accessPointIdx++;
        continue;
      }
      if ((!isPrev) && accessPoint != accessPattern->getBoundaryAP(true)) {
        accessPointIdx++;
        continue;
      }
      //cout <<"@@@find something" <<endl;
      if (accessPoint->hasAccess(frDirEnum::U)) {
        std::unique_ptr<frVia> via = std::make_unique<frVia>(accessPoint->getViaDef());
        frPoint pt(accessPoint->getPoint());
        pt.transform(xform);
        via->setOrigin(pt);
        auto rvia = via.get();
        if (instTerm->hasNet()) {
          objs.push_back(std::make_pair(rvia, instTerm->getNet()));
        } else {
          objs.push_back(std::make_pair(rvia, instTerm.get()));
        }
        vias.push_back(std::move(via));
      }
      accessPointIdx++;
    }
  }
}
