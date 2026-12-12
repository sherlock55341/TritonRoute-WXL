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
#include "FlexGR.h"
#include "db/obj/frGuide.h"
#include <fstream>
#include "db/grObj/grShape.h"
#include "db/grObj/grVia.h"
#include <cmath>
#include "db/infra/frTime.h"
#include <omp.h>


using namespace std;
using namespace fr;

void FlexGR::initGR_initObj() {
  for (auto &net: design->getTopBlock()->getNets()) {
    initGR_initObj_net(net.get());

    int steinerNodeCnt = net->getNodes().size() - net->getRPins().size();
    if (steinerNodeCnt != 0 && net->getGRShapes().size() != (steinerNodeCnt - 1)) {
      cout << "Error: " << net->getName() << " has " << steinerNodeCnt << " steiner nodes, but " << net->getGRShapes().size() << " pathSegs\n";
    }
  }
}

void FlexGR::initGR_initObj_net(frNet* net) {
  deque<frNode*> nodeQ;

  nodeQ.push_back(net->getRoot());

  while (!nodeQ.empty()) {
    auto node = nodeQ.front();
    nodeQ.pop_front();
    // push children
    for (auto child: node->getChildren()) {
      nodeQ.push_back(child);
    }

    if (node->getParent() == nullptr) {
      continue;
    }
    if (node->getType() != frNodeTypeEnum::frcSteiner || node->getParent()->getType() != frNodeTypeEnum::frcSteiner) {
      continue;
    }

    if (node->getLayerNum() != 2) {
      cout << "Error: node not on layerNum == 2 (" << node->getLayerNum() << ") before layerAssignment\n";
    }
    if (node->getParent()->getLayerNum() != 2) {
      cout << "Error: node not on layerNum == 2 (" << node->getParent()->getLayerNum() << ") before layerAssignment\n";
    }

    auto parent = node->getParent();

    frPoint nodeLoc = node->getLoc();
    frPoint parentLoc = parent->getLoc();

    frPoint bp, ep;
    if (nodeLoc < parentLoc) {
      bp = nodeLoc;
      ep = parentLoc;
    } else {
      bp = parentLoc;
      ep = nodeLoc;
    }

    if (nodeLoc.y() == parentLoc.y()) {
      // horz
      auto uPathSeg = make_unique<grPathSeg>();
      uPathSeg->setChild(node);
      node->setConnFig(uPathSeg.get());
      uPathSeg->setParent(parent);
      uPathSeg->addToNet(net);
      uPathSeg->setPoints(bp, ep);
      uPathSeg->setLayerNum(2);

      unique_ptr<grShape> uShape(std::move(uPathSeg));
      net->addGRShape(uShape);
    } else if (nodeLoc.x() == parentLoc.x()) {
      // vert
      auto uPathSeg = make_unique<grPathSeg>();
      uPathSeg->setChild(node);
      node->setConnFig(uPathSeg.get());
      uPathSeg->setParent(parent);
      uPathSeg->addToNet(net);
      uPathSeg->setPoints(bp, ep);
      uPathSeg->setLayerNum(2);

      unique_ptr<grShape> uShape(std::move(uPathSeg));
      net->addGRShape(uShape);
    } else {
      cout << "Error: non-colinear nodes in post patternRoute\n";
    }

  }
}

void FlexGR::initGR_genTopology() {
  cout << "generating net topology...\n";
  // Flute::readLUT();
  for (auto &net: design->getTopBlock()->getNets()) {
    // generate MST (currently using Prim-Dijkstra) and steiner tree (currently using HVW)
    initGR_genTopology_net(net.get());
    initGR_updateCongestion2D_net(net.get());
  }
  cout << "done net topology...\n";
}

// generate 2D topology, rpin node always connect to center of gcell
// to be followed by layer assignment
void FlexGR::initGR_genTopology_net(frNet *net) {
  bool enableOutput = false;

  if (net->getNodes().size() == 0) {
    return;
  }

  if (net->getNodes().size() == 1) {
    net->setRoot(net->getNodes().front().get());
    return;
  }

  // cout << net->getName() << endl;

  vector<frNode*> nodes(net->getNodes().size(), nullptr); // 0 is source
  map<frBlockObject*, std::vector<frNode*> > pin2Nodes; // vector order needs to align with map below
  map<frBlockObject*, std::vector<frRPin*> > pin2RPins;
  unsigned sinkIdx = 1;

  auto &netNodes = net->getNodes();
  // init nodes and populate pin2Nodes
  for (auto &node: netNodes) {
    if (node->getPin()) {
      if (node->getPin()->typeId() == frcInstTerm) {
        auto term = static_cast<frInstTerm*>(node->getPin())->getTerm();
        // for instTerm, direction OUTPUT is driver
        if (term->getDirection() == frTermDirectionEnum::OUTPUT && nodes[0] == nullptr) {
          nodes[0] = node.get();
        } else {
          if (term->getDirection() == frTermDirectionEnum::OUTPUT) {
            if (enableOutput) {
              cout << "Warning: " << net->getName() << " has more than one driver pin\n";
            }
          }
          if (sinkIdx >= nodes.size()) {
            if (enableOutput) {
              cout << "Warning: " << net->getName() << " does not have driver pin\n";
            }
            sinkIdx %= nodes.size();
          }
          nodes[sinkIdx] = node.get();
          sinkIdx++;
        }
        pin2Nodes[node->getPin()].push_back(node.get());
      } else if (node->getPin()->typeId() == frcTerm) {
        auto term = static_cast<frTerm*>(node->getPin());
        // for IO term, direction INPUT is driver
        if (term->getDirection() == frTermDirectionEnum::INPUT && nodes[0] == nullptr) {
          nodes[0] = node.get();
        } else {
          if (term->getDirection() == frTermDirectionEnum::INPUT) {
            if (enableOutput) {
              cout << "Warning: " << net->getName() << " has more than one driver pin\n";
            }
          }
          if (sinkIdx >= nodes.size()) {
            if (enableOutput) {
              cout << "Warning: " << net->getName() << " does not have driver pin\n";
            }
            sinkIdx %= nodes.size();
          }
          nodes[sinkIdx] = node.get();
          sinkIdx++;
        }
        pin2Nodes[node->getPin()].push_back(node.get());
      } else {
        cout << "Error: unknown pin type in initGR_genTopology_net\n";
      }
    }
  }

  // if (nodes[0] == nullptr) {
  //   cout << "Error: net " << net->getName() << " does not have driver pin\n";
  //   exit(1);
  // }

  net->setRoot(nodes[0]);
  // populate pin2RPins
  for (auto &rpin: net->getRPins()) {
    if (rpin->getFrTerm()) {
      pin2RPins[rpin->getFrTerm()].push_back(rpin.get());
    }
  }
  // update nodes location based on rpin
  for (auto &[pin, nodes]: pin2Nodes) {
    if (pin2RPins.find(pin) == pin2RPins.end()) {
      cout << "Error: pin not found in pin2RPins\n";
      exit(1);
    }
    if (pin2RPins[pin].size() != nodes.size()) {
      cout << "Error: mismatch in nodes and ripins size\n";
      exit(1);
    }
    auto &rpins = pin2RPins[pin];
    for (int i = 0; i < (int)nodes.size(); i++) {
      auto rpin = rpins[i];
      auto node = nodes[i];
      frPoint pt;
      if (rpin->getFrTerm()->typeId() == frcInstTerm) {
        auto inst = static_cast<frInstTerm*>(rpin->getFrTerm())->getInst();
        frTransform shiftXform;
        inst->getTransform(shiftXform);
        shiftXform.set(frOrient(frcR0));
        rpin->getAccessPoint()->getPoint(pt);
        pt.transform(shiftXform);
      } else {
        rpin->getAccessPoint()->getPoint(pt);
      }
      node->setLoc(pt);
      node->setLayerNum(rpin->getAccessPoint()->getLayerNum());
    }
  }

  // for (int i = 0; i < nodes.size(); i++) {
  //   auto node = nodes[i];
  //   if (!node) {
  //     cout << "Error: " << net->getName() << " node " << i << " is 0x0\n";
  //     exit(1);
  //   }
  // }

  // map<pair<int, int>, vector<frNode*> > gcellIdx2Nodes;
  auto &gcellIdx2Nodes = net2GCellIdx2Nodes[net];
  // map<frNode*, vector<frNode*> > gcellNode2RPinNodes;
  auto &gcellNode2RPinNodes = net2GCellNode2RPinNodes[net];

  // prep for 2D topology generation in case two nodes are more than one rpin in same gcell
  // topology genration works on gcell (center-to-center) level
  frPoint apLoc, apGCellIdx;
  for (auto node: nodes) {
    node->getLoc(apLoc);
    design->getTopBlock()->getGCellIdx(apLoc, apGCellIdx);
    gcellIdx2Nodes[make_pair(apGCellIdx.x(), apGCellIdx.y())].push_back(node);
  }

  // generate gcell-level node
  // vector<frNode*> gcellNodes(gcellIdx2Nodes.size(), nullptr);
  auto &gcellNodes = net2GCellNodes[net];
  gcellNodes.resize(gcellIdx2Nodes.size(), nullptr);

  vector<unique_ptr<frNode> > tmpGCellNodes;
  sinkIdx = 1;
  unsigned rootIdx = 0;
  unsigned rootIdxCnt = 0;
  for (auto &[gcellIdx, localNodes]: gcellIdx2Nodes) {
    bool hasRoot = false;
    for (auto localNode: localNodes) {
      if (localNode == nodes[0]) {
        hasRoot = true;
      }
    }

    frBox gcellBox;
    auto gcellNode = make_unique<frNode>();
    gcellNode->setType(frNodeTypeEnum::frcSteiner);
    design->getTopBlock()->getGCellBox(frPoint(gcellIdx.first, gcellIdx.second), gcellBox);
    frPoint loc((gcellBox.left() + gcellBox.right()) / 2, (gcellBox.bottom() + gcellBox.top()) / 2);
    gcellNode->setLayerNum(2);
    gcellNode->setLoc(loc);
    if (!hasRoot) {
      gcellNode->setId(net->getNodes().back()->getId() + sinkIdx + 1);
      gcellNodes[sinkIdx] = gcellNode.get();
      sinkIdx++;
    } else {
      gcellNode->setId(net->getNodes().back()->getId() + 1);
      gcellNodes[0] = gcellNode.get();
      rootIdx = rootIdxCnt;
    }
    gcellNode2RPinNodes[gcellNode.get()] = localNodes;
    tmpGCellNodes.push_back(move(gcellNode));
    rootIdxCnt++;
  }
  net->setFirstNonRPinNode(gcellNodes[0]);

  net->addNode(tmpGCellNodes[rootIdx]);
  for (unsigned i = 0; i < tmpGCellNodes.size(); i++) {
    if (i != rootIdx) {
      net->addNode(tmpGCellNodes[i]);
    }
  }

  for (unsigned i = 0; i < gcellNodes.size(); i++) {
    auto node = gcellNodes[i];
    if (!node) {
      cout << "Error: gcell node " << i << " is 0x0\n";
    }
  }

  if (gcellNodes.size() <= 1) {
    return;
  }

  net->setRootGCellNode(gcellNodes[0]);

  // cout << "gcellNodes.size() = " << gcellNodes.size() << "\n";
  // for (auto gcellNode: gcellNodes) {
  //   cout << "  gcellNodeIdx = " << distance(gcellNodes[0]->getIter(), gcellNode->getIter()) << "\n";
  // }

  auto &steinerNodes = net2SteinerNodes[net];
  // if (gcellNodes.size() >= 150) {
  // TODO: remove connFig instantiation to match FLUTE behavior
  if (false) {
    // generate mst topology
    genMSTTopology(gcellNodes);

    // sanity check
    for (unsigned i = 1; i < gcellNodes.size(); i++) {
      if (gcellNodes[i]->getParent() == nullptr) {
        cout << "Error: non-root gcell node does not have parent\n";
      }
    }

    // generate steiner tree from MST
    genSTTopology_HVW(gcellNodes, steinerNodes);
    // generate shapes and update congestion map
    for (auto node: gcellNodes) {
      // add shape from child to parent
      if (node->getParent()) {
        auto parent = node->getParent();
        frPoint childLoc, parentLoc;
        frPoint bp, ep;
        node->getLoc(childLoc);
        parent->getLoc(parentLoc);
        if (childLoc < parentLoc) {
          bp = childLoc;
          ep = parentLoc;
        } else {
          bp = parentLoc;
          ep = childLoc;
        }

        auto uPathSeg = make_unique<grPathSeg>();
        uPathSeg->setChild(node);
        uPathSeg->setParent(parent);
        uPathSeg->addToNet(net);
        uPathSeg->setPoints(bp, ep);
        // 2D shapes are all on layerNum == 2
        // assuming (layerNum / - 1) == congestion map idx
        uPathSeg->setLayerNum(2);

        frPoint bpIdx, epIdx;
        design->getTopBlock()->getGCellIdx(bp, bpIdx);
        design->getTopBlock()->getGCellIdx(ep, epIdx);

        // update congestion map
        // horizontal
        unsigned zIdx = 0;
        if (bpIdx.y() == epIdx.y()) {
          for (int xIdx = bpIdx.x(); xIdx < epIdx.x(); xIdx++) {
            cmap->addDemand(xIdx, bpIdx.y(), zIdx, frDirEnum::E);
          }
        } else {
          for (int yIdx = bpIdx.y(); yIdx < epIdx.y(); yIdx++) {
            cmap->addDemand(bpIdx.x(), yIdx, zIdx, frDirEnum::N);
          }
        }

        unique_ptr<grShape> uShape(std::move(uPathSeg));
        net->addGRShape(uShape);
      }
    }

    for (auto node: steinerNodes) {
      // add shape from child to parent
      if (node->getParent()) {
        auto parent = node->getParent();
        frPoint childLoc, parentLoc;
        frPoint bp, ep;
        node->getLoc(childLoc);
        parent->getLoc(parentLoc);
        if (childLoc < parentLoc) {
          bp = childLoc;
          ep = parentLoc;
        } else {
          bp = parentLoc;
          ep = childLoc;
        }

        auto uPathSeg = make_unique<grPathSeg>();
        uPathSeg->setChild(node);
        uPathSeg->setParent(parent);
        uPathSeg->addToNet(net);
        uPathSeg->setPoints(bp, ep);
        // 2D shapes are all on layerNum == 2
        // assuming (layerNum / - 1) == congestion map idx
        uPathSeg->setLayerNum(2);

        frPoint bpIdx, epIdx;
        design->getTopBlock()->getGCellIdx(bp, bpIdx);
        design->getTopBlock()->getGCellIdx(ep, epIdx);

        // update congestion map
        // horizontal
        unsigned zIdx = 0;
        if (bpIdx.y() == epIdx.y()) {
          for (int xIdx = bpIdx.x(); xIdx < epIdx.x(); xIdx++) {
            cmap->addDemand(xIdx, bpIdx.y(), zIdx, frDirEnum::E);
          }
        } else {
          for (int yIdx = bpIdx.y(); yIdx < epIdx.y(); yIdx++) {
            cmap->addDemand(bpIdx.x(), yIdx, zIdx, frDirEnum::N);
          }
        }

        unique_ptr<grShape> uShape(std::move(uPathSeg));
        net->addGRShape(uShape);
      }
    }
  } else {
    genSTTopology_FLUTE(gcellNodes, steinerNodes);
  }

  // connect rpin node to gcell center node
  for (auto &[gcellNode, localNodes]: gcellNode2RPinNodes) {
    for (auto localNode: localNodes) {
      if (localNode == nodes[0]) {
        gcellNode->setParent(localNode);
        localNode->addChild(gcellNode);
      } else {
        gcellNode->addChild(localNode);
        localNode->setParent(gcellNode);
      }
    }
  }

  // sanity check
  for (int i = 1; i < nodes.size(); i++) {
    if (nodes[i]->getParent() == nullptr) {
      cout << "Error: non-root node does not have parent\n";
    }
  }
  if (nodes.size() > 1 && nodes[0]->getChildren().size() == 0) {
    cout << "Error: root does not have any children\n";
  }
}
