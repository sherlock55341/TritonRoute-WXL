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

void FlexGR::layerAssign() {
  cout << "layer assignment...\n";
  vector<pair<int, frNet*> > sortedNets;
  for (auto &uNet: design->getTopBlock()->getNets()) {
    auto net = uNet.get();
    if (net2GCellNodes.find(net) == net2GCellNodes.end() || net2GCellNodes[net].size() <= 1) {
      continue;
    }
    frCoord llx = INT_MAX;
    frCoord lly = INT_MAX;
    frCoord urx = INT_MIN;
    frCoord ury = INT_MIN;
    for (auto &rpin: net->getRPins()) {
      frBox bbox;
      rpin->getBBox(bbox);
      llx = min(bbox.left(), llx);
      lly = min(bbox.bottom(), lly);
      urx = max(bbox.right(), urx);
      ury = max(bbox.top(), ury);
    }
    int numRPins = net->getRPins().size();
    int ratio = ((urx - llx) + (ury - lly)) / (numRPins);
    sortedNets.push_back(make_pair(ratio, net));
  }

  // sort
  struct sort_net {
    bool operator()(const std::pair<int, frNet*> &left, const std::pair<int, frNet*> &right) {
      if (left.first == right.first) {
        return (left.second->getId() < right.second->getId());
      } else {
        return (left.first < right.first);
      }
    }
  };
  // sort(sortedNets.begin(), sortedNets.end(), [](const auto& x, const auto& y){return (x.first == y.first) ? (x.second->getId() < y.second->getId()) : x.first < y.first;});
  sort(sortedNets.begin(), sortedNets.end(), sort_net());

  for (auto &[ratio, net]: sortedNets) {
    // cout << net->getName() << " " << ratio << endl;
    layerAssign_net(net);
  }

  // for (auto &net: design->getTopBlock()->getNets()) {
  //   layerAssign_net(net.get());
  // }
  cout << "done layer assignment...\n";
}

void FlexGR::layerAssign_net(frNet *net) {
  net->clearGRShapes();

  if (net2GCellNodes.find(net) == net2GCellNodes.end() || net2GCellNodes[net].size() <= 1) {
    return;
  }

  // auto regionQuery = getRegionQuery();
  // // remove existing shapes for 2D
  // for (auto &uShape: net->getGRShapes()) {
  //   regionQuery->removeGRObj(uShape.get());
  // }

  // update net2GCellNode2RPinNodes
  auto &gcellNode2RPinNodes = net2GCellNode2RPinNodes[net];
  gcellNode2RPinNodes.clear();
  unsigned rpinNodeSize = net->getRPins().size();
  unsigned nodeCnt = 0;

  for (auto &node: net->getNodes()) {
    if (nodeCnt == rpinNodeSize) {
      net->setFirstNonRPinNode(node.get());
      break;
    }

    if (node.get() == net->getRoot()) {
      gcellNode2RPinNodes[node->getChildren().front()].push_back(node.get());
    } else {
      gcellNode2RPinNodes[node->getParent()].push_back(node.get());
    }
    nodeCnt++;
  }

  // break connections between rpin and gcell nodes
  auto &nodes = net->getNodes();
  unsigned rpinNodeCnt = 0;

  // cout << net->getName() << endl << flush;

  for (auto &node: nodes) {
    if (node.get() == net->getRoot()) {
      node->getChildren().front()->setParent(nullptr);
      net->setRootGCellNode(node->getChildren().front());
      node->clearChildren();
    } else {
      node->getParent()->removeChild(node.get());
      node->setParent(nullptr);
    }
    rpinNodeCnt++;
    if (rpinNodeCnt >= rpinNodeSize) {
      break;
    }
  }

  for (auto &node: net->getNodes()) {
    node->setConnFig(nullptr);
  }

  // cout << net->getName() << " " << net2GCellNodes[net].size() + net2SteinerNodes[net].size() << endl << flush;

  // vector<vector<unsigned> > bestLayerCosts(net2GCellNodes[net].size() + net2SteinerNodes[net].size(), vector<unsigned>(cmap->getNumLayers(), UINT_MAX));
  // vector<vector<unsigned> > bestLayerCombs(net2GCellNodes[net].size() + net2SteinerNodes[net].size(), vector<unsigned>(cmap->getNumLayers(), 0));

  int numNodes = net->getNodes().size() - net->getRPins().size();
  vector<vector<unsigned> > bestLayerCosts(numNodes, vector<unsigned>(cmap->getNumLayers(), UINT_MAX));
  vector<vector<unsigned> > bestLayerCombs(numNodes, vector<unsigned>(cmap->getNumLayers(), 0));

  // recursively compute the best layer for each node from root (post-order traversal)
  layerAssign_node_compute(net->getRootGCellNode(), net, bestLayerCosts, bestLayerCombs);

  // recursively update nodes to 3D
  frLayerNum minCostLayerNum = 0;
  unsigned minCost = UINT_MAX;
  int rootIdx = distance(net->getFirstNonRPinNode()->getIter(), net->getRootGCellNode()->getIter());

  for (frLayerNum layerNum = 0; layerNum < cmap->getNumLayers(); layerNum++) {
    // cout << " layerNum == " << layerNum << ", cost = " << bestLayerCosts[rootIdx][layerNum] << endl;
    if (bestLayerCosts[rootIdx][layerNum] < minCost) {
      minCostLayerNum = layerNum;
      minCost = bestLayerCosts[rootIdx][layerNum];
    }
  }
  // frPoint rootLoc;
  // net2GCellNodes[net][0]->getLoc(rootLoc);
  // cout << "  root layerNum == " << minCostLayerNum << endl;
  // cout << "  root at (" << rootLoc.x() / 2000.0 << ", " << rootLoc.y() / 2000.0 << ")\n";
  layerAssign_node_commit(net->getRootGCellNode(), net, minCostLayerNum, bestLayerCombs);

  // create shapes and update congestion
  for (auto &uNode: net->getNodes()) {
    auto node = uNode.get();
    if (node->getParent() == nullptr) {
      continue;
    }
    if (node->getType() == frNodeTypeEnum::frcPin ||
        node->getParent()->getType() == frNodeTypeEnum::frcPin) {
      continue;
    }
    // steiner-to-steiner
    auto parent = node->getParent();
    if (node->getLayerNum() == node->getParent()->getLayerNum()) {
      // pathSeg
      frPoint currLoc, parentLoc, bp, ep;
      node->getLoc(currLoc);
      parent->getLoc(parentLoc);

      if (currLoc < parentLoc) {
        bp = currLoc;
        ep = parentLoc;
      } else {
        bp = parentLoc;
        ep = currLoc;
      }

      auto uPathSeg = make_unique<grPathSeg>();
      uPathSeg->setChild(node);
      uPathSeg->setParent(parent);
      uPathSeg->addToNet(net);
      uPathSeg->setPoints(bp, ep);
      uPathSeg->setLayerNum(node->getLayerNum());

      frPoint bpIdx, epIdx;
      design->getTopBlock()->getGCellIdx(bp, bpIdx);
      design->getTopBlock()->getGCellIdx(ep, epIdx);

      // update congestion map
      // horizontal
      unsigned zIdx = node->getLayerNum() / 2 - 1;
      if (bpIdx.y() == epIdx.y()) {
        for (int xIdx = bpIdx.x(); xIdx < epIdx.x(); xIdx++) {
          cmap->addRawDemand(xIdx, bpIdx.y(), zIdx, frDirEnum::E);
          cmap->addRawDemand(xIdx + 1, bpIdx.y(), zIdx, frDirEnum::E);
        }
      } else {
        for (int yIdx = bpIdx.y(); yIdx < epIdx.y(); yIdx++) {
          cmap->addRawDemand(bpIdx.x(), yIdx, zIdx, frDirEnum::N);
          cmap->addRawDemand(bpIdx.x(), yIdx + 1, zIdx, frDirEnum::N);
        }
      }

      // assign to child
      node->setConnFig(uPathSeg.get());

      unique_ptr<grShape> uShape(std::move(uPathSeg));
      net->addGRShape(uShape);
    } else {
      // via
      frPoint loc;
      frLayerNum beginLayerNum, endLayerNum;
      node->getLoc(loc);
      beginLayerNum = node->getLayerNum();
      endLayerNum = parent->getLayerNum();

      auto uVia = make_unique<grVia>();
      uVia->setChild(node);
      uVia->setParent(parent);
      uVia->addToNet(net);
      uVia->setOrigin(loc);
      uVia->setViaDef(design->getTech()->getLayer((beginLayerNum + endLayerNum) / 2)->getDefaultViaDef());

      // assign to child
      node->setConnFig(uVia.get());

      // TODO: update congestion map

      net->addGRVia(uVia);
    }

  }

}

// get the costs of having currNode to parent edge on all layers
void FlexGR::layerAssign_node_compute(frNode *currNode,
                                      frNet *net,
                                      vector<vector<unsigned> > &bestLayerCosts,
                                      vector<vector<unsigned> > &bestLayerCombs) {
  if (currNode == nullptr) {
    return;
  }

  if (currNode->getChildren().empty()) {
    layerAssign_node_compute(nullptr, net, bestLayerCosts, bestLayerCombs);
  } else {
    for (auto child: currNode->getChildren()) {
      layerAssign_node_compute(child, net, bestLayerCosts, bestLayerCombs);
    }
  }

  unsigned numChild = currNode->getChildren().size();
  unsigned numComb = 1;
  unsigned currLayerCost = UINT_MAX;
  // since max degree is four (at most three children), so this should not overflow
  for (unsigned i = 0; i < numChild; i++) {
    numComb *= cmap->getNumLayers();
  }
  int currNodeIdx = distance(net->getFirstNonRPinNode()->getIter(), currNode->getIter());
  // cout << "   currNodeIdx = " << currNodeIdx << endl;

  // iterate over all combinations and get the combination with lowest overall cost
  for (int layerNum = 0; layerNum < cmap->getNumLayers(); layerNum++) {
    unsigned currLayerBestCost = UINT_MAX;
    unsigned currLayerBestComb = 0;
    for (unsigned comb = 0; comb < numComb; comb++) {
      // get upstream via cost
      unsigned upstreamViaCost = 0;
      int minPinLayerNum = INT_MAX;
      int maxPinLayerNum = INT_MIN;
      if (net2GCellNode2RPinNodes[net].find(currNode) != net2GCellNode2RPinNodes[net].end()) {
        auto &rpinNodes = net2GCellNode2RPinNodes[net][currNode];
        for (auto rpinNode: rpinNodes) {
          // convert to cmap layer
          auto pinLayerNum = rpinNode->getLayerNum() / 2 - 1;
          if (minPinLayerNum > pinLayerNum) {
            minPinLayerNum = pinLayerNum;
          }
          if (maxPinLayerNum < pinLayerNum) {
            maxPinLayerNum = pinLayerNum;
          }
        }
      }

      // get downstream via cost
      unsigned downstreamViaCost = 0;
      unsigned downstreamCost = 0;
      unsigned currComb = comb;
      int downstreamMinLayerNum = INT_MAX;
      int downstreamMaxLayerNum = INT_MIN;

      for (auto child: currNode->getChildren()) {
        int childNodeIdx = distance(net->getFirstNonRPinNode()->getIter(), child->getIter());
        int childLayerNum = currComb % cmap->getNumLayers();
        if (downstreamMinLayerNum > childLayerNum) {
          downstreamMinLayerNum = childLayerNum;
        }
        if (downstreamMaxLayerNum < childLayerNum) {
          downstreamMaxLayerNum = childLayerNum;
        }
        currComb /= cmap->getNumLayers();

        // add downstream cost
        downstreamCost += bestLayerCosts[childNodeIdx][childLayerNum];
      }

      // downstreamViaCost = (zHeights[max(layerNum, max(maxPinLayerNum, downstreamMaxLayerNum)) / 2 - 1] -
      //                     zHeights[min(layerNum, min(minPinLayerNum, downstreamMinLayerNum)) / 2 - 1]) * VIACOST;
      // TODO: tune the via cost here
      downstreamViaCost = (max(layerNum, max(maxPinLayerNum, downstreamMaxLayerNum)) -
                           min(layerNum, min(minPinLayerNum, downstreamMinLayerNum))) * VIACOST;

      // get upstream edge congestion cost
      unsigned congestionCost = 0;
      // bool isLayerBlocked = layerNum <= (VIA_ACCESS_LAYERNUM / 2 - 1);
      bool isLayerBlocked = false;
      bool throughOverFlow = false;

      frPoint currLoc, parentLoc;
      frPoint beginIdx, endIdx;
      currNode->getLoc(currLoc);
      if (currNode->getParent()) {
        auto parent = currNode->getParent();
        parent->getLoc(parentLoc);
      } else {
        parentLoc = currLoc;
      }

      if (layerNum <= (VIA_ACCESS_LAYERNUM / 2 - 1)) {
        congestionCost += VIACOST * 8;
      }

      if (parentLoc.x() != currLoc.x() || parentLoc.y() != currLoc.y()) {
        if (parentLoc < currLoc) {
          design->getTopBlock()->getGCellIdx(parentLoc, beginIdx);
          design->getTopBlock()->getGCellIdx(currLoc, endIdx);
        } else {
          design->getTopBlock()->getGCellIdx(currLoc, beginIdx);
          design->getTopBlock()->getGCellIdx(parentLoc, endIdx);
        }
        // horz
        if (beginIdx.y() == endIdx.y()) {
          if (design->getTech()->getLayer((layerNum + 1) * 2)->getDir() == frcVertPrefRoutingDir) {
            isLayerBlocked = true;
          }
          int yIdx = beginIdx.y();
          for (int xIdx = beginIdx.x(); xIdx < endIdx.x(); xIdx++) {
            auto supply = cmap->getRawSupply(xIdx, yIdx, layerNum, frDirEnum::E);
            // if (supply == 0) {
            //   supply = 1;
            // }
            auto demand = cmap->getRawDemand(xIdx, yIdx, layerNum, frDirEnum::E);
            // block cost
            if (isLayerBlocked || cmap->hasBlock(xIdx, yIdx, layerNum, frDirEnum::E)) {
              congestionCost += BLOCKCOST * 100;
            }
            // congestion cost
            if (demand > supply / 4) {
              congestionCost += (demand * 10 / (supply + 1));
            }
            // if (true) {
            //   congestionCost += (demand * 8 / (1.0 + exp(supply - demand)) / (supply + 1));
            // }

            // overflow
            if (demand >= supply) {
              congestionCost += MARKERCOST * 8;
              // throughOverFlow = true;
            }
          }
        } else {
          if (design->getTech()->getLayer((layerNum + 1) * 2)->getDir() == frcHorzPrefRoutingDir) {
            isLayerBlocked = true;
          }
          int xIdx = beginIdx.x();
          for (int yIdx = beginIdx.y(); yIdx < endIdx.y(); yIdx++) {
            auto supply = cmap->getRawSupply(xIdx, yIdx, layerNum, frDirEnum::N);
            // if (supply == 0) {
            //   supply = 1;
            // }
            auto demand = cmap->getRawDemand(xIdx, yIdx, layerNum, frDirEnum::N);
            if (isLayerBlocked || cmap->hasBlock(xIdx, yIdx, layerNum, frDirEnum::N)) {
              congestionCost += BLOCKCOST * 100;
            }
            // congestion cost
            if (demand > supply / 4) {
              congestionCost += (demand * 10 / (supply + 1));
            }
            // if (true) {
            //   congestionCost += (demand * 8 / (1.0 + exp(supply - demand)) / (supply + 1));
            // }
            // overflow
            if (demand >= supply) {
              congestionCost += MARKERCOST * 8;
              // throughOverFlow = true;
            }
          }
        }
      }

      // if (throughOverFlow) {
      //   currLayerCost = upstreamViaCost + downstreamViaCost + 10000 * congestionCost + downstreamCost;
      // } else {
        currLayerCost = upstreamViaCost + downstreamCost + downstreamViaCost + congestionCost;
      // }

      // get overall cost
      // currLayerCost = upstreamViaCost + downstreamViaCost + congestionCost + downstreamCost;

      if (currLayerCost < currLayerBestCost) {
        currLayerBestCost = currLayerCost;
        currLayerBestComb = comb;
      }
    }
    bestLayerCosts[currNodeIdx][layerNum] = currLayerBestCost;
    bestLayerCombs[currNodeIdx][layerNum] = currLayerBestComb;
  }
}

void FlexGR::layerAssign_node_commit(frNode *currNode,
                                     frNet *net,
                                     frLayerNum layerNum, // which layer the connection from currNode to parentNode should be on
                                     vector<vector<unsigned> > &bestLayerCombs) {
  if (currNode == nullptr) {
    return;
  }
  int currNodeIdx = distance(net->getFirstNonRPinNode()->getIter(), currNode->getIter());
  vector<frNode*> children(currNode->getChildren().size(), nullptr);
  unsigned childIdx = 0;
  for (auto child: currNode->getChildren()) {
    int childNodeIdx = distance(net->getFirstNonRPinNode()->getIter(), child->getIter());
    if (childNodeIdx >= (int)bestLayerCombs.size()) {
      cout << net->getName() << endl;
      cout << "Error: non-pin gcell or non-steiner child node, childNodeIdx = " << childNodeIdx << ", currNodeIdx = " << currNodeIdx << ", bestLayerCombs.size() = " << bestLayerCombs.size() << "\n";
      frPoint loc1, loc2;
      currNode->getLoc(loc1);
      child->getLoc(loc2);
      cout << "currNodeLoc = (" << loc1.x() / 2000.0 << ", " << loc1.y() / 2000.0 << "), childLoc = (" << loc2.x() / 2000.0 << ", " << loc2.y() / 2000.0 << ")\n";
      cout << "currNodeType = " << (int)(currNode->getType()) << ", childNodeType = " << (int)(child->getType()) << endl;
      exit(1);
    }

    if (currNodeIdx >= (int)bestLayerCombs.size()) {
      cout << "Error: non-pin gcell or non-steiner node, currNodeIdx = " << currNodeIdx << ", parentNodeIdx = " << distance(net->getFirstNonRPinNode()->getIter(), currNode->getParent()->getIter()) << "\n";
      frPoint loc1, loc2;
      currNode->getLoc(loc1);
      currNode->getParent()->getLoc(loc2);
      cout << "currNodeLoc = (" << loc1.x() / 2000.0 << ", " << loc1.y() / 2000.0 << "), parentLoc = (" << loc2.x() / 2000.0 << ", " << loc2.y() / 2000.0 << ")\n";
      cout << "currNodeType = " << (int)(currNode->getType()) << endl;
      exit(1);
    }
    if (child->getType() == frNodeTypeEnum::frcPin) {
      frPoint loc;
      child->getLoc(loc);
      cout << "Error1: currNodeIdx = " << currNodeIdx << ", should not commit pin node, loc(" << loc.x() / 2000.0 << ", " << loc.y() / 2000.0 << ")\n";
      exit(1);
    }
    children[childIdx] = child;
    childIdx++;
  }

  auto comb = bestLayerCombs[currNodeIdx][layerNum];

  if (children.empty()) {
    layerAssign_node_commit(nullptr, net, 0, bestLayerCombs);
  } else {
    for (auto &child: children) {
      if (child->getType() == frNodeTypeEnum::frcPin) {
        frPoint loc;
        child->getLoc(loc);
        cout << "Error2: should not commit pin node, loc(" << loc.x() / 2000.0 << ", " << loc.y() / 2000.0 << ")\n";
        exit(1);
      }
      layerAssign_node_commit(child, net, comb % cmap->getNumLayers(), bestLayerCombs);
      comb /= cmap->getNumLayers();
    }
  }

  // move currNode to its best layer (tech layerNum)
  currNode->setLayerNum((layerNum + 1) * 2);

  // tech layer num, not grid layer num
  set<frLayerNum> nodeLayerNums;
  map<frLayerNum, vector<frNode*> > layerNum2Children;
  // sub nodes are created at same loc as currNode but differnt layerNum
  // since we move from 2d to 3d
  map<frLayerNum, frNode*> layerNum2SubNode;

  map<frLayerNum, vector<frNode*> > layerNum2RPinNodes;

  nodeLayerNums.insert(currNode->getLayerNum());
  for (auto &child: children) {
    nodeLayerNums.insert(child->getLayerNum());
    layerNum2Children[child->getLayerNum()].push_back(child);
  }

  bool hasRootNode = false;
  // insert rpin layerNum if exists
  if (net2GCellNode2RPinNodes[net].find(currNode) != net2GCellNode2RPinNodes[net].end()) {
    auto &rpinNodes = net2GCellNode2RPinNodes[net][currNode];
    for (auto &rpinNode: rpinNodes) {
      if (rpinNode->getType() != frNodeTypeEnum::frcPin) {
        cout << "Error: rpinNode is not rpin" << endl;
        exit(1);
      }
      nodeLayerNums.insert(rpinNode->getLayerNum());
      layerNum2RPinNodes[rpinNode->getLayerNum()].push_back(rpinNode);
      if (rpinNode == net->getRoot()) {
        hasRootNode = true;
      }
    }
  }

  frPoint currNodeLoc;
  currNode->getLoc(currNodeLoc);

  for (auto layerNum = *(nodeLayerNums.begin()); layerNum <= *(nodeLayerNums.rbegin()); layerNum += 2) {
    // create node if the layer number is not equal to currNode layerNum
    if (layerNum != currNode->getLayerNum()) {
      auto uNode = make_unique<frNode>();
      uNode->setType(frNodeTypeEnum::frcSteiner);
      uNode->setLoc(currNodeLoc);
      uNode->setLayerNum(layerNum);
      layerNum2SubNode[layerNum] = uNode.get();
      net->addNode(uNode);
    } else {
      layerNum2SubNode[layerNum] = currNode;
    }
  }
  // if (layerNum2SubNode.find(currNode->getLayerNum()) == layerNum2SubNode.end()) {
  //   cout << "Error: currNode is not inserted as subNode\n";
  //   exit(1);
  // }

  // update connectivity between children and current sub nodes
  currNode->clearChildren();

  frLayerNum parentLayer = hasRootNode ? net->getRoot()->getLayerNum() : currNode->getLayerNum();

  for (auto layerNum = *(nodeLayerNums.begin()); layerNum <= *(nodeLayerNums.rbegin()); layerNum += 2) {
    // connect children nodes and sub node (including currNode) (i.e., planar)
    if (layerNum2Children.find(layerNum) != layerNum2Children.end()) {
      for (auto child: layerNum2Children[layerNum]) {
        child->setParent(layerNum2SubNode[layerNum]);
        layerNum2SubNode[layerNum]->addChild(child);
      }
    }
    // connect vertical
    if (layerNum < parentLayer) {
      if (layerNum + 2 > *(nodeLayerNums.rbegin())) {
        cout << "Error: layerNum out of upper bound\n";
        exit(1);
      }
      layerNum2SubNode[layerNum]->setParent(layerNum2SubNode[layerNum + 2]);
      layerNum2SubNode[layerNum + 2]->addChild(layerNum2SubNode[layerNum]);
    } else if (layerNum > parentLayer) {
      if (layerNum - 2 < *(nodeLayerNums.begin())) {
        cout << "Error: layerNum out of lower bound\n";
        exit(1);
      }
      layerNum2SubNode[layerNum]->setParent(layerNum2SubNode[layerNum - 2]);
      layerNum2SubNode[layerNum - 2]->addChild(layerNum2SubNode[layerNum]);
    }
  }

  // update connectivity if there is local rpin node
  for (auto &[layerNum, rpinNodes]: layerNum2RPinNodes) {
    for (auto rpinNode: rpinNodes) {
      // rpinNode->reset();
      if (rpinNode == net->getRoot()) {
        // if (layerNum2SubNode[layerNum]->getParent()) {
        //   cout << "Error: root gcellNode already has parent\n";
        //   exit(1);
        // }
        layerNum2SubNode[layerNum]->setParent(rpinNode);
        rpinNode->addChild(layerNum2SubNode[layerNum]);
      } else {
        rpinNode->setParent(layerNum2SubNode[layerNum]);
        layerNum2SubNode[layerNum]->addChild(rpinNode);
      }
    }
  }
}
