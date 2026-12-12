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

void FlexGR::initGR_patternRoute() {
  vector<pair<pair<frNode*, frNode*>, int> > patternRoutes; // <childNode, parentNode>, ripup cnt
  // init
  initGR_patternRoute_init(patternRoutes);
  // route
  initGR_patternRoute_route(patternRoutes);
}

void FlexGR::initGR_patternRoute_init(vector<pair<pair<frNode*, frNode*>, int> > &patternRoutes) {
  for (auto &net: design->getTopBlock()->getNets()) {
    for (auto &node: net->getNodes()) {
      frNode *parentNode = node->getParent();
      if (parentNode == nullptr) {
        continue;
      }

      if (node->getType() != frNodeTypeEnum::frcSteiner || parentNode->getType() != frNodeTypeEnum::frcSteiner) {
        continue;
      }

      frPoint loc, parentLoc;
      node->getLoc(loc);
      parentNode->getLoc(parentLoc);
      if (loc.x() == parentLoc.x() || loc.y() == parentLoc.y()) {
        continue;
      }

      patternRoutes.push_back(make_pair(make_pair(node.get(), parentNode), 0));
    }
  }
}

void FlexGR::initGR_patternRoute_route(vector<pair<pair<frNode*, frNode*>, int> > &patternRoutes) {
  int maxIter = 2;
  for (int iter = 0; iter < maxIter; iter++) {
    initGR_patternRoute_route_iter(iter, patternRoutes, /*mode*/0);
  }
}

// mode 0 == L shape only
bool FlexGR::initGR_patternRoute_route_iter(int iter, vector<pair<pair<frNode*, frNode*>, int> > &patternRoutes, int mode) {
  bool hasOverflow = false;
  for (auto &patternRoutePair: patternRoutes) {
    auto &patternRoute = patternRoutePair.first;
    auto startNode = patternRoute.first;
    auto endNode = patternRoute.second;
    auto net = startNode->getNet();
    auto &rerouteCnt = patternRoutePair.second;
    bool doRoute = false;
    // bool doRoute = true;
    // the route has not been routed yet
    if (rerouteCnt == 0) {
      doRoute = true;
    }
    // check overflow along the path
    if (startNode->getParent() != endNode) {
      auto currNode = startNode;
      while (currNode != endNode) {
        if (hasOverflow2D(currNode, currNode->getParent())) {
          doRoute = true;
          break;
        }
        currNode = currNode->getParent();
      }
    }
    if (doRoute) {
      // ripup pattern routed wire and update congestion map
      if (rerouteCnt > 0) {
        auto currNode = startNode;
        while (currNode != endNode) {
          ripupRoute(currNode, currNode->getParent());
          // remove from endNode if parent is endNode
          if (currNode->getParent() == endNode) {
            endNode->removeChild(currNode);
          }
          if (currNode != startNode && currNode != endNode) {
            net->removeNode(currNode);
          }
          currNode = currNode->getParent();
        }

        // restore connection from start node to end node
        startNode->setParent(endNode);
        endNode->addChild(startNode);
      }
      // find current best route based on mode and update congestion map
      switch (mode) {
        case 0:
          patternRoute_LShape(startNode, endNode);
          break;
        case 1:
          break;
        default:
          ;
      }
      rerouteCnt++;
    }
  }
  return hasOverflow;
}

void FlexGR::patternRoute_LShape(frNode *child, frNode *parent) {
  auto net = child->getNet();
  frPoint childLoc, parentLoc;
  frPoint childGCellIdx, parentGCellIdx;
  child->getLoc(childLoc);
  parent->getLoc(parentLoc);

  design->getTopBlock()->getGCellIdx(childLoc, childGCellIdx);
  design->getTopBlock()->getGCellIdx(parentLoc, parentGCellIdx);

  frPoint cornerGCellIdx1(childGCellIdx.x(), parentGCellIdx.y());
  frPoint cornerGCellIdx2(parentGCellIdx.x(), childGCellIdx.y());

  // calculate corner1 cost
  double corner1Cost = 0;
  for (int xIdx = min(cornerGCellIdx1.x(), parentGCellIdx.x()); xIdx <= max(cornerGCellIdx1.x(), parentGCellIdx.x()); xIdx++) {
    auto rawSupply = cmap2D->getRawSupply(xIdx, cornerGCellIdx1.y(), 0, frDirEnum::E);
    auto rawDemand = cmap2D->getRawDemand(xIdx, cornerGCellIdx1.y(), 0, frDirEnum::E);
    corner1Cost += getCongCost(rawSupply, rawDemand);
    if (cmap2D->getRawDemand(xIdx, cornerGCellIdx1.y(), 0, frDirEnum::E) >= cmap2D->getRawSupply(xIdx, cornerGCellIdx1.y(), 0, frDirEnum::E)) {
      corner1Cost += BLOCKCOST;
    }
    if (cmap2D->hasBlock(xIdx, cornerGCellIdx1.y(), 0, frDirEnum::E)) {
      corner1Cost += BLOCKCOST * 100;
    }
  }
  for (int yIdx = min(cornerGCellIdx1.y(), childGCellIdx.y()); yIdx <= max(cornerGCellIdx1.y(), childGCellIdx.y()); yIdx++) {
    auto rawSupply = cmap2D->getRawSupply(cornerGCellIdx1.x(), yIdx, 0, frDirEnum::N);
    auto rawDemand = cmap2D->getRawDemand(cornerGCellIdx1.x(), yIdx, 0, frDirEnum::N);
    corner1Cost += getCongCost(rawSupply, rawDemand);
    if (cmap2D->getRawDemand(cornerGCellIdx1.x(), yIdx, 0, frDirEnum::N) >= cmap2D->getRawSupply(cornerGCellIdx1.x(), yIdx, 0, frDirEnum::N)) {
      corner1Cost += BLOCKCOST;
    }
    if (cmap2D->hasBlock(cornerGCellIdx1.x(), yIdx, 0, frDirEnum::N)) {
      corner1Cost += BLOCKCOST * 100;
    }
  }

  // calculate corner2 cost
  double corner2Cost = 0;
  for (int xIdx = min(cornerGCellIdx2.x(), childGCellIdx.x()); xIdx <= max(cornerGCellIdx2.x(), childGCellIdx.x()); xIdx++) {
    auto rawSupply = cmap2D->getRawSupply(xIdx, cornerGCellIdx2.y(), 0, frDirEnum::E);
    auto rawDemand = cmap2D->getRawDemand(xIdx, cornerGCellIdx2.y(), 0, frDirEnum::E);
    corner2Cost += getCongCost(rawSupply, rawDemand);
    if (cmap2D->getRawDemand(xIdx, cornerGCellIdx2.y(), 0, frDirEnum::E) >= cmap2D->getRawSupply(xIdx, cornerGCellIdx2.y(), 0, frDirEnum::E)) {
      corner2Cost += BLOCKCOST;
    }
    if (cmap2D->hasBlock(xIdx, cornerGCellIdx2.y(), 0, frDirEnum::E)) {
      corner2Cost += BLOCKCOST * 100;
    }
  }
  for (int yIdx = min(cornerGCellIdx2.y(), parentGCellIdx.y()); yIdx <= max(cornerGCellIdx2.y(), parentGCellIdx.y()); yIdx++) {
    auto rawSupply = cmap2D->getRawSupply(cornerGCellIdx2.x(), yIdx, 0, frDirEnum::N);
    auto rawDemand = cmap2D->getRawDemand(cornerGCellIdx2.x(), yIdx, 0, frDirEnum::N);
    corner2Cost += getCongCost(rawSupply, rawDemand);
    if (cmap2D->getRawDemand(cornerGCellIdx2.x(), yIdx, 0, frDirEnum::N) >= cmap2D->getRawSupply(cornerGCellIdx2.x(), yIdx, 0, frDirEnum::N)) {
      corner2Cost += BLOCKCOST;
    }
    if (cmap2D->hasBlock(cornerGCellIdx2.x(), yIdx, 0, frDirEnum::N)) {
      corner2Cost += BLOCKCOST * 100;
    }
  }

  if (corner1Cost < corner2Cost) {
    // create corner1 node
    auto uNode = make_unique<frNode>();
    uNode->setType(frNodeTypeEnum::frcSteiner);
    frPoint cornerLoc(childLoc.x(), parentLoc.y());
    uNode->setLoc(cornerLoc);
    uNode->setLayerNum(2);
    auto cornerNode = uNode.get();
    net->addNode(uNode);
    // maintain connectivity
    parent->removeChild(child);
    parent->addChild(cornerNode);
    cornerNode->setParent(parent);
    cornerNode->addChild(child);
    child->setParent(cornerNode);
    // update congestion
    for (int xIdx = min(cornerGCellIdx1.x(), parentGCellIdx.x()); xIdx < max(cornerGCellIdx1.x(), parentGCellIdx.x()); xIdx++) {
      cmap2D->addRawDemand(xIdx, cornerGCellIdx1.y(), 0, frDirEnum::E);
      cmap2D->addRawDemand(xIdx + 1, cornerGCellIdx1.y(), 0, frDirEnum::E);
    }
    for (int yIdx = min(cornerGCellIdx1.y(), childGCellIdx.y()); yIdx < max(cornerGCellIdx1.y(), childGCellIdx.y()); yIdx++) {
      cmap2D->addRawDemand(cornerGCellIdx1.x(), yIdx, 0, frDirEnum::N);
      cmap2D->addRawDemand(cornerGCellIdx1.x(), yIdx + 1, 0, frDirEnum::N);
    }
  } else {
    // create corner2 route
    auto uNode = make_unique<frNode>();
    uNode->setType(frNodeTypeEnum::frcSteiner);
    frPoint cornerLoc(parentLoc.x(), childLoc.y());
    uNode->setLoc(cornerLoc);
    uNode->setLayerNum(2);
    auto cornerNode = uNode.get();
    net->addNode(uNode);
    // maintain connectivity
    parent->removeChild(child);
    parent->addChild(cornerNode);
    cornerNode->setParent(parent);
    cornerNode->addChild(child);
    child->setParent(cornerNode);
    // update congestion
    for (int xIdx = min(cornerGCellIdx2.x(), childGCellIdx.x()); xIdx < max(cornerGCellIdx2.x(), childGCellIdx.x()); xIdx++) {
      cmap2D->addRawDemand(xIdx, cornerGCellIdx2.y(), 0, frDirEnum::E);
      cmap2D->addRawDemand(xIdx + 1, cornerGCellIdx2.y(), 0, frDirEnum::E);
    }
    for (int yIdx = min(cornerGCellIdx2.y(), parentGCellIdx.y()); yIdx < max(cornerGCellIdx2.y(), parentGCellIdx.y()); yIdx++) {
      cmap2D->addRawDemand(cornerGCellIdx2.x(), yIdx, 0, frDirEnum::N);
      cmap2D->addRawDemand(cornerGCellIdx2.x(), yIdx + 1, 0, frDirEnum::N);
    }
  }
}

double FlexGR::getCongCost(unsigned supply, unsigned demand) {
  return demand * (1.0 + 8.0 / (1.0 + exp(supply - demand))) / (supply + 1);
}

// child node and parent node must be colinear
void FlexGR::ripupRoute(frNode *child, frNode *parent) {
  frPoint childLoc, parentLoc, bp, ep;
  child->getLoc(childLoc);
  parent->getLoc(parentLoc);
  if (childLoc < parentLoc) {
    bp = childLoc;
    ep = parentLoc;
  } else {
    bp = parentLoc;
    ep = childLoc;
  }

  frPoint bpIdx, epIdx;
  design->getTopBlock()->getGCellIdx(bp, bpIdx);
  design->getTopBlock()->getGCellIdx(ep, epIdx);

  if (bpIdx.y() == epIdx.y()) {
    // horz
    int yIdx = bpIdx.y();
    for (int xIdx = bpIdx.x(); xIdx < epIdx.x(); xIdx++) {
      cmap2D->subRawDemand(xIdx, yIdx, 0, frDirEnum::E);
      cmap2D->subRawDemand(xIdx + 1, yIdx, 0, frDirEnum::E);
    }
  } else {
    // vert
    int xIdx = bpIdx.x();
    for (int yIdx = bpIdx.y(); yIdx < epIdx.y(); yIdx++) {
      cmap2D->subRawDemand(xIdx, yIdx, 0, frDirEnum::N);
      cmap2D->subRawDemand(xIdx, yIdx + 1, 0, frDirEnum::N);
    }
  }
}

// child node and parent node must be colinear
bool FlexGR::hasOverflow2D(frNode *child, frNode *parent) {
  bool isOverflow = false;
  frPoint childLoc, parentLoc, bp, ep;
  child->getLoc(childLoc);
  parent->getLoc(parentLoc);
  if (childLoc < parentLoc) {
    bp = childLoc;
    ep = parentLoc;
  } else {
    bp = parentLoc;
    ep = childLoc;
  }

  frPoint bpIdx, epIdx;
  design->getTopBlock()->getGCellIdx(bp, bpIdx);
  design->getTopBlock()->getGCellIdx(ep, epIdx);

  if (bpIdx.y() == epIdx.y()) {
    int yIdx = bpIdx.y();
    for (int xIdx = bpIdx.x(); xIdx <= epIdx.x(); xIdx++) {
      if (cmap2D->getRawDemand(xIdx, yIdx, 0, frDirEnum::E) > cmap2D->getRawSupply(xIdx, yIdx, 0, frDirEnum::E)) {
        isOverflow = true;
        break;
      }
    }
  } else {
    int xIdx = bpIdx.x();
    for (int yIdx = bpIdx.y(); yIdx <= epIdx.y(); yIdx++) {
      if (cmap2D->getRawDemand(xIdx, yIdx, 0, frDirEnum::N) > cmap2D->getRawSupply(xIdx, yIdx, 0, frDirEnum::N)) {
        isOverflow = true;
        break;
      }
    }
  }

  return isOverflow;
}
