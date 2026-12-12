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

void FlexGR::reportCong2DGolden(FlexGRCMap *baseCMap2D) {
  FlexGRCMap goldenCMap2D(baseCMap2D);

  for (auto &net: design->getTopBlock()->getNets()) {
    for (auto &uGRShape: net->getGRShapes()) {
      auto ps = static_cast<grPathSeg*>(uGRShape.get());
      frPoint bp, ep;
      ps->getPoints(bp, ep);

      frPoint bpIdx, epIdx;
      design->getTopBlock()->getGCellIdx(bp, bpIdx);
      design->getTopBlock()->getGCellIdx(ep, epIdx);

      // update golden 2D congestion map
      unsigned zIdx = 0;
      if (bpIdx.y() == epIdx.y()) {
        for (int xIdx = bpIdx.x(); xIdx < epIdx.x(); xIdx++) {
          goldenCMap2D.addRawDemand(xIdx, bpIdx.y(), zIdx, frDirEnum::E);
          goldenCMap2D.addRawDemand(xIdx + 1, bpIdx.y(), zIdx, frDirEnum::E);
        }
      } else {
        for (int yIdx = bpIdx.y(); yIdx < epIdx.y(); yIdx++) {
          goldenCMap2D.addRawDemand(bpIdx.x(), yIdx, zIdx, frDirEnum::N);
          goldenCMap2D.addRawDemand(bpIdx.x(), yIdx + 1, zIdx, frDirEnum::N);
        }
      }
    }
  }

  cout << "start reporting golden 2D congestion...";
  reportCong2D(&goldenCMap2D);
}

void FlexGR::reportCong2D(FlexGRCMap *cmap2D) {
  if (verbosity > 0) {
    cout << endl << "start reporting 2D congestion ...\n\n";
  }

  auto &gCellPatterns = design->getTopBlock()->getGCellPatterns();
  auto xgp = &(gCellPatterns.at(0));
  auto ygp = &(gCellPatterns.at(1));

  cout << "              #OverCon  %OverCon" << endl;
  cout << "Direction        GCell     GCell" << endl;
  cout << "--------------------------------" << endl;

  int numGCell = xgp->getCount() * ygp->getCount();
  int numOverConGCellH = 0;
  int numOverConGCellV = 0;
  double worstConH = 0.0;
  double worstConV = 0.0;
  vector<double> conH;
  vector<double> conV;

  for (unsigned xIdx = 0; xIdx < xgp->getCount(); xIdx++) {
    for (unsigned yIdx = 0; yIdx < ygp->getCount(); yIdx++) {
      // H
      // update num overCon GCell
      auto supplyH = cmap2D->getSupply(xIdx, yIdx, 0, frDirEnum::E);
      auto demandH = cmap2D->getDemand(xIdx, yIdx, 0, frDirEnum::E);
      if (demandH > supplyH && cmap2D->hasBlock(xIdx, yIdx, 0, frDirEnum::E) == false) {
        numOverConGCellH++;
      }
      // update worstCon
      if ((demandH * 100.0 / supplyH) > worstConH && cmap2D->hasBlock(xIdx, yIdx, 0, frDirEnum::E) == false) {
        worstConH = demandH * 100.0 / supplyH;
      }
      if (cmap2D->hasBlock(xIdx, yIdx, 0, frDirEnum::E) == false) {
        conH.push_back(demandH * 100.0 / supplyH);
      }
      // V
      // update num overCon GCell
      auto supplyV = cmap2D->getSupply(xIdx, yIdx, 0, frDirEnum::N);
      auto demandV = cmap2D->getDemand(xIdx, yIdx, 0, frDirEnum::N);
      if (demandV > supplyV && cmap2D->hasBlock(xIdx, yIdx, 0, frDirEnum::N) == false) {
        numOverConGCellV++;
      }
      // update worstCon
      if ((demandV * 100.0 / supplyV) > worstConV && cmap2D->hasBlock(xIdx, yIdx, 0, frDirEnum::N) == false) {
        worstConV = demandV * 100.0 / supplyV;
      }
      if (cmap2D->hasBlock(xIdx, yIdx, 0, frDirEnum::N) == false) {
        conV.push_back(demandV * 100.0 / supplyV);
      }
    }
  }

  sort(conH.begin(), conH.end());
  sort(conV.begin(), conV.end());

  cout << "    H        " << setw(8) << numOverConGCellH << "   " << setw(6) << fixed << numOverConGCellH * 100.0 / numGCell << "%\n";
  cout << "    V        " << setw(8) << numOverConGCellV << "   " << setw(6) << fixed << numOverConGCellV * 100.0 / numGCell << "%\n";
  cout << "worstConH: " << setw(6) << fixed << worstConH << "%\n";
  // cout << "  25-pencentile congestion H: " << conH[int(conH.size() * 0.25)] << "%\n";
  // cout << "  50-pencentile congestion H: " << conH[int(conH.size() * 0.50)] << "%\n";
  // cout << "  75-pencentile congestion H: " << conH[int(conH.size() * 0.75)] << "%\n";
  // cout << "  90-pencentile congestion H: " << conH[int(conH.size() * 0.90)] << "%\n";
  // cout << "  95-pencentile congestion H: " << conH[int(conH.size() * 0.95)] << "%\n";
  cout << "worstConV: " << setw(6) << fixed << worstConV << "%\n";
  // cout << "  25-pencentile congestion V: " << conV[int(conV.size() * 0.25)] << "%\n";
  // cout << "  50-pencentile congestion V: " << conV[int(conV.size() * 0.50)] << "%\n";
  // cout << "  75-pencentile congestion V: " << conV[int(conV.size() * 0.75)] << "%\n";
  // cout << "  90-pencentile congestion V: " << conV[int(conV.size() * 0.90)] << "%\n";
  // cout << "  95-pencentile congestion V: " << conV[int(conV.size() * 0.95)] << "%\n";

  cout << endl;
}

void FlexGR::reportCong2D() {
  if (verbosity > 0) {
    cout << endl << "start reporting 2D congestion ...\n\n";
  }

  auto &gCellPatterns = design->getTopBlock()->getGCellPatterns();
  auto xgp = &(gCellPatterns.at(0));
  auto ygp = &(gCellPatterns.at(1));

  cout << "              #OverCon  %OverCon" << endl;
  cout << "Direction        GCell     GCell" << endl;
  cout << "--------------------------------" << endl;

  int numGCell = xgp->getCount() * ygp->getCount();
  int numOverConGCellH = 0;
  int numOverConGCellV = 0;
  double worstConH = 0.0;
  double worstConV = 0.0;
  vector<double> conH;
  vector<double> conV;

  for (unsigned xIdx = 0; xIdx < xgp->getCount(); xIdx++) {
    for (unsigned yIdx = 0; yIdx < ygp->getCount(); yIdx++) {
      // H
      // update num overCon GCell
      auto supplyH = cmap2D->getSupply(xIdx, yIdx, 0, frDirEnum::E);
      auto demandH = cmap2D->getDemand(xIdx, yIdx, 0, frDirEnum::E);
      if (demandH > supplyH && cmap2D->hasBlock(xIdx, yIdx, 0, frDirEnum::E) == false) {
        numOverConGCellH++;
      }
      // update worstCon
      if ((demandH * 100.0 / supplyH) > worstConH && cmap2D->hasBlock(xIdx, yIdx, 0, frDirEnum::E) == false) {
        worstConH = demandH * 100.0 / supplyH;
      }
      if (cmap2D->hasBlock(xIdx, yIdx, 0, frDirEnum::E) == false) {
        conH.push_back(demandH * 100.0 / supplyH);
      }
      // V
      // update num overCon GCell
      auto supplyV = cmap2D->getSupply(xIdx, yIdx, 0, frDirEnum::N);
      auto demandV = cmap2D->getDemand(xIdx, yIdx, 0, frDirEnum::N);
      if (demandV > supplyV && cmap2D->hasBlock(xIdx, yIdx, 0, frDirEnum::N) == false) {
        numOverConGCellV++;
      }
      // update worstCon
      if ((demandV * 100.0 / supplyV) > worstConV && cmap2D->hasBlock(xIdx, yIdx, 0, frDirEnum::N) == false) {
        worstConV = demandV * 100.0 / supplyV;
      }
      if (cmap2D->hasBlock(xIdx, yIdx, 0, frDirEnum::N) == false) {
        conV.push_back(demandV * 100.0 / supplyV);
      }
    }
  }

  sort(conH.begin(), conH.end());
  sort(conV.begin(), conV.end());

  cout << "    H        " << setw(8) << numOverConGCellH << "   " << setw(6) << fixed << numOverConGCellH * 100.0 / numGCell << "%\n";
  cout << "    V        " << setw(8) << numOverConGCellV << "   " << setw(6) << fixed << numOverConGCellV * 100.0 / numGCell << "%\n";
  cout << "worstConH: " << setw(6) << fixed << worstConH << "%\n";
  // cout << "  25-pencentile congestion H: " << conH[int(conH.size() * 0.25)] << "%\n";
  // cout << "  50-pencentile congestion H: " << conH[int(conH.size() * 0.50)] << "%\n";
  // cout << "  75-pencentile congestion H: " << conH[int(conH.size() * 0.75)] << "%\n";
  // cout << "  90-pencentile congestion H: " << conH[int(conH.size() * 0.90)] << "%\n";
  // cout << "  95-pencentile congestion H: " << conH[int(conH.size() * 0.95)] << "%\n";
  cout << "worstConV: " << setw(6) << fixed << worstConV << "%\n";
  // cout << "  25-pencentile congestion V: " << conV[int(conV.size() * 0.25)] << "%\n";
  // cout << "  50-pencentile congestion V: " << conV[int(conV.size() * 0.50)] << "%\n";
  // cout << "  75-pencentile congestion V: " << conV[int(conV.size() * 0.75)] << "%\n";
  // cout << "  90-pencentile congestion V: " << conV[int(conV.size() * 0.90)] << "%\n";
  // cout << "  95-pencentile congestion V: " << conV[int(conV.size() * 0.95)] << "%\n";

  cout << endl;
}

void FlexGR::reportCong3DGolden(FlexGRCMap *baseCMap) {
  FlexGRCMap goldenCMap3D(baseCMap);

  for (auto &net: design->getTopBlock()->getNets()) {
    for (auto &uGRShape: net->getGRShapes()) {
      auto ps = static_cast<grPathSeg*>(uGRShape.get());
      frPoint bp, ep;
      ps->getPoints(bp, ep);
      frLayerNum lNum = ps->getLayerNum();

      frPoint bpIdx, epIdx;
      design->getTopBlock()->getGCellIdx(bp, bpIdx);
      design->getTopBlock()->getGCellIdx(ep, epIdx);

      // update golden 3D congestion map
      unsigned zIdx = lNum / 2 - 1;
      if (bpIdx.y() == epIdx.y()) {
        for (int xIdx = bpIdx.x(); xIdx < epIdx.x(); xIdx++) {
          goldenCMap3D.addRawDemand(xIdx, bpIdx.y(), zIdx, frDirEnum::E);
          goldenCMap3D.addRawDemand(xIdx + 1, bpIdx.y(), zIdx, frDirEnum::E);
        }
      } else {
        for (int yIdx = bpIdx.y(); yIdx < epIdx.y(); yIdx++) {
          goldenCMap3D.addRawDemand(bpIdx.x(), yIdx, zIdx, frDirEnum::N);
          goldenCMap3D.addRawDemand(bpIdx.x(), yIdx + 1, zIdx, frDirEnum::N);
        }
      }
    }
  }

  cout << "start reporting golden 3D congestion...";
  reportCong3D(&goldenCMap3D);

}

void FlexGR::reportCong3D(FlexGRCMap *cmap) {
  bool enableOutput = false;

  if (verbosity > 0) {
    cout << endl << "start reporting 3D congestion ...\n\n";
  }

  auto &gCellPatterns = design->getTopBlock()->getGCellPatterns();
  auto xgp = &(gCellPatterns.at(0));
  auto ygp = &(gCellPatterns.at(1));

  int numGCell = xgp->getCount() * ygp->getCount();
  int numOverConGCell = 0;

  unsigned cmapLayerIdx = 0;
  for (auto &[layerNum, dir]: cmap->getZMap()) {
    vector<double> con;
    numOverConGCell = 0;

    auto layer = design->getTech()->getLayer(layerNum);
    string layerName(layer->getName());
    cout << "---------- " << layerName << " ----------" << endl;
    // get congestion information
    for (unsigned xIdx = 0; xIdx < xgp->getCount(); xIdx++) {
      for (unsigned yIdx = 0; yIdx < ygp->getCount(); yIdx++) {
        if (layer->getDir() == frPrefRoutingDirEnum::frcHorzPrefRoutingDir) {
          auto supply = cmap->getRawSupply(xIdx, yIdx, cmapLayerIdx, frDirEnum::E);
          auto demand = cmap->getRawDemand(xIdx, yIdx, cmapLayerIdx, frDirEnum::E);
          if (demand > supply && cmap->hasBlock(xIdx, yIdx, cmapLayerIdx, frDirEnum::E) == false) {
            numOverConGCell++;
            if (enableOutput) {
              frBox gcellBox;
              design->getTopBlock()->getGCellBox(frPoint(xIdx, yIdx), gcellBox);
              double dbu = getDesign()->getTopBlock()->getDBUPerUU();
              cout << "  Warning: overCon GCell (" << gcellBox.left() / dbu << ", " << gcellBox.bottom() / dbu
                   << ") - (" << gcellBox.right() / dbu << ", " << gcellBox.top() / dbu
                   << "), rawDemand / rawSupply = " << demand << "/" << supply << "\n";
            }
          }
          if (cmap->hasBlock(xIdx, yIdx, cmapLayerIdx, frDirEnum::E) == false) {
            con.push_back(demand * 100.0 / supply);
          }
        } else {
          auto supply = cmap->getRawSupply(xIdx, yIdx, cmapLayerIdx, frDirEnum::N);
          auto demand = cmap->getRawDemand(xIdx, yIdx, cmapLayerIdx, frDirEnum::N);
          if (demand > supply && cmap->hasBlock(xIdx, yIdx, cmapLayerIdx, frDirEnum::N) == false) {
            numOverConGCell++;
            if (enableOutput) {
              frBox gcellBox;
              design->getTopBlock()->getGCellBox(frPoint(xIdx, yIdx), gcellBox);
              double dbu = getDesign()->getTopBlock()->getDBUPerUU();
              cout << "  Warning: overCon GCell (" << gcellBox.left() / dbu << ", " << gcellBox.bottom() / dbu
                   << ") - (" << gcellBox.right() / dbu << ", " << gcellBox.top() / dbu
                   << "), rawDemand / rawSupply = " << demand << "/" << supply << "\n";
            }
          }
          if (cmap->hasBlock(xIdx, yIdx, cmapLayerIdx, frDirEnum::N) == false) {
            con.push_back(demand * 100.0 / supply);
          }
        }
      }
    }

    sort(con.begin(), con.end());

    cout << "numOverConGCell: " << numOverConGCell << ", %OverConGCell: " << setw(6) << fixed << numOverConGCell * 100.0 / numGCell << "%\n";

    // cout << "  25-pencentile congestion: " << con[int(con.size() * 0.25)] << "%\n";
    // cout << "  50-pencentile congestion: " << con[int(con.size() * 0.50)] << "%\n";
    // cout << "  75-pencentile congestion: " << con[int(con.size() * 0.75)] << "%\n";
    // cout << "  90-pencentile congestion: " << con[int(con.size() * 0.90)] << "%\n";
    // cout << "  95-pencentile congestion: " << con[int(con.size() * 0.95)] << "%\n";

    cmapLayerIdx++;
  }

  cout << endl;
}

void FlexGR::reportCong3D() {
  bool enableOutput = false;

  if (verbosity > 0) {
    cout << endl << "start reporting 3D congestion ...\n\n";
  }

  auto &gCellPatterns = design->getTopBlock()->getGCellPatterns();
  auto xgp = &(gCellPatterns.at(0));
  auto ygp = &(gCellPatterns.at(1));

  int numGCell = xgp->getCount() * ygp->getCount();
  int numOverConGCell = 0;

  unsigned cmapLayerIdx = 0;
  for (auto &[layerNum, dir]: cmap->getZMap()) {
    vector<double> con;
    numOverConGCell = 0;

    auto layer = design->getTech()->getLayer(layerNum);
    string layerName(layer->getName());
    cout << "---------- " << layerName << " ----------" << endl;
    // get congestion information
    for (unsigned xIdx = 0; xIdx < xgp->getCount(); xIdx++) {
      for (unsigned yIdx = 0; yIdx < ygp->getCount(); yIdx++) {
        if (layer->getDir() == frPrefRoutingDirEnum::frcHorzPrefRoutingDir) {
          auto supply = cmap->getRawSupply(xIdx, yIdx, cmapLayerIdx, frDirEnum::E);
          auto demand = cmap->getRawDemand(xIdx, yIdx, cmapLayerIdx, frDirEnum::E);
          if (demand > supply && cmap->hasBlock(xIdx, yIdx, cmapLayerIdx, frDirEnum::E) == false) {
            numOverConGCell++;
            if (enableOutput) {
              frBox gcellBox;
              design->getTopBlock()->getGCellBox(frPoint(xIdx, yIdx), gcellBox);
              double dbu = getDesign()->getTopBlock()->getDBUPerUU();
              cout << "  Warning: overCon GCell (" << gcellBox.left() / dbu << ", " << gcellBox.bottom() / dbu
                   << ") - (" << gcellBox.right() / dbu << ", " << gcellBox.top() / dbu
                   << "), rawDemand / rawSupply = " << demand << "/" << supply << "\n";
            }
          }
          if (cmap->hasBlock(xIdx, yIdx, cmapLayerIdx, frDirEnum::E) == false) {
            con.push_back(demand * 100.0 / supply);
          }
        } else {
          auto supply = cmap->getRawSupply(xIdx, yIdx, cmapLayerIdx, frDirEnum::N);
          auto demand = cmap->getRawDemand(xIdx, yIdx, cmapLayerIdx, frDirEnum::N);
          if (demand > supply && cmap->hasBlock(xIdx, yIdx, cmapLayerIdx, frDirEnum::N) == false) {
            numOverConGCell++;
            if (enableOutput) {
              frBox gcellBox;
              design->getTopBlock()->getGCellBox(frPoint(xIdx, yIdx), gcellBox);
              double dbu = getDesign()->getTopBlock()->getDBUPerUU();
              cout << "  Warning: overCon GCell (" << gcellBox.left() / dbu << ", " << gcellBox.bottom() / dbu
                   << ") - (" << gcellBox.right() / dbu << ", " << gcellBox.top() / dbu
                   << "), rawDemand / rawSupply = " << demand << "/" << supply << "\n";
            }
          }
          if (cmap->hasBlock(xIdx, yIdx, cmapLayerIdx, frDirEnum::N) == false) {
            con.push_back(demand * 100.0 / supply);
          }
        }
      }
    }

    sort(con.begin(), con.end());

    cout << "numOverConGCell: " << numOverConGCell << ", %OverConGCell: " << setw(6) << fixed << numOverConGCell * 100.0 / numGCell << "%\n";

    // cout << "  25-pencentile congestion: " << con[int(con.size() * 0.25)] << "%\n";
    // cout << "  50-pencentile congestion: " << con[int(con.size() * 0.50)] << "%\n";
    // cout << "  75-pencentile congestion: " << con[int(con.size() * 0.75)] << "%\n";
    // cout << "  90-pencentile congestion: " << con[int(con.size() * 0.90)] << "%\n";
    // cout << "  95-pencentile congestion: " << con[int(con.size() * 0.95)] << "%\n";

    cmapLayerIdx++;
  }

  cout << endl;
}

// resource analysis

void FlexGR::initGR_updateCongestion() {
  for (auto &net: design->getTopBlock()->getNets()) {
    initGR_updateCongestion_net(net.get());
  }
}

void FlexGR::initGR_updateCongestion_net(frNet *net) {
  for (auto &node: net->getNodes()) {
    if (node->getParent() == nullptr) {
      continue;
    }
    // only create shape and update congestion if haven't done before
    if (node->getConnFig()) {
      continue;
    }

    if (node->getType() != frNodeTypeEnum::frcSteiner || node->getParent()->getType() != frNodeTypeEnum::frcSteiner) {
      continue;
    }
    frPoint loc, parentLoc;
    node->getLoc(loc);
    node->getParent()->getLoc(parentLoc);
    if (loc.x() != parentLoc.x() && loc.y() != parentLoc.y()) {
      continue;
    }

    // generate shape and update 2D congestion map
    frPoint bp, ep;
    if (loc < parentLoc) {
      bp = loc;
      ep = parentLoc;
    } else {
      bp = parentLoc;
      ep = loc;
    }

    // auto uPathSeg = make_unique<grPathSeg>();
    // uPathSeg->setChild(node.get());
    // uPathSeg->setParent(node->getParent());
    // uPathSeg->addToNet(net);
    // uPathSeg->setPoints(bp, ep);
    // // 2D shapes are all on layerNum == 2 to be consistent with zIdx = layerNum / 2 - 1
    // uPathSeg->setLayerNum(2);

    frPoint bpIdx, epIdx;
    design->getTopBlock()->getGCellIdx(bp, bpIdx);
    design->getTopBlock()->getGCellIdx(ep, epIdx);

    // update 3D congestion map
    unsigned zIdx = 0;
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
  }
}

void FlexGR::initGR_updateCongestion2D_net(frNet *net) {
  for (auto &node: net->getNodes()) {
    if (node->getParent() == nullptr) {
      continue;
    }
    // // only create shape and update congestion if haven't done before
    // if (node->getConnFig()) {
    //   continue;
    // }

    if (node->getType() != frNodeTypeEnum::frcSteiner || node->getParent()->getType() != frNodeTypeEnum::frcSteiner) {
      continue;
    }
    frPoint loc, parentLoc;
    node->getLoc(loc);
    node->getParent()->getLoc(parentLoc);
    if (loc.x() != parentLoc.x() && loc.y() != parentLoc.y()) {
      continue;
    }

    // generate shape and update 2D congestion map
    frPoint bp, ep;
    if (loc < parentLoc) {
      bp = loc;
      ep = parentLoc;
    } else {
      bp = parentLoc;
      ep = loc;
    }

    // auto uPathSeg = make_unique<grPathSeg>();
    // uPathSeg->setChild(node.get());
    // uPathSeg->setParent(node->getParent());
    // uPathSeg->addToNet(net);
    // uPathSeg->setPoints(bp, ep);
    // // 2D shapes are all on layerNum == 2 to be consistent with zIdx = layerNum / 2 - 1
    // uPathSeg->setLayerNum(2);

    frPoint bpIdx, epIdx;
    design->getTopBlock()->getGCellIdx(bp, bpIdx);
    design->getTopBlock()->getGCellIdx(ep, epIdx);

    // update 2D congestion map
    unsigned zIdx = 0;
    if (bpIdx.y() == epIdx.y()) {
      for (int xIdx = bpIdx.x(); xIdx < epIdx.x(); xIdx++) {
        cmap2D->addRawDemand(xIdx, bpIdx.y(), zIdx, frDirEnum::E);
        cmap2D->addRawDemand(xIdx + 1, bpIdx.y(), zIdx, frDirEnum::E);
      }
    } else {
      for (int yIdx = bpIdx.y(); yIdx < epIdx.y(); yIdx++) {
        cmap2D->addRawDemand(bpIdx.x(), yIdx, zIdx, frDirEnum::N);
        cmap2D->addRawDemand(bpIdx.x(), yIdx + 1, zIdx, frDirEnum::N);
      }
    }
  }
}
