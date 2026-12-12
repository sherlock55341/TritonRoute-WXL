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

void FlexGR::main(const string& guidePath) {
  init();
  // resource analysis
  ra();
  // cmap->print(true);

  FlexGRCMap baseCMap(cmap.get());
  FlexGRCMap baseCMap2D(cmap2D.get());

  // gen topology + pattern route for 2D connectivty
  initGR();
  // populate region query for 2D
  getRegionQuery()->initGRObj(getTech()->getLayers().size());

  getRegionQuery()->printGRObj();

  reportCong2D();

  searchRepairMacro(0, 10, 2, 1 * CONGCOST, 0.5 * HISTCOST, 1.0, true, /*mode*/1);
  // reportCong2D();
  searchRepairMacro(1, 30, 2, 1 * CONGCOST, 1 * HISTCOST, 0.9, true, /*mode*/1);
  // reportCong2D();
  searchRepairMacro(2, 50, 2, 1 * CONGCOST, 1.5 * HISTCOST, 0.9, true, 1);
  // reportCong2D();
  searchRepairMacro(3, 80, 2, 2 * CONGCOST, 2 * HISTCOST, 0.9, true, 1);
  // reportCong2D();

  //  reportCong2D();
  searchRepair(/*iter*/0, /*size*/200, /*offset*/0, /*mazeEndIter*/2, /*workerCongCost*/1 * CONGCOST, /*workerHistCost*/0.5 * HISTCOST, /*congThresh*/0.9, /*is2DRouting*/true, /*mode*/1, /*TEST*/false);
  // reportCong2D();
  searchRepair(/*iter*/1, /*size*/200, /*offset*/-70, /*mazeEndIter*/2, /*workerCongCost*/1 * CONGCOST, /*workerHistCost*/1 * HISTCOST, /*congThresh*/0.9, /*is2DRouting*/true, /*mode*/1,  /*TEST*/false);
  // reportCong2D();
  searchRepair(/*iter*/2, /*size*/200, /*offset*/-150, /*mazeEndIter*/2, /*workerCongCost*/2 * CONGCOST, /*workerHistCost*/2 * HISTCOST, /*congThresh*/0.8, /*is2DRouting*/true, /*mode*/1, /*TEST*/false);
  // reportCong2D();

  reportCong2D();

  layerAssign();

  // populate region query for 3D
  getRegionQuery()->initGRObj(getTech()->getLayers().size());

  // reportCong3D();

  searchRepair(/*iter*/0, /*size*/10, /*offset*/0, /*mazeEndIter*/2, /*workerCongCost*/4 * CONGCOST, /*workerHistCost*/0.25 * HISTCOST, /*congThresh*/1.0, /*is2DRouting*/false, 1, /*TEST*/false);
  reportCong3D();

  writeToGuide();

  writeGuideFile(guidePath);

  // end();
}

void FlexGR::searchRepairMacro(int iter, int size, int mazeEndIter, unsigned workerCongCost,
                               unsigned workerHistCost, double congThresh, bool is2DRouting, int mode) {
  frTime t;

  if (verbosity > 1) {
    cout <<endl <<"start " <<iter;
    string suffix;
    if (iter == 1 || (iter > 20 && iter % 10 == 1)) {
      suffix = "st";
    } else if (iter == 2 || (iter > 20 && iter % 10 == 2)) {
      suffix = "nd";
    } else if (iter == 3 || (iter > 20 && iter % 10 == 3)) {
      suffix = "rd";
    } else {
      suffix = "th";
    }
    cout <<suffix <<" optimization iteration for Macro..." <<endl;
  }

  frBox dieBox;
  getDesign()->getTopBlock()->getBoundaryBBox(dieBox);

  auto gCellPatterns = getDesign()->getTopBlock()->getGCellPatterns();
  auto &xgp = gCellPatterns.at(0);
  auto &ygp = gCellPatterns.at(1);

  vector<unique_ptr<FlexGRWorker> > uworkers;

  vector<frInst*> macros;

  for (auto &inst: getDesign()->getTopBlock()->getInsts()) {
    if (inst->getRefBlock()->getMacroClass() == MacroClassEnum::BLOCK) {
      frBox macroBBox;
      inst->getBBox(macroBBox);
      frPoint macroCenter((macroBBox.left() + macroBBox.right()) / 2, (macroBBox.bottom() + macroBBox.top()) / 2);
      frPoint macroCenterIdx;
      getDesign()->getTopBlock()->getGCellIdx(macroCenter, macroCenterIdx);
      if (cmap2D->hasBlock(macroCenterIdx.x(), macroCenterIdx.y(), 0, frDirEnum::E) &&
          cmap2D->hasBlock(macroCenterIdx.x(), macroCenterIdx.y(), 0, frDirEnum::N)) {
        macros.push_back(inst.get());
      }
    }
  }

  // create separate worker for each macro
  for (auto macro: macros) {
    auto worker = make_unique<FlexGRWorker>(this);
    frBox macroBBox;
    macro->getBBox(macroBBox);
    frPoint gcellIdxLL, gcellIdxUR;
    frPoint macroLL(macroBBox.left(), macroBBox.bottom());
    frPoint macroUR(macroBBox.right(), macroBBox.top());
    getDesign()->getTopBlock()->getGCellIdx(macroLL, gcellIdxLL);
    getDesign()->getTopBlock()->getGCellIdx(macroUR, gcellIdxUR);

    gcellIdxLL.set(max((int)gcellIdxLL.x() - size, 0), max((int)gcellIdxLL.y() - size, 0));
    gcellIdxUR.set(min((int)gcellIdxUR.x() + size, (int)xgp.getCount()), min((int)gcellIdxUR.y() + size, (int)ygp.getCount()));

    frBox routeBox1;
    getDesign()->getTopBlock()->getGCellBox(gcellIdxLL, routeBox1);
    frBox routeBox2;
    getDesign()->getTopBlock()->getGCellBox(gcellIdxUR, routeBox2);
    frBox extBox(routeBox1.left(), routeBox1.bottom(), routeBox2.right(), routeBox2.top());
    frBox routeBox((routeBox1.left() + routeBox1.right()) / 2,
                   (routeBox1.bottom() + routeBox1.top()) / 2,
                   (routeBox2.left() + routeBox2.right()) / 2,
                   (routeBox2.bottom() + routeBox2.top()) / 2);

    worker->setRouteGCellIdxLL(gcellIdxLL);
    worker->setRouteGCellIdxUR(gcellIdxUR);
    worker->setExtBox(extBox);
    worker->setRouteBox(routeBox);
    worker->setMazeEndIter(mazeEndIter);
    worker->setGRIter(iter);
    worker->setCongCost(workerCongCost);
    worker->setHistCost(workerHistCost);
    worker->setCongThresh(congThresh);
    worker->set2D(is2DRouting);
    worker->setRipupMode(mode);

    uworkers.push_back(std::move(worker));
  }

  // omp_set_num_threads(1);
  // currently this is not mt-safe
  for (int i = 0; i < (int)uworkers.size(); i++) {
    uworkers[i]->initBoundary();
    uworkers[i]->main_mt();
    uworkers[i]->end();
  }
  uworkers.clear();
}

void FlexGR::searchRepair(int iter, int size, int offset, int mazeEndIter,
                          unsigned workerCongCost, unsigned workerHistCost,
                          double congThresh, bool is2DRouting, int mode, bool TEST) {
  frTime t;

  if (verbosity > 0) {
    cout <<endl <<"start " <<iter;
    string suffix;
    if (iter == 1 || (iter > 20 && iter % 10 == 1)) {
      suffix = "st";
    } else if (iter == 2 || (iter > 20 && iter % 10 == 2)) {
      suffix = "nd";
    } else if (iter == 3 || (iter > 20 && iter % 10 == 3)) {
      suffix = "rd";
    } else {
      suffix = "th";
    }
    cout <<suffix <<" optimization iteration ..." <<endl;
  }

  frBox dieBox;
  getDesign()->getTopBlock()->getBoundaryBBox(dieBox);

  auto gCellPatterns = getDesign()->getTopBlock()->getGCellPatterns();
  auto &xgp = gCellPatterns.at(0);
  auto &ygp = gCellPatterns.at(1);

  int clipSize = size;
  int cnt = 0;
  int tot = (((int)xgp.getCount() - 1 - offset) / clipSize + 1) * (((int)ygp.getCount() - 1 - offset) / clipSize + 1);

  if (TEST) {
    cout <<"search and repair test mode" <<endl <<flush;

    FlexGRWorker worker(this);
    frBox extBox(1847999, 440999, 1857000, 461999);
    frBox routeBox(1849499, 442499, 1855499, 460499);
    frPoint gcellIdxLL(616, 147);
    frPoint gcellIdxUR(618, 153);

    worker.setRouteGCellIdxLL(gcellIdxLL);
    worker.setRouteGCellIdxUR(gcellIdxUR);
    worker.setExtBox(extBox);
    worker.setRouteBox(routeBox);
    worker.setMazeEndIter(0);
    worker.setGRIter(0);
    worker.setCongCost(workerCongCost);
    worker.setHistCost(workerHistCost);
    worker.setCongThresh(congThresh);
    worker.set2D(is2DRouting);
    worker.setRipupMode(mode);

    worker.initBoundary();
    worker.main_mt();
    worker.end();

  } else {
    vector<unique_ptr<FlexGRWorker> > uworkers;
    int batchStepX, batchStepY;

    getBatchInfo(batchStepX, batchStepY);

    vector<vector<vector<unique_ptr<FlexGRWorker> > > > workers(batchStepX * batchStepY);

    int xIdx = 0;
    int yIdx = 0;
    // sequential init
    for (int i = 0; i < (int)xgp.getCount(); i += size) {
      for (int j = 0; j < (int)ygp.getCount(); j += size) {
        auto worker = make_unique<FlexGRWorker>(this);
        frPoint gcellIdxLL = frPoint(i, j);
        frPoint gcellIdxUR = frPoint(min((int)xgp.getCount() - 1, i + size-1), min((int)ygp.getCount(), j + size-1));

        frBox routeBox1;
        getDesign()->getTopBlock()->getGCellBox(gcellIdxLL, routeBox1);
        frBox routeBox2;
        getDesign()->getTopBlock()->getGCellBox(gcellIdxUR, routeBox2);
        frBox extBox(routeBox1.left(), routeBox1.bottom(), routeBox2.right(), routeBox2.top());
        frBox routeBox((routeBox1.left() + routeBox1.right()) / 2,
                       (routeBox1.bottom() + routeBox1.top()) / 2,
                       (routeBox2.left() + routeBox2.right()) / 2,
                       (routeBox2.bottom() + routeBox2.top()) / 2);

        // worker->setGCellIdx(gcellIdxLL, gcellIdxUR);
        worker->setRouteGCellIdxLL(gcellIdxLL);
        worker->setRouteGCellIdxUR(gcellIdxUR);
        worker->setExtBox(extBox);
        worker->setRouteBox(routeBox);
        worker->setMazeEndIter(mazeEndIter);
        worker->setGRIter(iter);
        worker->setCongCost(workerCongCost);
        worker->setHistCost(workerHistCost);
        worker->setCongThresh(congThresh);
        worker->set2D(is2DRouting);
        worker->setRipupMode(mode);

        int batchIdx = (xIdx % batchStepX) * batchStepY + yIdx % batchStepY;
        if (workers[batchIdx].empty() || (int)workers[batchIdx].back().size() >= BATCHSIZE) {
          workers[batchIdx].push_back(vector<unique_ptr<FlexGRWorker> >());
        }
        workers[batchIdx].back().push_back(std::move(worker));

        yIdx++;
      }
      yIdx = 0;
      xIdx++;
    }

    omp_set_num_threads(min(8, threads));
    // omp_set_num_threads(1);

    // parallel execution
    for (auto &workerBatch: workers) {
      for (auto &workersInBatch: workerBatch) {
        // single thread
        // split cross-worker boundary pathSeg
        for (int i = 0; i < (int)workersInBatch.size(); i++) {
          workersInBatch[i]->initBoundary();
        }
        // multi thread
        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < (int)workersInBatch.size(); i++) {
          workersInBatch[i]->main_mt();
        }
        // single thread
        for (int i = 0; i < (int)workersInBatch.size(); i++) {
          workersInBatch[i]->end();
        }
        workersInBatch.clear();
      }
    }
  }

  t.print();
  cout << endl << flush;

}

void FlexGR::ra() {
  frTime t;
  if (verbosity > 0) {
    cout << endl << "start routing resource analysis ...\n\n";
  }

  auto &gCellPatterns = design->getTopBlock()->getGCellPatterns();
  auto xgp = &(gCellPatterns.at(0));
  auto ygp = &(gCellPatterns.at(1));

  int totNumTrack = 0;
  int totNumBlockedTrack = 0;
  int totNumGCell = 0;
  int totNumBlockedGCell = 0;

  cout << "             Routing   #Avail     #Track     #Total     %Gcell" << endl;
  cout << "Layer      Direction    Track    Blocked      Gcell    Blocked" << endl;
  cout << "--------------------------------------------------------------" << endl;

  unsigned cmapLayerIdx = 0;
  for (auto &[layerNum, dir]: cmap->getZMap()) {
    auto layer = design->getTech()->getLayer(layerNum);
    string layerName(layer->getName());
    layerName.append(16 - layerName.size(), ' ');
    cout << layerName;

    int numTrack = 0;
    int numBlockedTrack = 0;
    int numGCell = xgp->getCount() * ygp->getCount();
    int numBlockedGCell = 0;
    if (dir == frPrefRoutingDirEnum::frcHorzPrefRoutingDir) {
      cout << "H      ";
      for (unsigned yIdx = 0; yIdx < ygp->getCount(); yIdx++) {
        numTrack += cmap->getSupply(0, yIdx, cmapLayerIdx, frDirEnum::E);
        for (unsigned xIdx = 0; xIdx < xgp->getCount(); xIdx++) {
          auto supply = cmap->getSupply(xIdx, yIdx, cmapLayerIdx, frDirEnum::E);
          auto demand = cmap->getDemand(xIdx, yIdx, cmapLayerIdx, frDirEnum::E);
          if (demand >= supply) {
            // if (cmapLayerIdx == 0) {
              // cout << "blocked gcell: xIdx = " << xIdx << ", yIdx = " << yIdx << ", supply = " << supply << ", demand = " << demand << endl;
            // }
            numBlockedGCell++;
          }
        }
      }
    } else if (dir == frPrefRoutingDirEnum::frcVertPrefRoutingDir) {
      cout << "V      ";
      for (unsigned xIdx = 0; xIdx < xgp->getCount(); xIdx++) {
        numTrack += cmap->getSupply(xIdx, 0, cmapLayerIdx, frDirEnum::N);
        for (unsigned yIdx = 0; yIdx < ygp->getCount(); yIdx++) {
          auto supply = cmap->getSupply(xIdx, yIdx, cmapLayerIdx, frDirEnum::N);
          auto demand = cmap->getDemand(xIdx, yIdx, cmapLayerIdx, frDirEnum::N);
          if (demand >= supply) {
            numBlockedGCell++;
          }
        }
      }
    } else {
      cout << "UNKNOWN";
    }

    cout << setw(6) << numTrack << "     ";

    cout << setw(6) << numBlockedTrack << "     ";

    cout << setw(6) << numGCell << "    ";

    cout << setw(6) << fixed << setprecision(2) << numBlockedGCell * 100.0 / numGCell << "%\n";

    // add to total
    totNumTrack += numTrack;
    totNumBlockedTrack += numBlockedTrack;
    totNumGCell += numGCell;
    totNumBlockedGCell += numBlockedGCell;

    cmapLayerIdx++;
  }

  cout << "--------------------------------------------------------------\n";
  cout << "Total                  ";
  cout << setw(6) << totNumTrack << "     ";
  cout << setw(5) << fixed << setprecision(2) << totNumBlockedTrack * 100.0 / totNumTrack << "%    ";
  cout << setw(7) << totNumGCell << "     ";
  cout << setw(5) << fixed << setprecision(2) << totNumBlockedGCell * 100.0 / totNumGCell << "%\n";

  if (verbosity > 0) {
    cout << endl;
    t.print();
  }

  cout << endl << endl;
}

// information to be reported after each iteration
void FlexGR::end() {
}

void FlexGR::initGR() {
  // check rpin and node equivalence
  for (auto &net: design->getTopBlock()->getNets()) {
    // cout << net->getName() << " " << net->getNodes().size() << " " << net->getRPins().size() << "\n";
    if (net->getNodes().size() != net->getRPins().size()) {
      cout << "Error: net " << net->getName() << " initial #node != #rpin\n";
    }
  }

  // generate topology
  initGR_genTopology();

  initGR_patternRoute();

  initGR_initObj();

  // cmap->print2D(true);
  // cmap2D->print2D(true);

  // cmap->print();

  // layerAssign();

  // cmap->print();
}

// update congestion for colinear route (between child and parent)

namespace {
void addGlobalGuide(frNet& net, const frPoint& begin, const frPoint& end,
                    frLayerNum beginLayer, frLayerNum endLayer) {
  auto guide = make_unique<frGuide>();
  guide->setPoints(begin, end);
  guide->setBeginLayerNum(beginLayer);
  guide->setEndLayerNum(endLayer);
  net.addGuide(guide);
}
} // namespace

void FlexGR::writeToGuide() {
  for (const auto& owner : design->getTopBlock()->getNets()) {
    auto* net = owner.get();
    for (const auto& shape : net->getGRShapes()) {
      if (shape->typeId() != grcPathSeg) {
        cout << "Error: unsupported gr type\n";
        continue;
      }
      auto* path = static_cast<grPathSeg*>(shape.get());
      frPoint begin, end;
      path->getPoints(begin, end);
      addGlobalGuide(*net, begin, end, path->getLayerNum(), path->getLayerNum());
    }
    for (const auto& via : net->getGRVias()) {
      frPoint loc;
      via->getOrigin(loc);
      const auto* def = via->getViaDef();
      addGlobalGuide(*net, loc, loc, def->getLayer1Num(), def->getLayer2Num());
    }
    if (!net->getGRShapes().empty() || !net->getGRVias().empty()) {
      continue;
    }

    const auto cells = net2GCellNodes.find(net);
    if (cells == net2GCellNodes.end() || cells->second.empty()) {
      continue;
    }
    if (cells->second.size() > 1) {
      cout << "Error: net " << net->getName() << " spans more than one gcell but not globally routed\n";
      exit(1);
    }

    auto* cell = net->getFirstNonRPinNode();
    const auto& pins = net2GCellNode2RPinNodes[net][cell];
    if (pins.empty()) {
      continue;
    }
    frPoint loc;
    cell->getLoc(loc);
    auto lowest = pins.front()->getLayerNum();
    auto highest = lowest;
    for (auto* pin : pins) {
      lowest = min(lowest, pin->getLayerNum());
      highest = max(highest, pin->getLayerNum());
    }
    // Local nets span at least two routing-layer steps when the stack allows it.
    const auto last = min(max(lowest + 4, highest), design->getTech()->getTopLayerNum());
    for (auto layer = lowest; layer + 2 <= last; layer += 2) {
      addGlobalGuide(*net, loc, loc, layer, layer + 2);
    }
  }
}

void FlexGR::writeGuideFile(const string& guidePath) {
  ofstream outputGuide(guidePath);
  if (!outputGuide) {
    throw std::runtime_error("Cannot write guide " + guidePath);
  }
  for (auto &net: design->getTopBlock()->getNets()) {
    auto netName = net->getName();
    outputGuide << netName << endl;
    outputGuide << "(\n";
    for (auto &guide: net->getGuides()) {
      frPoint bp, ep;
      guide->getPoints(bp, ep);
      frPoint bpIdx, epIdx;
      design->getTopBlock()->getGCellIdx(bp, bpIdx);
      design->getTopBlock()->getGCellIdx(ep, epIdx);
      frBox bbox, ebox;
      design->getTopBlock()->getGCellBox(bpIdx, bbox);
      design->getTopBlock()->getGCellBox(epIdx, ebox);
      frLayerNum bNum = guide->getBeginLayerNum();
      frLayerNum eNum = guide->getEndLayerNum();
      if (bNum != eNum) {
        for (auto lNum = min(bNum, eNum); lNum <= max(bNum, eNum); lNum += 2) {
          auto layerName = design->getTech()->getLayer(lNum)->getName();
          outputGuide << bbox.left()  << " " << bbox.bottom() << " "
                      << bbox.right() << " " << bbox.top()    << " "
                      << layerName << endl;
        }
      } else {
        auto layerName = design->getTech()->getLayer(bNum)->getName();
        outputGuide << bbox.left()  << " " << bbox.bottom() << " "
                    << ebox.right() << " " << ebox.top()    << " "
                    << layerName << endl;
      }
    }
    outputGuide << ")\n";
  }
  outputGuide.close();
  if (!outputGuide) {
    throw std::runtime_error("Failed to write complete guide " + guidePath);
  }
}

void FlexGR::getBatchInfo(int &batchStepX, int &batchStepY) {
  batchStepX = 2;
  batchStepY = 2;
}

// GRWorker related
void FlexGRWorker::main_mt() {
  bool enableOutput = false;

  if (enableOutput) {
    stringstream ss;
    ss <<endl <<"start GR worker (BOX) "
                <<"( " <<extBox.left()   * 1.0 / getTech()->getDBUPerUU() <<" "
                <<extBox.bottom() * 1.0 / getTech()->getDBUPerUU() <<" ) ( "
                <<extBox.right()  * 1.0 / getTech()->getDBUPerUU() <<" "
                <<extBox.top()    * 1.0 / getTech()->getDBUPerUU() <<" )" <<endl;
    cout <<ss.str() <<flush;
  }

  init();
  route();
}
