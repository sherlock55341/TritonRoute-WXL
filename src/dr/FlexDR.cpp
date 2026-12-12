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

#include <chrono>
#include <fstream>
#include <boost/io/ios_state.hpp>
#include "dr/FlexDR.h"
#include "io/io.h"
#include "db/infra/frTime.h"
#include <omp.h>

using namespace std;
using namespace fr;

int FlexDRWorker::main() {
  using namespace std::chrono;
  high_resolution_clock::time_point t0 = high_resolution_clock::now();
  if (getDR()->getConfig().settings.verbose > 1) {
    frBox scaledBox;
    stringstream ss;
    ss <<endl <<"start DR worker (BOX) "
                <<"( " <<routeBox.left()   * 1.0 / getTech()->getDBUPerUU() <<" "
                <<routeBox.bottom() * 1.0 / getTech()->getDBUPerUU() <<" ) ( "
                <<routeBox.right()  * 1.0 / getTech()->getDBUPerUU() <<" "
                <<routeBox.top()    * 1.0 / getTech()->getDBUPerUU() <<" )" <<endl;
    cout <<ss.str() <<flush;
  }
  //return 0;

  init();
  //FlexMazeRoute mazeInst(getDesign(), routeBox, extBox);
  //mazeInst.setInitDR(isInitDR());
  //mazeInst.init();
  high_resolution_clock::time_point t1 = high_resolution_clock::now();
  //mazeInst.route();
  // if (getFixMode() != 9) {
    route();
  // } else {
    // route_queue();
  // }
  high_resolution_clock::time_point t2 = high_resolution_clock::now();
  end();
  //mazeInst.end();
  high_resolution_clock::time_point t3 = high_resolution_clock::now();

  duration<double> time_span0 = duration_cast<duration<double>>(t1 - t0);
  //time_span_init  += time_span0;
  duration<double> time_span1 = duration_cast<duration<double>>(t2 - t1);
  //time_span_route += time_span1;
  duration<double> time_span2 = duration_cast<duration<double>>(t3 - t2);
  //time_span_end   += time_span2;

  if (getDR()->getConfig().settings.verbose > 1) {
    stringstream ss;
    ss   <<"time (INIT/ROUTE/POST) " <<time_span0.count() <<" "
                                     <<time_span1.count() <<" "
                                     <<time_span2.count() <<" "
                                     <<endl;
    cout <<ss.str() <<flush;
  }
  return 0;
}

int FlexDRWorker::main_mt() {
  return runBatch(FlexGridGraph::AStarStorage::allocate);
}

int FlexDRWorker::runBatch(FlexGridGraph::AStarStorage storage) {
  using namespace std::chrono;
  high_resolution_clock::time_point t0 = high_resolution_clock::now();
  if (getDR()->getConfig().settings.verbose > 1) {
    frBox scaledBox;
    stringstream ss;
    ss <<endl <<"start DR worker (BOX) "
                <<"( " <<routeBox.left()   * 1.0 / getTech()->getDBUPerUU() <<" "
                <<routeBox.bottom() * 1.0 / getTech()->getDBUPerUU() <<" ) ( "
                <<routeBox.right()  * 1.0 / getTech()->getDBUPerUU() <<" "
                <<routeBox.top()    * 1.0 / getTech()->getDBUPerUU() <<" )" <<endl;
    cout <<ss.str() <<flush;
  }
  //return 0;

  prepareWorker(storage);
  //FlexMazeRoute mazeInst(getDesign(), routeBox, extBox);
  //mazeInst.setInitDR(isInitDR());
  //mazeInst.init();
  high_resolution_clock::time_point t1 = high_resolution_clock::now();
  //mazeInst.route();
  if (getFixMode() != 9) {
    route();
  } else {
   route_queue();
  }
  high_resolution_clock::time_point t2 = high_resolution_clock::now();
  cleanup();
  // end();
  //mazeInst.end();
  high_resolution_clock::time_point t3 = high_resolution_clock::now();

  duration<double> time_span0 = duration_cast<duration<double>>(t1 - t0);
  //time_span_init  += time_span0;
  duration<double> time_span1 = duration_cast<duration<double>>(t2 - t1);
  //time_span_route += time_span1;
  duration<double> time_span2 = duration_cast<duration<double>>(t3 - t2);
  //time_span_end   += time_span2;

  if (getDR()->getConfig().settings.verbose > 1) {
    stringstream ss;
    ss   <<"time (INIT/ROUTE/POST) " <<time_span0.count() <<" "
                                     <<time_span1.count() <<" "
                                     <<time_span2.count() <<" "
                                     <<endl;
    cout <<ss.str() <<flush;
  }
  return 0;
}

void FlexDR::initFromTA() {
  bool enableOutput = false;
  // initialize lists
  int cnt = 0;
  for (auto &net: getDesign()->getTopBlock()->getNets()) {
    for (auto &guide: net->getGuides()) {
      for (auto &connFig: guide->getRoutes()) {
        if (connFig->typeId() == frcPathSeg) {
          unique_ptr<frShape> ps = make_unique<frPathSeg>(*(static_cast<frPathSeg*>(connFig.get())));
          frPoint bp, ep;
          static_cast<frPathSeg*>(ps.get())->getPoints(bp, ep);
          if (ep.x() - bp.x() + ep.y() - bp.y() == 1) {
            ; // skip TA dummy segment
          } else {
            net->addShape(ps);
          }
        } else {
          cout <<"Error: initFromTA unsupported shape" <<endl;
        }
      }
    }
    //net->clearGuides(); // should not clear guide because of initGCellBoundary
    cnt++;
    //if (cnt < 100000) {
    //  if (cnt % 10000 == 0) {
    //    cout <<"  initFromTA complete " <<cnt <<" nets" <<endl;
    //  }
    //} else {
    //  if (cnt % 100000 == 0) {
    //    cout <<"  initFromTA complete " <<cnt <<" nets" <<endl;
    //  }
    //}
  }
  //getRegionQuery()->clearGuides(); // should not clear guide because of initGCellBoundary

  if (enableOutput) {
    for (auto &net: getDesign()->getTopBlock()->getNets()) {
      cout <<"net " <<net->getName() <<" has " <<net->getShapes().size() <<" shape" <<endl;
    }
  }
}

void FlexDR::initGCell2BoundaryPin() {
  bool enableOutput = false;
  // initiailize size
  frBox dieBox;
  getDesign()->getTopBlock()->getBoundaryBBox(dieBox);
  auto gCellPatterns = getDesign()->getTopBlock()->getGCellPatterns();
  auto &xgp = gCellPatterns.at(0);
  auto &ygp = gCellPatterns.at(1);
  //frCoord GCELLGRIDX   = xgp.getSpacing();
  //frCoord GCELLGRIDY   = ygp.getSpacing();
  //frCoord GCELLOFFSETX = xgp.getStartCoord();
  //frCoord GCELLOFFSETY = ygp.getStartCoord();
  //frCoord GCELLCNTX    = xgp.getCount();
  //frCoord GCELLCNTY    = ygp.getCount();
  auto tmpVec = vector<map<frNet*, set<pair<frPoint, frLayerNum> >, frBlockObjectComp> >((int)ygp.getCount());
  gcell2BoundaryPin = vector<vector<map<frNet*, set<pair<frPoint, frLayerNum> >, frBlockObjectComp> > >((int)xgp.getCount(), tmpVec);
  for (auto &net: getDesign()->getTopBlock()->getNets()) {
    auto netPtr = net.get();
    for (auto &guide: net->getGuides()) {
      for (auto &connFig: guide->getRoutes()) {
        if (connFig->typeId() == frcPathSeg) {
          auto ps = static_cast<frPathSeg*>(connFig.get());
          frLayerNum layerNum;
          frPoint bp, ep;
          ps->getPoints(bp, ep);
          layerNum = ps->getLayerNum();
          // skip TA dummy segment
          if (ep.x() - bp.x() + ep.y() - bp.y() == 1 || ep.x() - bp.x() + ep.y() - bp.y() == 0) {
            continue;
          }
          frPoint idx1, idx2;
          getDesign()->getTopBlock()->getGCellIdx(bp, idx1);
          getDesign()->getTopBlock()->getGCellIdx(ep, idx2);
          //frBox gcellBox1, gcellBox2;
          //getDesign()->getTopBlock()->getGCellBox(idx1, gcellBox1);
          //getDesign()->getTopBlock()->getGCellBox(idx2, gcellBox2);
          // update gcell2BoundaryPin
          // horizontal
          if (bp.y() == ep.y()) {
            //int x1 = (bp.x() - xgp.getStartCoord()) / xgp.getSpacing();
            //int x2 = (ep.x() - xgp.getStartCoord()) / xgp.getSpacing();
            //int y  = (bp.y() - ygp.getStartCoord()) / ygp.getSpacing();
            int x1 = idx1.x();
            int x2 = idx2.x();
            int y  = idx1.y();
            //if (x1 < 0 || x2 < 0 || y < 0) {
            //  cout <<"Warning: initGCell2BoundaryPin < 0";
            //  exit(1);
            //}
            //if (x1 >= (int)GCELLCNTX) {
            //  x1 = (int)GCELLCNTX - 1;
            //}
            //if (x2 >= (int)GCELLCNTX) {
            //  x2 = (int)GCELLCNTX - 1;
            //}
            //if (y >= (int)GCELLCNTY) {
            //  y = (int)GCELLCNTY - 1;
            //}
            for (auto x = x1; x <= x2; ++x) {
              frBox gcellBox;
              getDesign()->getTopBlock()->getGCellBox(frPoint(x, y), gcellBox);
              //frCoord leftBound  = x * xgp.getSpacing() + xgp.getStartCoord();
              //frCoord rightBound = (x == (int)GCELLCNTX - 1) ? dieBox.right() : (x + 1) * xgp.getSpacing() + xgp.getStartCoord();
              frCoord leftBound  = gcellBox.left();
              frCoord rightBound = gcellBox.right();
              bool hasLeftBound  = true;
              bool hasRightBound = true;
              if (bp.x() < leftBound) {
                hasLeftBound = true;
              } else {
                hasLeftBound = false;
              }
              if (ep.x() >= rightBound) {
                hasRightBound = true;
              } else {
                hasRightBound = false;
              }
              if (hasLeftBound) {
                frPoint boundaryPt(leftBound, bp.y());
                gcell2BoundaryPin[x][y][netPtr].insert(make_pair(boundaryPt, layerNum));
                if (enableOutput) {
                  cout << "init left boundary pin ("
                       << boundaryPt.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << ", "
                       << boundaryPt.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << ") at ("
                       << x <<", " <<y <<") "
                       << getTech()->getLayer(layerNum)->getName() <<" "
                       << string((net == nullptr) ? "null" : net->getName()) <<"\n";
                }
              }
              if (hasRightBound) {
                frPoint boundaryPt(rightBound, ep.y());
                gcell2BoundaryPin[x][y][netPtr].insert(make_pair(boundaryPt, layerNum));
                if (enableOutput) {
                  cout << "init right boundary pin ("
                       << boundaryPt.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << ", "
                       << boundaryPt.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << ") at ("
                       << x <<", " <<y <<") "
                       << getTech()->getLayer(layerNum)->getName() <<" "
                       << string((net == nullptr) ? "null" : net->getName()) <<"\n";
                }
              }
            }
          } else if (bp.x() == ep.x()) {
            //int x  = (bp.x() - xgp.getStartCoord()) / xgp.getSpacing();
            //int y1 = (bp.y() - ygp.getStartCoord()) / ygp.getSpacing();
            //int y2 = (ep.y() - ygp.getStartCoord()) / ygp.getSpacing();
            int x  = idx1.x();
            int y1 = idx1.y();
            int y2 = idx2.y();
            //if (y1 < 0 || y2 < 0 || x < 0) {
            //  cout <<"Warning: initGCell2BoundaryPin < 0";
            //  exit(1);
            //}
            //if (x >= (int)GCELLCNTX) {
            //  x = (int)GCELLCNTX - 1;
            //}
            //if (y1 >= (int)GCELLCNTY) {
            //  y1 = (int)GCELLCNTY - 1;
            //}
            //if (y2 >= (int)GCELLCNTY) {
            //  y2 = (int)GCELLCNTY - 1;
            //}
            for (auto y = y1; y <= y2; ++y) {
              frBox gcellBox;
              getDesign()->getTopBlock()->getGCellBox(frPoint(x, y), gcellBox);
              //frCoord bottomBound = y * ygp.getSpacing() + ygp.getStartCoord();
              //frCoord topBound    = (y == (int)GCELLCNTY - 1) ? dieBox.top() : (y + 1) * ygp.getSpacing() + ygp.getStartCoord();
              frCoord bottomBound = gcellBox.bottom();
              frCoord topBound    = gcellBox.top();
              bool hasBottomBound = true;
              bool hasTopBound    = true;
              if (bp.y() < bottomBound) {
                hasBottomBound = true;
              } else {
                hasBottomBound = false;
              }
              if (ep.y() >= topBound) {
                hasTopBound = true;
              } else {
                hasTopBound = false;
              }
              if (hasBottomBound) {
                frPoint boundaryPt(bp.x(), bottomBound);
                gcell2BoundaryPin[x][y][netPtr].insert(make_pair(boundaryPt, layerNum));
                if (enableOutput) {
                  cout << "init bottom boundary pin ("
                       << boundaryPt.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << ", "
                       << boundaryPt.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << ") at ("
                       << x <<", " <<y <<") "
                       << getTech()->getLayer(layerNum)->getName() <<" "
                       << string((net == nullptr) ? "null" : net->getName()) <<"\n";
                }
              }
              if (hasTopBound) {
                frPoint boundaryPt(ep.x(), topBound);
                gcell2BoundaryPin[x][y][netPtr].insert(make_pair(boundaryPt, layerNum));
                if (enableOutput) {
                  cout << "init top boundary pin ("
                       << boundaryPt.x() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << ", "
                       << boundaryPt.y() * 1.0 / getDesign()->getTopBlock()->getDBUPerUU() << ") at ("
                       << x <<", " <<y <<") "
                       << getTech()->getLayer(layerNum)->getName() <<" "
                       << string((net == nullptr) ? "null" : net->getName()) <<"\n";
                }
              }
            }
          } else {
            cout << "Error: non-orthogonal pathseg in initGCell2BoundryPin\n";
          }
        }
      }
    }
  }
}

void FlexDR::init() {
  frTime t;
  if (config.settings.verbose > 0) {
    cout <<endl <<"start routing data preparation" <<endl;
  }
  //initFromTA(); // this does not help much for conservative boundary patch metal in initDR
  initGCell2BoundaryPin();
  //if (config.settings.verbose > 0) {
  //  cout <<endl <<"init dr objs ..." <<endl;
  //}
  getRegionQuery()->initDRObj(getTech()->getLayers().size()); // first init in postProcess
  //getRegionQuery()->printDRObj();

  init_halfViaEncArea();
  init_via2viaMinLen();
  init_via2viaMinLenNew();
  init_via2turnMinLen();

  if (config.settings.verbose > 0) {
    t.print();
  }
}

void FlexDR::removeGCell2BoundaryPin() {
  gcell2BoundaryPin.clear();
  gcell2BoundaryPin.shrink_to_fit();
}

map<frNet*, set<pair<frPoint, frLayerNum> >, frBlockObjectComp> FlexDR::initDR_mergeBoundaryPin(int startX, int startY, int size, const frBox &routeBox) {
  map<frNet*, set<pair<frPoint, frLayerNum> >, frBlockObjectComp> bp;
  auto gCellPatterns = getDesign()->getTopBlock()->getGCellPatterns();
  auto &xgp = gCellPatterns.at(0);
  auto &ygp = gCellPatterns.at(1);
  for (int i = startX; i < (int)xgp.getCount() && i < startX + size; i++) {
    for (int j = startY; j < (int)ygp.getCount() && j < startY + size; j++) {
      auto &currBp = gcell2BoundaryPin[i][j];
      for (auto &[net, s]: currBp) {
        for (auto &[pt, lNum]: s) {
          if (pt.x() == routeBox.left()   || pt.x() == routeBox.right() ||
              pt.y() == routeBox.bottom() || pt.y() == routeBox.top()) {
            bp[net].insert(make_pair(pt, lNum));
          }
        }
      }
    }
  }
  return bp;
}

void FlexDR::getBatchInfo(int &batchStepX, int &batchStepY) {
  batchStepX = 2;
  batchStepY = 2;
}

void FlexDR::searchRepair(int iter, int size, int offset, int mazeEndIter,
                          frUInt4 workerDRCCost, frUInt4 workerMarkerCost,
                          frUInt4 workerMarkerBloatWidth, frUInt4 workerMarkerBloatDepth,
                          bool enableDRC, int ripupMode, bool followGuide,
                          int fixMode, bool TEST) {
  if (iter > config.settings.endIteration) {
    return;
  }
  if (iter && getDesign()->getTopBlock()->getMarkers().size() == 0) {
    return;
  }

  frTime t;
  //bool TEST = false;
  //bool TEST = true;
  if (config.settings.verbose > 0) {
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
  //getRegionQuery()->initDRObj(getTech()->getLayers().size());
  //getRegionQuery()->printDRObj();
  auto gCellPatterns = getDesign()->getTopBlock()->getGCellPatterns();
  auto &xgp = gCellPatterns.at(0);
  auto &ygp = gCellPatterns.at(1);
  int numQuickMarkers = 0;
  int clipSize = size;
  int cnt = 0;
  int tot = (((int)xgp.getCount() - 1 - offset) / clipSize + 1) * (((int)ygp.getCount() - 1 - offset) / clipSize + 1);
  int prev_perc = 0;
  bool isExceed = false;
  if (TEST) {
    cout <<"search and repair test mode" <<endl <<flush;
    //FlexDRWorker worker(getDesign());
    FlexDRWorker worker(this);
    frBox routeBox;
    //frCoord xl = 148.5 * 2000;
    //frCoord yl = 570 * 2000;
    //frPoint idx;
    //getDesign()->getTopBlock()->getGCellIdx(frPoint(xl, yl), idx);
    //if (config.settings.verbose > 1) {
    //  cout <<"(i,j) = (" <<idx.x() <<", " <<idx.y() <<")" <<endl;
    //}
    //getDesign()->getTopBlock()->getGCellBox(idx, routeBox);
    //routeBox.set(156*2000, 108.3*2000, 177*2000, 128.25*2000);
    // routeBox.set(175*2000, 3.5*2000, 185*2000, 13.5*2000);
    // routeBox.set(0*2000, 0*2000, 200*2000, 200*2000);
    // routeBox.set(420*1000, 816.1*1000, 441*1000, 837.1*1000);
    routeBox.set(441*1000, 816.1*1000, 462*1000, 837.1*1000);
    worker.setRouteBox(routeBox);
    frBox extBox;
    frBox drcBox;
    routeBox.bloat(2000, extBox);
    routeBox.bloat(500, drcBox);
    worker.setRouteBox(routeBox);
    worker.setExtBox(extBox);
    worker.setDrcBox(drcBox);
    worker.setMazeEndIter(mazeEndIter);
    worker.setTest(true);
    //worker.setQuickDRCTest(true);
    //worker.setDRCTest(true);
    worker.setDRIter(iter);
    if (!iter) {
      // set boundary pin (need to manulally calculate for test mode)
      auto bp = initDR_mergeBoundaryPin(147, 273, size, routeBox);
      worker.setDRIter(0, bp);
    }
    worker.setEnableDRC(enableDRC);
    worker.setRipupMode(ripupMode);
    worker.setFollowGuide(followGuide);
    worker.setFixMode(fixMode);
    //worker.setNetOrderingMode(netOrderingMode);
    worker.setCost(workerDRCCost, workerMarkerCost, workerMarkerBloatWidth, workerMarkerBloatDepth);
    worker.routeBatch();
    numQuickMarkers += worker.getNumQuickMarkers();
    cout <<"done"  <<endl <<flush;
  /*} else if (config.settings.threads == 1) {
    //vector<FlexDRWorker> workers;
    int clipSize = size;
    int cnt = 0;
    int tot = (((int)xgp.getCount() - 1 - offset) / clipSize + 1) * (((int)ygp.getCount() - 1 - offset) / clipSize + 1);
    int prev_perc = 0;
    bool isExceed = false;
    //for (int i = offset; i < (int)xgp.getCount(); i += clipSize) {
    //  for (int j = offset; j < (int)ygp.getCount(); j += clipSize) {
    //    cnt++;
    //  }
    //}
    //cout <<"tot/cnt=" <<tot <<"/" <<cnt <<endl;
    //cnt = 0;
    for (int i = offset; i < (int)xgp.getCount(); i += clipSize) {
      for (int j = offset; j < (int)ygp.getCount(); j += clipSize) {
    //for (int i = 312; i < 330; i += 3) {
    //  for (int j = 300; j < 318; j += 3) {
        //FlexDRWorker worker(getDesign());
        FlexDRWorker worker(this);
        frBox routeBox1;
        getDesign()->getTopBlock()->getGCellBox(frPoint(i, j), routeBox1);
        //double dbu = getDesign()->getTopBlock()->getDBUPerUU();
        //std::cout <<"routeBox1 (" <<routeBox1.left() / dbu <<", " <<routeBox1.bottom() / dbu <<") ("
        //                          <<routeBox1.right()/ dbu <<", " <<routeBox1.top()    / dbu <<")" <<std::endl;
        frBox routeBox2;
        getDesign()->getTopBlock()->getGCellBox(frPoint(min((int)xgp.getCount() - 1, i + clipSize-1),
                                                        min((int)ygp.getCount(), j + clipSize-1)), routeBox2);
        frBox routeBox(routeBox1.left(), routeBox1.bottom(), routeBox2.right(), routeBox2.top());
        frBox extBox;
        frBox drcBox;
        routeBox.bloat(2000, extBox);
        routeBox.bloat(500, drcBox);
        worker.setRouteBox(routeBox);
        worker.setExtBox(extBox);
        worker.setDrcBox(drcBox);
        worker.setMazeEndIter(mazeEndIter);
        worker.setDRIter(iter);
        worker.setEnableDRC(enableDRC);
        worker.setRipupMode(ripupMode);
        worker.setFollowGuide(followGuide);
        //worker.setNetOrderingMode(netOrderingMode);
        worker.setFixMode(fixMode);
        worker.setCost(workerDRCCost, workerMarkerCost, workerMarkerBloatWidth, workerMarkerBloatDepth);
        //workers.push_back(worker);
        worker.main();
        //if (iter == 2) {
        //  double dbu = getDesign()->getTopBlock()->getDBUPerUU();
        //  if (routeBox.left()    == 63     * dbu &&
        //      routeBox.right()   == 84     * dbu &&
        //      routeBox.bottom()  == 139.65 * dbu &&
        //      routeBox.top()     == 159.6  * dbu) {
        //    return;
        //  }
        //}
        numQuickMarkers += worker.getNumQuickMarkers();
        cnt++;
        if (config.settings.verbose > 0) {
          if (cnt * 1.0 / tot >= prev_perc / 100.0 + 0.1) {
            if (prev_perc == 0 && t.isExceed(0)) {
              isExceed = true;
            }
            prev_perc += 10;
            //if (true) {
            if (isExceed) {
              if (enableDRC) {
                cout <<"    completing " <<prev_perc <<"% with " <<getDesign()->getTopBlock()->getNumMarkers() <<" violations" <<endl;
              } else {
                cout <<"    completing " <<prev_perc <<"% with " <<numQuickMarkers <<" quick violations" <<endl;
              }
              cout <<"    " <<t <<endl <<flush;
            }
          }
        }
        //if (cnt > 10000 && ) {
        //  cout <<"    completing " <<cnt <<"/" <<tot <<endl;
        //  cout <<"    " <<t <<endl;
        //  //cout <<"  completing XX% with YY violations" <<endl;
        //  //cout <<"  elapsed time = 00:04:55, memory = ZZZZ.ZZ (MB)" <<endl;
        //}
      }
    }*/
  } else {

    vector<unique_ptr<FlexDRWorker> > uworkers;
    int batchStepX, batchStepY;

    getBatchInfo(batchStepX, batchStepY);
    // batchSizeX = ((int)xgp.getCount() / size + 1) / batchStepX + 1;
    // batchSizeY = ((int)ygp.getCount() / size + 1) / batchStepY + 1;

    vector<vector<vector<unique_ptr<FlexDRWorker> > > > workers(batchStepX * batchStepY);

    int xIdx = 0, yIdx = 0;
    for (int i = offset; i < (int)xgp.getCount(); i += clipSize) {
      for (int j = offset; j < (int)ygp.getCount(); j += clipSize) {
        auto worker = make_unique<FlexDRWorker>(this);
        // auto &worker = *(uworker.get());
        frBox routeBox1;
        getDesign()->getTopBlock()->getGCellBox(frPoint(i, j), routeBox1);
        frBox routeBox2;
        getDesign()->getTopBlock()->getGCellBox(frPoint(min((int)xgp.getCount() - 1, i + clipSize-1),
                                                        min((int)ygp.getCount(), j + clipSize-1)), routeBox2);
        frBox routeBox(routeBox1.left(), routeBox1.bottom(), routeBox2.right(), routeBox2.top());
        frBox extBox;
        frBox drcBox;
        routeBox.bloat(MTSAFEDIST, extBox);
        routeBox.bloat(DRCSAFEDIST, drcBox);
        worker->setRouteBox(routeBox);
        worker->setExtBox(extBox);
        worker->setDrcBox(drcBox);
        worker->setMazeEndIter(mazeEndIter);
        worker->setDRIter(iter);
        if (!iter) {
          // if (routeBox.left() == 441000 && routeBox.bottom() == 816100) {
          //   cout << "@@@ debug: " << i << " " << j << endl;
          // }
          // set boundary pin
          auto bp = initDR_mergeBoundaryPin(i, j, size, routeBox);
          worker->setDRIter(0, bp);
        }
        worker->setEnableDRC(enableDRC);
        worker->setRipupMode(ripupMode);
        worker->setFollowGuide(followGuide);
        //worker->setNetOrderingMode(netOrderingMode);
        worker->setFixMode(fixMode);
        worker->setCost(workerDRCCost, workerMarkerCost, workerMarkerBloatWidth, workerMarkerBloatDepth);

        int batchIdx = (xIdx % batchStepX) * batchStepY + yIdx % batchStepY;
        if (workers[batchIdx].empty() || (int)workers[batchIdx].back().size() >= BATCHSIZE) {
          workers[batchIdx].push_back(vector<unique_ptr<FlexDRWorker> >());
        }
        workers[batchIdx].back().push_back(std::move(worker));

        yIdx++;
      }
      yIdx = 0;
      xIdx++;
    }

    omp_set_num_threads(config.settings.threads);
    // if (iter >= 2) {
    //   omp_set_num_threads(1);
    // }

    // parallel execution
    for (auto &workerBatch: workers) {
      for (auto &workersInBatch: workerBatch) {
        // multi thread
        #pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < (int)workersInBatch.size(); i++) {
          workersInBatch[i]->routeBatch();
          #pragma omp critical
          {
            cnt++;
            if (config.settings.verbose > 0) {
              if (cnt * 1.0 / tot >= prev_perc / 100.0 + 0.1 && prev_perc < 90) {
                if (prev_perc == 0 && t.isExceed(0)) {
                  isExceed = true;
                }
                prev_perc += 10;
                //if (true) {
                if (isExceed) {
                  if (enableDRC) {
                    cout <<"    completing " <<prev_perc <<"% with " <<getDesign()->getTopBlock()->getNumMarkers() <<" violations" <<endl;
                  } else {
                    cout <<"    completing " <<prev_perc <<"% with " <<numQuickMarkers <<" quick violations" <<endl;
                  }
                  cout <<"    " <<t <<endl <<flush;
                }
              }
            }
          }
        }
        // single thread
        for (int i = 0; i < (int)workersInBatch.size(); i++) {
          workersInBatch[i]->end();
        }
        workersInBatch.clear();
      }
    }
  }
  //cout <<"  number of violations = " <<numMarkers <<endl;
  if (!iter) {
    removeGCell2BoundaryPin();
  }
  if (config.settings.verbose > 0) {
    if (cnt * 1.0 / tot >= prev_perc / 100.0 + 0.1 && prev_perc >= 90) {
      if (prev_perc == 0 && t.isExceed(0)) {
        isExceed = true;
      }
      prev_perc += 10;
      //if (true) {
      if (isExceed) {
        if (enableDRC) {
          cout <<"    completing " <<prev_perc <<"% with " <<getDesign()->getTopBlock()->getNumMarkers() <<" violations" <<endl;
        } else {
          cout <<"    completing " <<prev_perc <<"% with " <<numQuickMarkers <<" quick violations" <<endl;
        }
        cout <<"    " <<t <<endl <<flush;
      }
    }
  }
  checkConnectivity(iter);
  numViols.push_back(getDesign()->getTopBlock()->getNumMarkers());
  if (config.settings.verbose > 0) {
    if (enableDRC) {
      cout <<"  number of violations = " <<getDesign()->getTopBlock()->getNumMarkers() <<endl;
    } else {
      cout <<"  number of quick violations = " <<numQuickMarkers <<endl;
    }
    //cout <<"    by layer and type :" <<endl;
    //cout <<"           MetSpc EOLSpc Loop CutSpc AdjCut CorSpc Others Totals" <<endl;
    //cout <<"    Metal1      0      0    0      0      0      0      0      0" <<endl;
    //cout <<"    Totals      0      0    0      0      0      0      0      0" <<endl;
    //cout <<"cpu time = 00:00:00, elapsed time = 00:00:00, memory = 0000.00 (MB), peak = 0000.00 (MB)" <<endl;
    t.print();
    cout <<flush;
  }
  end();
}

int FlexDR::main() {
  init();
  frTime t;
  if (config.settings.verbose > 0) {
    cout << endl << endl << "start detail routing ...";
  }

  // Start on three shifted grids so that a tile boundary does not persist.
  int iteration = 0;
  auto guidedPass = [&](int offset, frUInt4 markerCost) {
    searchRepair(iteration++, 7, offset, 3, DRCCOST, markerCost, 0, 0,
                 /*enableDRC=*/true, /*ripupMode=*/2, /*followGuide=*/true,
                 /*fixMode=*/9);
  };
  guidedPass(0, 0);
  guidedPass(-2, DRCCOST);
  guidedPass(-5, DRCCOST);

  // Each partial-ripup sweep visits all seven tile offsets in order.
  auto sweep = [&](int mazeEndIter, frUInt4 drcScale, frUInt4 markerScale) {
    for (int offset = 0; offset > -7; --offset) {
      searchRepair(iteration++, 7, offset, mazeEndIter, DRCCOST * drcScale,
                   MARKERCOST * markerScale, 0, 0, /*enableDRC=*/true,
                   /*ripupMode=*/0, /*followGuide=*/false, /*fixMode=*/9);
    }
  };
  auto fullRipupPass = [&](int tileSize, int offset, frUInt4 markerCost) {
    searchRepair(iteration++, tileSize, offset, 8, DRCCOST, markerCost, 0, 0,
                 /*enableDRC=*/true, /*ripupMode=*/1, /*followGuide=*/false,
                 /*fixMode=*/9);
  };

  sweep(8, 1, 1);
  sweep(8, 2, 1);
  fullRipupPass(7, -3, MARKERCOST);
  sweep(8, 4, 1);
  fullRipupPass(5, -2, MARKERCOST);
  sweep(8, 8, 2);
  fullRipupPass(3, -1, DRCCOST);
  sweep(8, 16, 4);
  fullRipupPass(3, -2, MARKERCOST);
  sweep(16, 16, 4);
  fullRipupPass(3, 0, MARKERCOST);
  sweep(32, 32, 8);
  fullRipupPass(3, -1, MARKERCOST);
  sweep(64, 64, 16);

  if (!config.drcReportFile.empty()) {
    reportDRC();
  }
  if (config.settings.verbose > 0) {
    cout <<endl <<"complete detail routing";
    end();
  }
  if (config.settings.verbose > 0) {
    t.print();
    cout <<endl;
  }
  return 0;
}
