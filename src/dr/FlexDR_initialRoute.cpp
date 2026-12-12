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

void FlexDR::initDR(int size, bool enableDRC) {
  bool TEST = false;
  // bool TEST = true;
  //cout <<"sizeof listiter   = " <<sizeof(frListIter<frPathSeg>) <<endl;
  //cout <<"sizeof raw ptr    = " <<sizeof(frPathSeg*) <<endl;
  //cout <<"sizeof unique ptr = " <<sizeof(unique_ptr<frPathSeg>) <<endl;
  //cout <<"sizeof shared_ptr = " <<sizeof(shared_ptr<frPathSeg>) <<endl;
  //exit(0);

  //FlexGridGraph gg(getTech(), getDesign());
  ////frBox testBBox(225000, 228100, 228000, 231100); // net1702 in ispd19_test1
  //frBox testBBox(0, 0, 2000, 2000); // net1702 in ispd19_test1
  ////gg.setBBox(testBBox);
  //gg.init(testBBox);
  //gg.print();
  //exit(1);

  frTime t;

  if (config.settings.verbose > 0) {
    cout <<endl <<"start initial detail routing ..." <<endl;
  }
  frBox dieBox;
  getDesign()->getTopBlock()->getBoundaryBBox(dieBox);

  auto gCellPatterns = getDesign()->getTopBlock()->getGCellPatterns();
  auto &xgp = gCellPatterns.at(0);
  auto &ygp = gCellPatterns.at(1);

  int cnt = 0;
  int tot = (((int)xgp.getCount() - 1) / size + 1) * (((int)ygp.getCount() - 1) / size + 1);
  int prev_perc = 0;
  bool isExceed = false;

  int numQuickMarkers = 0;
  if (TEST) {
    //FlexDRWorker worker(getDesign());
    FlexDRWorker worker(this);
    //frBox routeBox;
    //routeBox.set(0*2000, 0*2000, 1*2000, 1*2000);
    //frCoord xl = 21 * 2000;
    //frCoord yl = 42 * 2000;
    frCoord xl = 241.92 * 2000;
    frCoord yl = 241.92 * 2000;
    //frCoord xh = 129 * 2000;
    //frCoord yh = 94.05 * 2000;
    frPoint idx;
    getDesign()->getTopBlock()->getGCellIdx(frPoint(xl, yl), idx);
    if (config.settings.verbose > 1) {
      cout <<"(i,j) = (" <<idx.x() <<", " <<idx.y() <<")" <<endl;
    }
    //getDesign()->getTopBlock()->getGCellBox(idx, routeBox);
    frBox routeBox1;
    getDesign()->getTopBlock()->getGCellBox(frPoint(idx.x(), idx.y()), routeBox1);
    frBox routeBox2;
    getDesign()->getTopBlock()->getGCellBox(frPoint(min((int)xgp.getCount() - 1, idx.x() + size-1),
                                                    min((int)ygp.getCount(), idx.y() + size-1)), routeBox2);
    frBox routeBox(routeBox1.left(), routeBox1.bottom(), routeBox2.right(), routeBox2.top());
    auto bp = initDR_mergeBoundaryPin(idx.x(), idx.y(), size, routeBox);
    //routeBox.set(129*2000, 94.05*2000, 132*2000, 96.9*2000);
    worker.setRouteBox(routeBox);
    frBox extBox;
    routeBox.bloat(2000, extBox);
    frBox drcBox;
    routeBox.bloat(500, drcBox);
    worker.setRouteBox(routeBox);
    worker.setExtBox(extBox);
    worker.setDrcBox(drcBox);
    worker.setFollowGuide(false);
    worker.setCost(DRCCOST, 0, 0, 0);
    //int i = (129   * 2000 - xgp.getStartCoord()) / xgp.getSpacing();
    //int j = (94.05 * 2000 - ygp.getStartCoord()) / ygp.getSpacing();
    //worker.setDRIter(0, gcell2BoundaryPin[idx.x()][idx.y()]);
    worker.setDRIter(0, bp);
    worker.setEnableDRC(enableDRC);
    //worker.setTest(true);
    worker.main();
    cout <<"done"  <<endl <<flush;
    /*
    {
    //FlexDRWorker worker(getDesign());
    FlexDRWorker worker(this);
    //frBox routeBox;
    //routeBox.set(0*2000, 0*2000, 1*2000, 1*2000);
    frCoord xl = 84 * 2000;
    frCoord yl = 0 * 2000;
    //frCoord xh = 129 * 2000;
    //frCoord yh = 94.05 * 2000;
    frPoint idx;
    getDesign()->getTopBlock()->getGCellIdx(frPoint(xl, yl), idx);
    if (config.settings.verbose > 1) {
      cout <<"(i,j) = (" <<idx.x() <<", " <<idx.y() <<")" <<endl;
    }
    //getDesign()->getTopBlock()->getGCellBox(idx, routeBox);
    frBox routeBox1;
    getDesign()->getTopBlock()->getGCellBox(frPoint(idx.x(), idx.y()), routeBox1);
    frBox routeBox2;
    getDesign()->getTopBlock()->getGCellBox(frPoint(min((int)xgp.getCount() - 1, idx.x() + size-1),
                                                    min((int)ygp.getCount(), idx.y() + size-1)), routeBox2);
    frBox routeBox(routeBox1.left(), routeBox1.bottom(), routeBox2.right(), routeBox2.top());
    auto bp = initDR_mergeBoundaryPin(idx.x(), idx.y(), size, routeBox);
    //routeBox.set(129*2000, 94.05*2000, 132*2000, 96.9*2000);
    worker.setRouteBox(routeBox);
    frBox extBox;
    routeBox.bloat(1000, extBox);
    frBox drcBox;
    routeBox.bloat(500, drcBox);
    worker.setRouteBox(routeBox);
    worker.setExtBox(extBox);
    worker.setDrcBox(drcBox);
    worker.setFollowGuide(false);
    worker.setCost(DRCCOST, 0, 0, 0);
    //int i = (129   * 2000 - xgp.getStartCoord()) / xgp.getSpacing();
    //int j = (94.05 * 2000 - ygp.getStartCoord()) / ygp.getSpacing();
    //worker.setDRIter(0, gcell2BoundaryPin[idx.x()][idx.y()]);
    worker.setDRIter(0, bp);
    worker.setEnableDRC(enableDRC);
    //worker.setTest(true);
    worker.main();
    cout <<"done"  <<endl <<flush;
    }
    */
  /*} else if (config.settings.threads == 1) {
    //vector<FlexDRWorker> workers;
    int cnt = 0;
    //int tot = (int)xgp.getCount() * (int)ygp.getCount();
    int tot = (((int)xgp.getCount() - 1) / size + 1) * (((int)ygp.getCount() - 1) / size + 1);
    int prev_perc = 0;
    bool isExceed = false;
    for (int i = 0; i < (int)xgp.getCount(); i += size) {
      for (int j = 0; j < (int)ygp.getCount(); j += size) {
    //for (int i = 310; i < 330; i++) {
    //  for (int j = 300; j < 320; j++) {
        //FlexDRWorker worker(getDesign());
        FlexDRWorker worker(this);
        frBox routeBox1;
        getDesign()->getTopBlock()->getGCellBox(frPoint(i, j), routeBox1);
        frBox routeBox2;
        getDesign()->getTopBlock()->getGCellBox(frPoint(min((int)xgp.getCount() - 1, i + size-1),
                                                        min((int)ygp.getCount(), j + size-1)), routeBox2);
        //frBox routeBox;
        frBox routeBox(routeBox1.left(), routeBox1.bottom(), routeBox2.right(), routeBox2.top());
        //getDesign()->getTopBlock()->getGCellBox(frPoint(i, j), routeBox);
        //if (!(routeBox.left()   >= 504 * 2000  && routeBox.right() <= 525*2000 &&
        //    routeBox.bottom() >= 538.65*2000 && routeBox.top()   <= 558.6*2000)) {
        //  continue;
        //}
        frBox extBox;
        routeBox.bloat(2000, extBox);
        frBox drcBox;
        routeBox.bloat(500, drcBox);
        worker.setRouteBox(routeBox);
        worker.setExtBox(extBox);
        worker.setDrcBox(drcBox);
        //workers.push_back(worker);
        //worker.setDRIter(0, &gcell2BoundaryPin[i][j]);
        auto bp = initDR_mergeBoundaryPin(i, j, size, routeBox);
        worker.setDRIter(0, bp);
        // set boundary pin
        worker.setEnableDRC(enableDRC);
        worker.setFollowGuide(false);
        //worker.setFollowGuide(true);
        worker.setCost(DRCCOST, 0, 0, 0);
        worker.main();
        numQuickMarkers += worker.getNumQuickMarkers();
        //cout <<"i/j = " <<i <<", " <<j <<endl;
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
        //if (cnt % 10000 == 0) {
        //  cout <<"    complete " <<cnt <<"/" <<tot <<endl;
        //  cout <<"    " <<t <<endl;
        //  //cout <<"  completing XX% with YY violations" <<endl;
        //  //cout <<"  elapsed time = 00:04:55, memory = ZZZZ.ZZ (MB)" <<endl;
        //}
      }
    }
    checkConnectivity();*/
  } else {
    vector<unique_ptr<FlexDRWorker> > uworkers;
    int batchStepX, batchStepY;

    getBatchInfo(batchStepX, batchStepY);
    // batchSizeX = ((int)xgp.getCount() / size + 1) / batchStepX + 1;
    // batchSizeY = ((int)ygp.getCount() / size + 1) / batchStepY + 1;

    // vector<vector<FlexDRWorker*> > workers(batchStepX * batchStepY, vector<FlexDRWorker*>(batchSizeX * batchSizeY, nullptr));

    vector<vector<vector<unique_ptr<FlexDRWorker> > > > workers(batchStepX * batchStepY);

    int xIdx = 0, yIdx = 0;
    // sequential init
    for (int i = 0; i < (int)xgp.getCount(); i += size) {
      for (int j = 0; j < (int)ygp.getCount(); j += size) {
        auto worker = make_unique<FlexDRWorker>(this);
        frBox routeBox1;
        getDesign()->getTopBlock()->getGCellBox(frPoint(i, j), routeBox1);
        frBox routeBox2;
        getDesign()->getTopBlock()->getGCellBox(frPoint(min((int)xgp.getCount() - 1, i + size-1),
                                                        min((int)ygp.getCount(), j + size-1)), routeBox2);
        //frBox routeBox;
        frBox routeBox(routeBox1.left(), routeBox1.bottom(), routeBox2.right(), routeBox2.top());
        frBox extBox;
        routeBox.bloat(MTSAFEDIST, extBox);
        frBox drcBox;
        routeBox.bloat(DRCSAFEDIST, drcBox);
        worker->setRouteBox(routeBox);
        worker->setExtBox(extBox);
        worker->setDrcBox(drcBox);

        auto bp = initDR_mergeBoundaryPin(i, j, size, routeBox);
        worker->setDRIter(0, bp);
        // set boundary pin
        worker->setEnableDRC(enableDRC);
        worker->setFollowGuide(false);
        //worker->setFollowGuide(true);
        worker->setCost(DRCCOST, 0, 0, 0);
        // int workerIdx = xIdx * batchSizeY + yIdx;
        int batchIdx = (xIdx % batchStepX) * batchStepY + yIdx % batchStepY;
        // workers[batchIdx][workerIdx] = worker;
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
    checkConnectivity();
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

  //cout <<"  number of violations = " <<numMarkers <<endl;
  removeGCell2BoundaryPin();
  numViols.push_back(getDesign()->getTopBlock()->getNumMarkers());
  if (config.settings.verbose > 0) {
    if (enableDRC) {
      cout <<"  number of violations = "       <<getDesign()->getTopBlock()->getNumMarkers() <<endl;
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
}
